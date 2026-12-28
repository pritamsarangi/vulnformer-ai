from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

import pyarrow.parquet as pq

from vulnformer.data.commits import CommitNormalizer, normalize_project_key
from vulnformer.data.common import (
    DEFAULT_DATASETS,
    SPLITS,
    hash_normalized_code,
    is_devign_project,
)

CODE_NORMALIZATION_VERSION = "whitespace_collapse_sha256_v1"
COMMIT_NORMALIZATION_VERSION = "strip_frag_lower_prefix7_tag_v1"


def _sha256_lf_lines(lines: list[str]) -> tuple[bytes, str]:
    """Encode sorted lines with LF endings and trailing newline, returning bytes and SHA-256."""
    payload = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
    return payload, hashlib.sha256(payload).hexdigest()


def _group_key(project: str, commit: str) -> str:
    """Canonical (project, normalized_commit) group key."""
    return f"{normalize_project_key(project)}\t{commit}"


def _sort_groups_by_seed_hash(groups: Iterable[str], seed: int) -> list[str]:
    """Deterministically order group keys by SHA-256(seed:project\\tcommit)."""
    return sorted(
        set(groups),
        key=lambda key: (
            hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest(),
            key,
        ),
    )


def _load_dataset_shas(processed_root: Path) -> dict[str, str]:
    manifest_path = processed_root / "ingestion_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing ingestion manifest required for eval provenance: {manifest_path}"
        )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    shas: dict[str, str] = {}
    for ds_name in DEFAULT_DATASETS:
        entry = data.get("datasets", {}).get(ds_name, {})
        sha = entry.get("revision_sha")
        if not sha:
            raise RuntimeError(f"Missing revision_sha for '{ds_name}' in {manifest_path}")
        shas[ds_name] = str(sha)
    return shas


def _build_normalizer_from_processed(
    processed_root: Path,
    batch_size: int = 10_000,
) -> CommitNormalizer:
    """Build project-scoped CommitNormalizer across all processed datasets."""
    pairs: list[tuple[str, str]] = []
    for ds_name in DEFAULT_DATASETS:
        pf = pq.ParquetFile(processed_root / f"{ds_name}.parquet")
        for batch in pf.iter_batches(batch_size=batch_size, columns=["project", "commit"]):
            data = batch.to_pydict()
            for proj, commit in zip(data["project"], data["commit"]):
                pairs.append((proj, commit))
    return CommitNormalizer.from_project_commits(pairs)


def _load_processed_rows_with_commits(
    parquet_path: Path,
    normalizer: CommitNormalizer,
    allowed_splits: Optional[tuple[str, ...]] = None,
    batch_size: int = 10_000,
) -> list[dict[str, Any]]:
    """Stream processed Parquet rows with normalized code hashes and normalized commits."""
    pf = pq.ParquetFile(parquet_path)
    out: list[dict[str, Any]] = []
    for batch in pf.iter_batches(
        batch_size=batch_size,
        columns=["id", "source_dataset", "source_split", "project", "commit", "function_code", "label"],
    ):
        data = batch.to_pydict()
        for row_id, ds_name, sp, proj, commit_raw, code, lbl_raw in zip(
            data["id"],
            data["source_dataset"],
            data["source_split"],
            data["project"],
            data["commit"],
            data["function_code"],
            data["label"],
        ):
            if allowed_splits is not None and sp not in allowed_splits:
                continue
            digest = hash_normalized_code(code)
            if digest is None:
                raise ValueError(f"Empty normalized code in '{parquet_path}' row '{row_id}'.")
            norm_commit = normalizer.normalize(proj, commit_raw)
            out.append(
                {
                    "id": str(row_id),
                    "source_dataset": str(ds_name),
                    "source_split": str(sp),
                    "project": str(proj),
                    "project_key": norm_commit.project_key,
                    "commit": norm_commit.canonical_commit,
                    "label": int(lbl_raw),
                    "hash": digest,
                }
            )
    return out


def _select_clean_devign_rows(raw_devign_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop intra-Devign conflicting-label hashes and keep smallest id on same-label duplicates."""
    masks: dict[str, int] = defaultdict(int)
    for row in raw_devign_rows:
        masks[row["hash"]] |= 2 if row["label"] == 1 else 1
    conflict_hashes = {h for h, m in masks.items() if m == 3}

    candidates = sorted(
        (r for r in raw_devign_rows if r["hash"] not in conflict_hashes),
        key=lambda r: r["id"],
    )
    seen_hashes: set[str] = set()
    clean_rows: list[dict[str, Any]] = []
    for row in candidates:
        if row["hash"] in seen_hashes:
            continue
        seen_hashes.add(row["hash"])
        clean_rows.append(row)
    return clean_rows


def _summarize_eval_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw_hashes: set[str] = set()
    hash_label_pairs: set[str] = set()
    commits: set[str] = set()
    project_commits: set[str] = set()
    positive_count = 0

    for row in rows:
        lbl = int(row["label"])
        if lbl == 1:
            positive_count += 1
        digest = row["hash"]
        raw_hashes.add(digest)
        hash_label_pairs.add(f"{digest}\t{lbl}")
        commits.add(row["commit"])
        project_commits.add(_group_key(row["project"], row["commit"]))

    sorted_hash_labels = sorted(hash_label_pairs)
    sorted_commits = sorted(commits)
    sorted_proj_commits = sorted(project_commits)

    hash_bytes, hash_sha = _sha256_lf_lines(sorted_hash_labels)
    commit_bytes, commit_sha = _sha256_lf_lines(sorted_commits)
    pc_bytes, pc_sha = _sha256_lf_lines(sorted_proj_commits)

    return {
        "row_count": len(rows),
        "positive_count": positive_count,
        "unique_hash_count": len(raw_hashes),
        "unique_hash_label_count": len(sorted_hash_labels),
        "hash_list_sha256": hash_sha,
        "hash_bytes": hash_bytes,
        "unique_commit_count": len(sorted_commits),
        "commit_list_sha256": commit_sha,
        "commit_bytes": commit_bytes,
        "unique_project_commit_count": len(sorted_proj_commits),
        "project_commit_list_sha256": pc_sha,
        "project_commit_bytes": pc_bytes,
        "hashes_set": raw_hashes,
        "hash_label_pairs_set": hash_label_pairs,
        "commits_set": commits,
        "project_commits_set": project_commits,
    }


def _assert_devign_scoring_subset_of_purge(eval_data: dict[str, dict[str, Any]]) -> None:
    scoring = eval_data["devign_scoring"]
    purge = eval_data["devign_purge"]
    if not scoring["hashes_set"] <= purge["hashes_set"]:
        raise AssertionError("devign_scoring hashes are not a subset of devign_purge.")
    if not scoring["hash_label_pairs_set"] <= purge["hash_label_pairs_set"]:
        raise AssertionError("devign_scoring (hash, label) pairs are not a subset of devign_purge.")
    if not scoring["commits_set"] <= purge["commits_set"]:
        raise AssertionError("devign_scoring commits are not a subset of devign_purge.")
    if not scoring["project_commits_set"] <= purge["project_commits_set"]:
        raise AssertionError("devign_scoring (project, commit) keys are not a subset of devign_purge.")


def _compute_eval_sets_with_normalizer(
    processed_root: Path,
    batch_size: int = 10_000,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], CommitNormalizer]:
    """Rebuild eval manifests directly from ml/data/processed/ and return normalizer."""
    normalizer = _build_normalizer_from_processed(processed_root, batch_size=batch_size)

    pv_val_rows = _load_processed_rows_with_commits(
        processed_root / "primevul.parquet",
        normalizer,
        allowed_splits=("validation",),
        batch_size=batch_size,
    )
    pv_test_rows = _load_processed_rows_with_commits(
        processed_root / "primevul.parquet",
        normalizer,
        allowed_splits=("test",),
        batch_size=batch_size,
    )
    devign_raw_rows = _load_processed_rows_with_commits(
        processed_root / "devign.parquet",
        normalizer,
        allowed_splits=SPLITS,
        batch_size=batch_size,
    )
    devign_clean_rows = _select_clean_devign_rows(devign_raw_rows)

    eval_data = {
        "primevul_validation": _summarize_eval_rows(pv_val_rows),
        "primevul_test": _summarize_eval_rows(pv_test_rows),
        "devign_purge": _summarize_eval_rows(devign_raw_rows),
        "devign_scoring": _summarize_eval_rows(devign_clean_rows),
    }
    _assert_devign_scoring_subset_of_purge(eval_data)
    return eval_data, devign_clean_rows, normalizer


def compute_eval_sets_from_processed(
    processed_root: Path,
    batch_size: int = 10_000,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Rebuild eval manifests directly from ml/data/processed/ and return clean Devign rows."""
    eval_data, devign_clean_rows, _ = _compute_eval_sets_with_normalizer(
        processed_root, batch_size=batch_size
    )
    return eval_data, devign_clean_rows


def _write_track_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda r: r["id"])
    header = "id\tsource_dataset\tsource_split\tproject\tcommit\tlabel\n"
    lines = [
        f"{r['id']}\t{r['source_dataset']}\t{r['source_split']}\t{r['project']}\t{r['commit']}\t{int(r['label'])}\n"
        for r in ordered
    ]
    path.write_bytes((header + "".join(lines)).encode("utf-8"))


def _read_track_rows(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_bytes().decode("utf-8")
    lines = raw_text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines:
        return []
    rows: list[dict[str, Any]] = []
    for line in lines[1:]:
        row_id, ds_name, split_name, proj, commit, lbl = line.split("\t")
        rows.append(
            {
                "id": row_id,
                "source_dataset": ds_name,
                "source_split": split_name,
                "project": proj,
                "commit": commit,
                "label": int(lbl),
            }
        )
    return rows


def _write_json_lf(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON with strict LF line endings on every OS."""
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _diff_eval_manifests(existing: dict[str, Any], rebuilt: dict[str, Any]) -> list[str]:
    """Return human-readable differences between frozen and rebuilt eval manifests."""
    diffs: list[str] = []
    for key in (
        "schema_version",
        "code_normalization_version",
        "commit_normalization_version",
        "dataset_revision_shas",
    ):
        if existing.get(key) != rebuilt.get(key):
            diffs.append(f"{key}: frozen={existing.get(key)!r} != rebuilt={rebuilt.get(key)!r}")

    existing_sets = existing.get("eval_sets", {})
    rebuilt_sets = rebuilt.get("eval_sets", {})
    for eval_name in sorted(set(existing_sets.keys()) | set(rebuilt_sets.keys())):
        if eval_name not in existing_sets:
            diffs.append(f"eval_sets.{eval_name}: missing in frozen manifest")
            continue
        if eval_name not in rebuilt_sets:
            diffs.append(f"eval_sets.{eval_name}: missing in rebuilt manifest")
            continue
        exp_entry = existing_sets[eval_name]
        got_entry = rebuilt_sets[eval_name]
        for field in sorted(set(exp_entry.keys()) | set(got_entry.keys())):
            if exp_entry.get(field) != got_entry.get(field):
                diffs.append(
                    f"eval_sets.{eval_name}.{field}: "
                    f"frozen={exp_entry.get(field)!r} != rebuilt={got_entry.get(field)!r}"
                )

    if not diffs and existing != rebuilt:
        diffs.append("frozen manifest structure differs from rebuilt manifest")
    return diffs


def write_eval_manifest_and_lists(
    repo_root: Path,
    batch_size: int = 10_000,
    refreeze: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Write ignored sorted eval TSV lists and freeze-once eval_manifest.json (no timestamps)."""
    processed_root = repo_root / "ml" / "data" / "processed"
    splits_root = repo_root / "ml" / "data" / "splits"
    splits_root.mkdir(parents=True, exist_ok=True)

    revision_shas = _load_dataset_shas(processed_root)
    eval_data, devign_clean_rows = compute_eval_sets_from_processed(
        processed_root, batch_size=batch_size
    )

    eval_sets_meta: dict[str, Any] = {}
    tsv_outputs: list[tuple[Path, bytes]] = []
    for eval_name, info in eval_data.items():
        hashes_file = f"eval_hashes_{eval_name}.tsv"
        commits_file = f"eval_commits_{eval_name}.tsv"
        pc_file = f"eval_project_commits_{eval_name}.tsv"

        tsv_outputs.append((splits_root / hashes_file, info["hash_bytes"]))
        tsv_outputs.append((splits_root / commits_file, info["commit_bytes"]))
        tsv_outputs.append((splits_root / pc_file, info["project_commit_bytes"]))

        eval_sets_meta[eval_name] = {
            "row_count": info["row_count"],
            "positive_count": info["positive_count"],
            "unique_hash_count": info["unique_hash_count"],
            "unique_hash_label_count": info["unique_hash_label_count"],
            "hash_list_file": hashes_file,
            "hash_list_sha256": info["hash_list_sha256"],
            "unique_commit_count": info["unique_commit_count"],
            "commit_list_file": commits_file,
            "commit_list_sha256": info["commit_list_sha256"],
            "unique_project_commit_count": info["unique_project_commit_count"],
            "project_commit_list_file": pc_file,
            "project_commit_list_sha256": info["project_commit_list_sha256"],
        }

    manifest = {
        "schema_version": 1,
        "code_normalization_version": CODE_NORMALIZATION_VERSION,
        "commit_normalization_version": COMMIT_NORMALIZATION_VERSION,
        "dataset_revision_shas": revision_shas,
        "eval_sets": eval_sets_meta,
    }
    manifest_path = splits_root / "eval_manifest.json"
    manifest_exists = manifest_path.is_file()

    if manifest_exists and not refreeze:
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        diffs = _diff_eval_manifests(existing_manifest, manifest)
        if diffs:
            raise RuntimeError(
                "Frozen eval_manifest.json differs from rebuilt eval sets and will not be "
                f"overwritten without --refreeze: {'; '.join(diffs)}"
            )
        # Materialize ignored TSVs if absent (e.g. fresh clone), leaving frozen JSON untouched.
        for tsv_path, payload in tsv_outputs:
            if not tsv_path.is_file():
                tsv_path.write_bytes(payload)
        devign_ids_path = splits_root / "devign_scoring_ids.tsv"
        if not devign_ids_path.is_file():
            _write_track_tsv(devign_ids_path, devign_clean_rows)
        return existing_manifest, eval_data, devign_clean_rows

    if refreeze:
        if manifest_exists:
            print(
                f"WARNING: --refreeze specified; overwriting existing frozen eval manifest at {manifest_path}",
                file=sys.stderr,
            )
        else:
            print(
                f"WARNING: --refreeze specified; writing initial frozen eval manifest at {manifest_path}",
                file=sys.stderr,
            )

    for tsv_path, payload in tsv_outputs:
        tsv_path.write_bytes(payload)
    _write_track_tsv(splits_root / "devign_scoring_ids.tsv", devign_clean_rows)
    _write_json_lf(manifest_path, manifest)
    return manifest, eval_data, devign_clean_rows


def _summarize_track(
    filename: str,
    rows: list[dict[str, Any]],
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    total = len(rows)
    pos = sum(1 for r in rows if int(r["label"]) == 1)
    neg = total - pos
    commits = {r["commit"] for r in rows}
    proj_commits = {_group_key(r["project"], r["commit"]) for r in rows}
    projects = {normalize_project_key(r["project"]) for r in rows}
    summary: dict[str, Any] = {
        "file": filename,
        "rows": total,
        "label_0": neg,
        "label_1": pos,
        "positive_rate_pct": round((pos / total) * 100.0, 4) if total else 0.0,
        "unique_commits": len(commits),
        "unique_project_commits": len(proj_commits),
        "unique_projects": len(projects),
    }
    if extra:
        summary.update(extra)
    return summary


def _load_clean_rows_with_hashes(
    parquet_path: Path,
    batch_size: int = 10_000,
) -> list[dict[str, Any]]:
    """Read metadata and normalized code hashes from a clean Parquet file."""
    pf = pq.ParquetFile(parquet_path)
    out: list[dict[str, Any]] = []
    for batch in pf.iter_batches(
        batch_size=batch_size,
        columns=["id", "source_dataset", "source_split", "project", "commit", "function_code", "label"],
    ):
        data = batch.to_pydict()
        for row_id, ds_name, sp, proj, cm, code, lbl in zip(
            data["id"],
            data["source_dataset"],
            data["source_split"],
            data["project"],
            data["commit"],
            data["function_code"],
            data["label"],
        ):
            digest = hash_normalized_code(code)
            if digest is None:
                raise ValueError(f"Empty code in clean Parquet '{parquet_path}' row '{row_id}'.")
            out.append(
                {
                    "id": str(row_id),
                    "source_dataset": str(ds_name),
                    "source_split": str(sp),
                    "project": str(proj),
                    "commit": str(cm),
                    "label": int(lbl),
                    "hash": digest,
                }
            )
    return out


def build_primary_tracks(
    repo_root: Path,
    seed: int = 42,
    dev_small_fraction: float = 0.10,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Build Track A/B/C/D ID lists and deterministic splits_manifest.json (no timestamps)."""
    if not (0.0 < dev_small_fraction <= 1.0):
        raise ValueError("dev_small_fraction must be in (0, 1].")

    clean_root = repo_root / "ml" / "data" / "clean"
    splits_root = repo_root / "ml" / "data" / "splits"
    splits_root.mkdir(parents=True, exist_ok=True)

    # Track A = primevul_train_clean
    track_a = _load_clean_rows_with_hashes(
        clean_root / "primevul_train_clean.parquet", batch_size=batch_size
    )
    track_a_hashes = {r["hash"] for r in track_a}
    _write_track_tsv(splits_root / "track_a_primevul.tsv", track_a)

    # Track B = Track A + bigvul_clean (keep PrimeVul copy on cross-pool hash collisions)
    bigvul_rows = _load_clean_rows_with_hashes(
        clean_root / "bigvul_clean.parquet", batch_size=batch_size
    )
    bigvul_net_new = [r for r in bigvul_rows if r["hash"] not in track_a_hashes]
    cross_pool_dedup_removed = len(bigvul_rows) - len(bigvul_net_new)
    track_b = track_a + bigvul_net_new
    _write_track_tsv(splits_root / "track_b_combined.tsv", track_b)

    # Track C = Track A and Track B with FFmpeg/qemu removed
    track_c_a = [r for r in track_a if not is_devign_project(r["project"])]
    track_c_b = [r for r in track_b if not is_devign_project(r["project"])]
    _write_track_tsv(splits_root / "track_c_primevul_no_devign_projects.tsv", track_c_a)
    _write_track_tsv(splits_root / "track_c_combined_no_devign_projects.tsv", track_c_b)

    # Track D = dev_small sampled by hashing (seed, project, normalized_commit)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in track_a:
        by_group[_group_key(row["project"], row["commit"])].append(row)

    ordered_groups = _sort_groups_by_seed_hash(by_group.keys(), seed=seed)
    target_rows = max(1, round(len(track_a) * dev_small_fraction))
    track_d: list[dict[str, Any]] = []
    selected_groups = 0
    for gkey in ordered_groups:
        if track_d and len(track_d) >= target_rows:
            break
        track_d.extend(by_group[gkey])
        selected_groups += 1
    _write_track_tsv(splits_root / "track_d_dev_small.tsv", track_d)

    manifest = {
        "schema_version": 1,
        "seed": seed,
        "group_sampling_method": "sha256_seed_project_commit",
        "benchmark_rules": {
            "primary_validation_set": "primevul_validation (untouched official split)",
            "primary_test_set": "primevul_test (untouched official split)",
            "external_scoring_set": "devign_scoring (clean conflict-free Devign)",
            "external_purge_set": "devign_purge (all raw Devign hashes & commits)",
            "new_validation_split_from_training": False,
        },
        "tracks": {
            "track_a_primevul": _summarize_track("track_a_primevul.tsv", track_a),
            "track_b_combined": _summarize_track(
                "track_b_combined.tsv",
                track_b,
                extra={
                    "primevul_rows": len(track_a),
                    "bigvul_clean_input_rows": len(bigvul_rows),
                    "bigvul_cross_pool_dedup_removed": cross_pool_dedup_removed,
                    "bigvul_net_new_rows": len(bigvul_net_new),
                },
            ),
            "track_c_primevul_no_devign_projects": _summarize_track(
                "track_c_primevul_no_devign_projects.tsv",
                track_c_a,
                extra={"ffmpeg_qemu_removed_from_track_a": len(track_a) - len(track_c_a)},
            ),
            "track_c_combined_no_devign_projects": _summarize_track(
                "track_c_combined_no_devign_projects.tsv",
                track_c_b,
                extra={"ffmpeg_qemu_removed_from_track_b": len(track_b) - len(track_c_b)},
            ),
            "track_d_dev_small": _summarize_track(
                "track_d_dev_small.tsv",
                track_d,
                extra={
                    "never_used_for_reported_results": True,
                    "sampling_unit": "project_commit_group",
                    "target_fraction": dev_small_fraction,
                    "selected_group_count": selected_groups,
                    "total_group_count_in_track_a": len(ordered_groups),
                },
            ),
        },
    }
    _write_json_lf(splits_root / "splits_manifest.json", manifest)
    return manifest


def _split_clean_project_by_group_hash(
    clean_rows: list[dict[str, Any]],
    val_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Allocate 85/15 train/val splits by hashing (seed, project, normalized_commit)."""
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in clean_rows:
        by_group[_group_key(row["project"], row["commit"])].append(row)

    ordered_groups = _sort_groups_by_seed_hash(by_group.keys(), seed=seed)
    target_val = (
        max(1, round(len(clean_rows) * val_fraction)) if len(ordered_groups) >= 2 else 0
    )

    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    for idx, gkey in enumerate(ordered_groups):
        if len(val_rows) < target_val and idx < len(ordered_groups) - 1:
            val_rows.extend(by_group[gkey])
        else:
            train_rows.extend(by_group[gkey])

    train_groups = {_group_key(r["project"], r["commit"]) for r in train_rows}
    val_groups = {_group_key(r["project"], r["commit"]) for r in val_rows}
    if train_groups & val_groups:
        raise AssertionError("Group overlap inside Devign project split.")
    if {r["commit"] for r in train_rows} & {r["commit"] for r in val_rows}:
        raise AssertionError("Commit overlap inside Devign project split.")
    if {r["hash"] for r in train_rows} & {r["hash"] for r in val_rows}:
        raise AssertionError("Hash overlap inside Devign project split.")
    return train_rows, val_rows


def build_secondary_devign_splits(
    repo_root: Path,
    devign_clean_rows: list[dict[str, Any]],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Build Devign-only FFmpeg <-> qemu 85/15 splits from devign_scoring rows (no timestamps)."""
    splits_root = repo_root / "ml" / "data" / "splits"
    splits_root.mkdir(parents=True, exist_ok=True)

    by_project: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in devign_clean_rows:
        proj = normalize_project_key(row["project"])
        if proj not in {"ffmpeg", "qemu"}:
            raise ValueError(f"Unexpected Devign project {row['project']!r}")
        by_project[proj].append(row)

    ff_clean = by_project["ffmpeg"]
    qm_clean = by_project["qemu"]
    if len(ff_clean) + len(qm_clean) != len(devign_clean_rows):
        raise AssertionError("FFmpeg + qemu counts do not match devign_scoring total.")
    if {r["hash"] for r in ff_clean} & {r["hash"] for r in qm_clean}:
        raise AssertionError("Unexpected hash overlap between Devign FFmpeg and qemu.")
    if {r["commit"] for r in ff_clean} & {r["commit"] for r in qm_clean}:
        raise AssertionError("Unexpected commit overlap between Devign FFmpeg and qemu.")

    ff_train, ff_val = _split_clean_project_by_group_hash(
        ff_clean, val_fraction=val_fraction, seed=seed
    )
    qm_train, qm_val = _split_clean_project_by_group_hash(
        qm_clean, val_fraction=val_fraction, seed=seed
    )

    _write_track_tsv(splits_root / "secondary_devign_ffmpeg_train.tsv", ff_train)
    _write_track_tsv(splits_root / "secondary_devign_ffmpeg_val.tsv", ff_val)
    _write_track_tsv(splits_root / "secondary_devign_ffmpeg_clean.tsv", ff_clean)
    _write_track_tsv(splits_root / "secondary_devign_qemu_train.tsv", qm_train)
    _write_track_tsv(splits_root / "secondary_devign_qemu_val.tsv", qm_val)
    _write_track_tsv(splits_root / "secondary_devign_qemu_clean.tsv", qm_clean)

    manifest = {
        "schema_version": 1,
        "experiment_type": "secondary_two_group_ablation",
        "warning": (
            "Devign contains only N=2 project groups (FFmpeg and qemu). Uses cleaned Devign rows "
            "(devign_scoring) only; never mix with or tune primary PrimeVul settings here."
        ),
        "seed": seed,
        "group_sampling_method": "sha256_seed_project_commit",
        "val_fraction_target": val_fraction,
        "total_clean_devign_rows": len(devign_clean_rows),
        "projects": {
            "ffmpeg": {
                "train": _summarize_track("secondary_devign_ffmpeg_train.tsv", ff_train),
                "val": _summarize_track("secondary_devign_ffmpeg_val.tsv", ff_val),
                "clean_all": _summarize_track("secondary_devign_ffmpeg_clean.tsv", ff_clean),
            },
            "qemu": {
                "train": _summarize_track("secondary_devign_qemu_train.tsv", qm_train),
                "val": _summarize_track("secondary_devign_qemu_val.tsv", qm_val),
                "clean_all": _summarize_track("secondary_devign_qemu_clean.tsv", qm_clean),
            },
        },
        "experiments": {
            "ffmpeg_to_qemu": {
                "train_file": "secondary_devign_ffmpeg_train.tsv",
                "val_file": "secondary_devign_ffmpeg_val.tsv",
                "test_clean_file": "secondary_devign_qemu_clean.tsv",
            },
            "qemu_to_ffmpeg": {
                "train_file": "secondary_devign_qemu_train.tsv",
                "val_file": "secondary_devign_qemu_val.tsv",
                "test_clean_file": "secondary_devign_ffmpeg_clean.tsv",
            },
        },
    }
    _write_json_lf(splits_root / "secondary_devign_splits.json", manifest)
    return manifest


def _load_clean_id_index(
    parquet_path: Path,
    batch_size: int = 10_000,
) -> dict[str, dict[str, Any]]:
    """Index clean Parquet rows by ID and assert each ID appears strictly once."""
    rows = _load_clean_rows_with_hashes(parquet_path, batch_size=batch_size)
    counts = Counter(r["id"] for r in rows)
    dups = [row_id for row_id, cnt in counts.items() if cnt != 1]
    if dups:
        raise AssertionError(
            f"Duplicate IDs in clean Parquet '{parquet_path}': {dups[:5]}"
        )
    return {r["id"]: r for r in rows}


def _assert_track_ids_once_in_clean_parquet(
    track_name: str,
    track_rows: list[dict[str, Any]],
    clean_indexes: dict[str, dict[str, dict[str, Any]]],
    normalizer: CommitNormalizer,
    expected_sources: Optional[set[str]] = None,
) -> None:
    """Assert every ID in a track appears once in the track and once in its clean Parquet."""
    seen_ids: set[str] = set()
    for row in track_rows:
        row_id = row["id"]
        src_ds = row["source_dataset"]
        if expected_sources is not None and src_ds not in expected_sources:
            raise AssertionError(
                f"Track '{track_name}' row {row_id!r} has unexpected source {src_ds!r}"
            )
        if row_id in seen_ids:
            raise AssertionError(f"Duplicate row ID {row_id!r} inside track '{track_name}'.")
        seen_ids.add(row_id)

        ds_index = clean_indexes.get(src_ds)
        if ds_index is None or row_id not in ds_index:
            raise AssertionError(
                f"Track '{track_name}' row ID {row_id!r} missing from clean '{src_ds}' Parquet."
            )
        clean_row = ds_index[row_id]
        row_norm_commit = normalizer.normalize(row["project"], row["commit"]).canonical_commit
        clean_norm_commit = normalizer.normalize(
            clean_row["project"], clean_row["commit"]
        ).canonical_commit
        if (
            int(row["label"]) != int(clean_row["label"])
            or row_norm_commit != clean_norm_commit
            or normalize_project_key(row["project"])
            != normalize_project_key(clean_row["project"])
        ):
            raise AssertionError(
                f"Track '{track_name}' row {row_id!r} metadata disagrees with clean Parquet."
            )


def _verify_primary_track_relationships(
    track_rows_by_name: dict[str, list[dict[str, Any]]],
    clean_indexes: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Verify cross-track subset invariants, BigVul-only additions, and cross-pool hash dedup."""
    track_a_rows = track_rows_by_name["track_a_primevul"]
    track_b_rows = track_rows_by_name["track_b_combined"]
    track_c_pv_rows = track_rows_by_name["track_c_primevul_no_devign_projects"]
    track_c_comb_rows = track_rows_by_name["track_c_combined_no_devign_projects"]
    track_d_rows = track_rows_by_name["track_d_dev_small"]

    track_a_ids = {r["id"] for r in track_a_rows}
    track_b_ids = {r["id"] for r in track_b_rows}
    track_c_pv_ids = {r["id"] for r in track_c_pv_rows}
    track_c_comb_ids = {r["id"] for r in track_c_comb_rows}
    track_d_ids = {r["id"] for r in track_d_rows}

    if not track_d_ids <= track_a_ids:
        raise AssertionError(
            f"Track D is not a subset of Track A: {sorted(track_d_ids - track_a_ids)[:5]}"
        )
    if not track_c_pv_ids <= track_a_ids:
        raise AssertionError(
            "Track C (primevul) is not a subset of Track A: "
            f"{sorted(track_c_pv_ids - track_a_ids)[:5]}"
        )
    if not track_c_comb_ids <= track_b_ids:
        raise AssertionError(
            "Track C (combined) is not a subset of Track B: "
            f"{sorted(track_c_comb_ids - track_b_ids)[:5]}"
        )
    if not track_a_ids <= track_b_ids:
        raise AssertionError(
            f"Track B does not contain all of Track A: {sorted(track_a_ids - track_b_ids)[:5]}"
        )

    extra_b_rows = [r for r in track_b_rows if r["id"] not in track_a_ids]
    non_bigvul_extras = [
        r["id"] for r in extra_b_rows if r["source_dataset"] != "bigvul"
    ]
    if non_bigvul_extras:
        raise AssertionError(
            f"Track B extra rows outside Track A must be BigVul only: {non_bigvul_extras[:5]}"
        )

    track_a_hashes = {
        clean_indexes[r["source_dataset"]][r["id"]]["hash"] for r in track_a_rows
    }
    colliding_bigvul = [
        r["id"]
        for r in track_b_rows
        if r["source_dataset"] == "bigvul"
        and clean_indexes["bigvul"][r["id"]]["hash"] in track_a_hashes
    ]
    if colliding_bigvul:
        raise AssertionError(
            f"Track B BigVul row shares normalized hash with Track A: {colliding_bigvul[:5]}"
        )


def verify_eval_manifest_and_track_isolation(
    repo_root: Path,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Rebuild eval lists from processed/, verify checksums/subset/IDs/tracks, and check 0 leaks."""
    processed_root = repo_root / "ml" / "data" / "processed"
    clean_root = repo_root / "ml" / "data" / "clean"
    splits_root = repo_root / "ml" / "data" / "splits"

    manifest = json.loads((splits_root / "eval_manifest.json").read_text(encoding="utf-8"))
    splits_manifest = json.loads((splits_root / "splits_manifest.json").read_text(encoding="utf-8"))
    secondary_manifest = json.loads(
        (splits_root / "secondary_devign_splits.json").read_text(encoding="utf-8")
    )

    if manifest["code_normalization_version"] != CODE_NORMALIZATION_VERSION:
        raise AssertionError("Code normalization version mismatch in eval_manifest.json.")
    if manifest["commit_normalization_version"] != COMMIT_NORMALIZATION_VERSION:
        raise AssertionError("Commit normalization version mismatch in eval_manifest.json.")

    current_shas = _load_dataset_shas(processed_root)
    if manifest["dataset_revision_shas"] != current_shas:
        raise AssertionError("Dataset revision SHAs changed relative to eval_manifest.json.")

    rebuilt, _, normalizer = _compute_eval_sets_with_normalizer(
        processed_root, batch_size=batch_size
    )
    _assert_devign_scoring_subset_of_purge(rebuilt)

    for eval_name, expected in manifest["eval_sets"].items():
        actual = rebuilt[eval_name]
        for key in (
            "row_count",
            "positive_count",
            "unique_hash_count",
            "unique_hash_label_count",
            "hash_list_sha256",
            "unique_commit_count",
            "commit_list_sha256",
            "unique_project_commit_count",
            "project_commit_list_sha256",
        ):
            if actual[key] != expected[key]:
                raise AssertionError(
                    f"Eval manifest immutability check failed for {eval_name}.{key}: "
                    f"expected {expected[key]!r}, got {actual[key]!r}"
                )

        for file_key, sha_key in (
            ("hash_list_file", "hash_list_sha256"),
            ("commit_list_file", "commit_list_sha256"),
            ("project_commit_list_file", "project_commit_list_sha256"),
        ):
            tsv_bytes = (splits_root / expected[file_key]).read_bytes()
            if hashlib.sha256(tsv_bytes).hexdigest() != expected[sha_key]:
                raise AssertionError(
                    f"Eval list file {expected[file_key]} differs from {sha_key} in eval_manifest.json."
                )

    purge_hashes = (
        rebuilt["primevul_validation"]["hashes_set"]
        | rebuilt["primevul_test"]["hashes_set"]
        | rebuilt["devign_purge"]["hashes_set"]
    )
    purge_commits = (
        rebuilt["primevul_validation"]["commits_set"]
        | rebuilt["primevul_test"]["commits_set"]
        | rebuilt["devign_purge"]["commits_set"]
    )
    purge_proj_commits = (
        rebuilt["primevul_validation"]["project_commits_set"]
        | rebuilt["primevul_test"]["project_commits_set"]
        | rebuilt["devign_purge"]["project_commits_set"]
    )

    clean_indexes = {
        "primevul": _load_clean_id_index(clean_root / "primevul_train_clean.parquet", batch_size),
        "bigvul": _load_clean_id_index(clean_root / "bigvul_clean.parquet", batch_size),
        "devign": _load_clean_id_index(clean_root / "devign_eval.parquet", batch_size),
    }

    track_checks: dict[str, dict[str, int]] = {}
    track_rows_by_name: dict[str, list[dict[str, Any]]] = {}
    for track_name, track_meta in splits_manifest["tracks"].items():
        track_rows = _read_track_rows(splits_root / track_meta["file"])
        if len(track_rows) != track_meta["rows"]:
            raise AssertionError(
                f"Track '{track_name}' row count {len(track_rows)} != manifest {track_meta['rows']}"
            )
        _assert_track_ids_once_in_clean_parquet(
            track_name,
            track_rows,
            clean_indexes,
            normalizer,
            expected_sources={"primevul", "bigvul"},
        )
        for row in track_rows:
            code_hash = clean_indexes[row["source_dataset"]][row["id"]]["hash"]
            if code_hash in purge_hashes:
                raise AssertionError(f"Eval hash leak in '{track_name}' row {row['id']!r}")
            norm_commit = normalizer.normalize(row["project"], row["commit"]).canonical_commit
            if norm_commit in purge_commits:
                raise AssertionError(f"Eval commit leak in '{track_name}' row {row['id']!r}")
            pc = _group_key(row["project"], norm_commit)
            if pc in purge_proj_commits:
                raise AssertionError(f"Project-commit leak in '{track_name}' row {row['id']!r}")
        track_rows_by_name[track_name] = track_rows
        track_checks[track_name] = {"rows_checked": len(track_rows), "leaks": 0}

    _verify_primary_track_relationships(track_rows_by_name, clean_indexes)

    # Check devign_scoring_ids.tsv and all secondary Devign tracks against devign_eval.parquet.
    dev_scoring_rows = _read_track_rows(splits_root / "devign_scoring_ids.tsv")
    if len(dev_scoring_rows) != manifest["eval_sets"]["devign_scoring"]["row_count"]:
        raise AssertionError("devign_scoring_ids.tsv row count disagrees with eval_manifest.json.")
    _assert_track_ids_once_in_clean_parquet(
        "devign_scoring_ids",
        dev_scoring_rows,
        clean_indexes,
        normalizer,
        expected_sources={"devign"},
    )
    for proj_name, proj_data in secondary_manifest["projects"].items():
        for split_key in ("train", "val", "clean_all"):
            sub_meta = proj_data[split_key]
            sub_rows = _read_track_rows(splits_root / sub_meta["file"])
            if len(sub_rows) != sub_meta["rows"]:
                raise AssertionError(f"Secondary split '{proj_name}.{split_key}' row mismatch.")
            _assert_track_ids_once_in_clean_parquet(
                f"secondary_{proj_name}_{split_key}",
                sub_rows,
                clean_indexes,
                normalizer,
                expected_sources={"devign"},
            )

    return {
        "eval_sets_verified": list(manifest["eval_sets"].keys()),
        "devign_scoring_subset_of_purge": True,
        "track_relationships_verified": True,
        "tracks": track_checks,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate immutable eval manifests, ID-list training tracks, and secondary Devign splits."
    )
    parser.add_argument("--seed", type=int, default=42, help="Hash seed for Track D and Devign 85/15.")
    parser.add_argument(
        "--dev-small-fraction",
        type=float,
        default=0.10,
        help="Target group fraction of Track A for Track D (dev_small).",
    )
    parser.add_argument(
        "--devign-val-fraction",
        type=float,
        default=0.15,
        help="Target group validation fraction inside each Devign project.",
    )
    parser.add_argument("--batch-size", type=int, default=10_000, help="Arrow batch size.")
    parser.add_argument(
        "--refreeze",
        action="store_true",
        help="Explicitly overwrite an existing frozen eval_manifest.json (prints a warning).",
    )
    return parser.parse_args(argv)


def main(
    argv: Optional[list[str]] = None,
    repo_root: Optional[Path] = None,
) -> int:
    args = parse_args(argv)
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[4]

    eval_manifest, _, devign_clean_rows = write_eval_manifest_and_lists(
        root, batch_size=args.batch_size, refreeze=args.refreeze
    )
    splits_manifest = build_primary_tracks(
        root,
        seed=args.seed,
        dev_small_fraction=args.dev_small_fraction,
        batch_size=args.batch_size,
    )
    secondary_manifest = build_secondary_devign_splits(
        root,
        devign_clean_rows=devign_clean_rows,
        val_fraction=args.devign_val_fraction,
        seed=args.seed,
    )
    verification = verify_eval_manifest_and_track_isolation(root, batch_size=args.batch_size)

    summary = {
        "eval_manifest": eval_manifest,
        "splits_manifest": splits_manifest,
        "secondary_devign_splits": secondary_manifest,
        "verification": verification,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
