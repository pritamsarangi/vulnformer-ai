from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from vulnformer.data.commits import (
    CommitNormalizer,
    finalize_commit_stats,
    new_commit_stats,
    normalize_project_key,
    record_commit_result,
)
from vulnformer.data.common import (
    COMMON_SCHEMA,
    DEFAULT_DATASETS,
    SPLITS,
    hash_normalized_code,
    is_devign_project,
)


def _pct(part: int, whole: int) -> float:
    return round((part / whole) * 100.0, 4) if whole else 0.0


def _collect_commit_pairs(
    processed_root: Path,
    batch_size: int = 10_000,
) -> list[tuple[str, str]]:
    """Stream (project, commit) pairs across all three processed datasets."""
    pairs: list[tuple[str, str]] = []
    for ds_name in DEFAULT_DATASETS:
        pf = pq.ParquetFile(processed_root / f"{ds_name}.parquet")
        for batch in pf.iter_batches(batch_size=batch_size, columns=["project", "commit"]):
            data = batch.to_pydict()
            for proj, commit in zip(data["project"], data["commit"]):
                pairs.append((proj, commit))
    return pairs


def _scan_labels_dates_and_commits(
    processed_root: Path,
    normalizer: CommitNormalizer,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Stream processed Parquets to compute label unions, commit stats, date counts, and eval sets."""
    intra_masks: dict[str, dict[str, int]] = {ds: defaultdict(int) for ds in DEFAULT_DATASETS}
    union_masks_all: dict[str, int] = defaultdict(int)
    union_masks_train_pools: dict[str, int] = defaultdict(int)

    date_non_empty: dict[str, int] = {ds: 0 for ds in DEFAULT_DATASETS}
    commit_stats: dict[str, dict[str, Any]] = {ds: new_commit_stats() for ds in DEFAULT_DATASETS}

    split_hashes: dict[tuple[str, str], set[str]] = defaultdict(set)
    split_commits: dict[tuple[str, str], set[str]] = defaultdict(set)
    split_raw_commits: dict[tuple[str, str], set[str]] = defaultdict(set)
    split_proj_commits: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    primevul_split_masks: dict[str, dict[str, int]] = {
        "validation": defaultdict(int),
        "test": defaultdict(int),
    }

    for ds_name in DEFAULT_DATASETS:
        pf = pq.ParquetFile(processed_root / f"{ds_name}.parquet")
        for batch in pf.iter_batches(
            batch_size=batch_size,
            columns=["source_split", "project", "commit", "function_code", "label", "date"],
        ):
            data = batch.to_pydict()
            for sp, proj, commit_raw, code, lbl_raw, dt in zip(
                data["source_split"],
                data["project"],
                data["commit"],
                data["function_code"],
                data["label"],
                data["date"],
            ):
                if sp not in SPLITS:
                    raise ValueError(f"Unexpected split {sp!r} in '{ds_name}'.")
                lbl = int(lbl_raw) if lbl_raw is not None else -1
                if lbl not in (0, 1):
                    raise ValueError(f"Expected binary label 0/1 in '{ds_name}', got {lbl_raw!r}")
                bit = 2 if lbl == 1 else 1

                if dt is not None and str(dt).strip():
                    date_non_empty[ds_name] += 1

                norm_commit = normalizer.normalize(proj, commit_raw)
                record_commit_result(commit_stats[ds_name], norm_commit)

                split_commits[(ds_name, sp)].add(norm_commit.canonical_commit)
                split_raw_commits[(ds_name, sp)].add(str(commit_raw).strip())
                split_proj_commits[(ds_name, sp)].add(
                    (norm_commit.project_key, norm_commit.canonical_commit)
                )

                digest = hash_normalized_code(code)
                if digest is None:
                    continue
                split_hashes[(ds_name, sp)].add(digest)
                intra_masks[ds_name][digest] |= bit
                union_masks_all[digest] |= bit
                if ds_name == "bigvul" or (ds_name == "primevul" and sp == "train"):
                    union_masks_train_pools[digest] |= bit
                if ds_name == "primevul" and sp in primevul_split_masks:
                    primevul_split_masks[sp][digest] |= bit

    cross_all_conflict_hashes = {h for h, m in union_masks_all.items() if m == 3}
    cross_train_conflict_hashes = {h for h, m in union_masks_train_pools.items() if m == 3}

    pv_val_h = split_hashes[("primevul", "validation")]
    pv_test_h = split_hashes[("primevul", "test")]
    pv_val_c = split_commits[("primevul", "validation")]
    pv_test_c = split_commits[("primevul", "test")]
    pv_val_pc = split_proj_commits[("primevul", "validation")]
    pv_test_pc = split_proj_commits[("primevul", "test")]
    pv_train_c = split_commits[("primevul", "train")]
    pv_train_raw_c = split_raw_commits[("primevul", "train")]

    dev_h = set().union(*(split_hashes[("devign", s)] for s in SPLITS))
    dev_c = set().union(*(split_commits[("devign", s)] for s in SPLITS))
    dev_pc = set().union(*(split_proj_commits[("devign", s)] for s in SPLITS))

    return {
        "intra_masks": intra_masks,
        "cross_all_conflict_hashes": cross_all_conflict_hashes,
        "cross_train_conflict_hashes": cross_train_conflict_hashes,
        "date_non_empty_rows": date_non_empty,
        "commit_normalization": {
            ds: finalize_commit_stats(st) for ds, st in commit_stats.items()
        },
        "eval_sets": {
            "hashes": pv_val_h | pv_test_h | dev_h,
            "commits": pv_val_c | pv_test_c | dev_c,
            "project_commits": pv_val_pc | pv_test_pc | dev_pc,
        },
        "eval_self_checks": {
            "primevul_val_vs_test": {
                "hashes": len(pv_val_h & pv_test_h),
                "normalized_commits": len(pv_val_c & pv_test_c),
                "project_normalized_commits": len(pv_val_pc & pv_test_pc),
                "val_internal_conflict_hashes": sum(
                    1 for m in primevul_split_masks["validation"].values() if m == 3
                ),
                "test_internal_conflict_hashes": sum(
                    1 for m in primevul_split_masks["test"].values() if m == 3
                ),
            },
            "primevul_train_vs_eval_commits": {
                "shared_raw_commits_train_vs_validation": len(
                    pv_train_raw_c & split_raw_commits[("primevul", "validation")]
                ),
                "shared_raw_commits_train_vs_test": len(
                    pv_train_raw_c & split_raw_commits[("primevul", "test")]
                ),
                "shared_normalized_commits_train_vs_validation": len(pv_train_c & pv_val_c),
                "shared_normalized_commits_train_vs_test": len(pv_train_c & pv_test_c),
            },
            "primevul_eval_vs_devign": {
                "hashes": len((pv_val_h | pv_test_h) & dev_h),
                "normalized_commits": len((pv_val_c | pv_test_c) & dev_c),
                "project_normalized_commits": len((pv_val_pc | pv_test_pc) & dev_pc),
            },
        },
    }


def _copy_untouched_eval(
    source_parquet: Path,
    dest_parquet: Path,
    allowed_splits: tuple[str, ...],
    normalizer: Optional[CommitNormalizer] = None,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Write untouched eval split (lossless code & labels) and optionally normalize commit key."""
    dest_parquet.parent.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(source_parquet)
    rows_written = 0
    label_0 = 0
    label_1 = 0
    wrote_any = False

    with pq.ParquetWriter(dest_parquet, schema=COMMON_SCHEMA, compression="zstd") as writer:
        for batch in pf.iter_batches(batch_size=batch_size):
            kept = []
            for rec in batch.to_pylist():
                if rec["source_split"] not in allowed_splits:
                    continue
                if normalizer is not None:
                    rec = {
                        **rec,
                        "commit": normalizer.normalize(
                            rec["project"], rec["commit"]
                        ).canonical_commit,
                    }
                rows_written += 1
                if int(rec["label"]) == 1:
                    label_1 += 1
                else:
                    label_0 += 1
                kept.append(rec)
            if kept:
                writer.write_table(pa.Table.from_pylist(kept, schema=COMMON_SCHEMA))
                wrote_any = True
        if not wrote_any:
            writer.write_table(pa.Table.from_pylist([], schema=COMMON_SCHEMA))

    return {
        "file": dest_parquet.name,
        "rows": rows_written,
        "label_0": label_0,
        "label_1": label_1,
        "positive_rate_pct": _pct(label_1, rows_written),
    }


def _clean_training_pool(
    source_parquet: Path,
    dest_parquet: Path,
    dataset_name: str,
    allowed_splits: tuple[str, ...],
    intra_conflict_hashes: set[str],
    cross_conflict_hashes: set[str],
    eval_hashes: set[str],
    eval_commits: set[str],
    eval_project_commits: set[tuple[str, str]],
    normalizer: CommitNormalizer,
    deduplicate_by_hash: bool,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Filter a training pool per Policies 1 & 2, normalize commit keys, and log every rule."""
    dest_parquet.parent.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(source_parquet)

    input_rows = 0
    seen_clean_hashes: set[str] = set()
    removed_unique_hashes: set[str] = set()

    # Independent hits (one row can hit more than one rule).
    hits = {
        "intra_conflict": 0,
        "cross_union_conflict": 0,
        "eval_hash": 0,
        "eval_commit": 0,
        "eval_project_commit": 0,
    }
    # Sequential mutually-exclusive drops (sum equals input_rows - kept_rows).
    drops = {
        "empty_code": 0,
        "intra_conflict": 0,
        "cross_union_conflict": 0,
        "eval_hash": 0,
        "eval_commit_or_project_commit": 0,
        "within_pool_duplicate": 0,
    }

    kept_rows = 0
    kept_hashes: set[str] = set()
    label_0 = 0
    label_1 = 0
    devign_proj_rows = {"ffmpeg": 0, "qemu": 0, "total": 0}
    wrote_any = False

    with pq.ParquetWriter(dest_parquet, schema=COMMON_SCHEMA, compression="zstd") as writer:
        for batch in pf.iter_batches(batch_size=batch_size):
            kept_batch: list[dict[str, Any]] = []
            for rec in batch.to_pylist():
                if rec["source_split"] not in allowed_splits:
                    continue
                input_rows += 1

                digest = hash_normalized_code(rec["function_code"])
                if digest is None:
                    drops["empty_code"] += 1
                    continue

                norm_commit = normalizer.normalize(rec["project"], rec["commit"])
                proj_commit = (norm_commit.project_key, norm_commit.canonical_commit)

                is_intra = digest in intra_conflict_hashes
                is_cross = digest in cross_conflict_hashes
                is_eval_h = digest in eval_hashes
                is_eval_c = norm_commit.canonical_commit in eval_commits
                is_eval_pc = proj_commit in eval_project_commits

                if is_intra:
                    hits["intra_conflict"] += 1
                if is_cross:
                    hits["cross_union_conflict"] += 1
                if is_eval_h:
                    hits["eval_hash"] += 1
                if is_eval_c:
                    hits["eval_commit"] += 1
                if is_eval_pc:
                    hits["eval_project_commit"] += 1

                if is_intra:
                    drops["intra_conflict"] += 1
                    removed_unique_hashes.add(digest)
                    continue
                if is_cross:
                    drops["cross_union_conflict"] += 1
                    removed_unique_hashes.add(digest)
                    continue
                if is_eval_h:
                    drops["eval_hash"] += 1
                    removed_unique_hashes.add(digest)
                    continue
                if is_eval_c or is_eval_pc:
                    drops["eval_commit_or_project_commit"] += 1
                    removed_unique_hashes.add(digest)
                    continue
                if deduplicate_by_hash and digest in seen_clean_hashes:
                    drops["within_pool_duplicate"] += 1
                    continue

                seen_clean_hashes.add(digest)
                kept_hashes.add(digest)
                kept_rows += 1
                if int(rec["label"]) == 1:
                    label_1 += 1
                else:
                    label_0 += 1

                proj_lower = normalize_project_key(rec["project"])
                if "ffmpeg" in proj_lower:
                    devign_proj_rows["ffmpeg"] += 1
                if "qemu" in proj_lower:
                    devign_proj_rows["qemu"] += 1
                if is_devign_project(rec["project"]):
                    devign_proj_rows["total"] += 1

                kept_batch.append({**rec, "commit": norm_commit.canonical_commit})

            if kept_batch:
                writer.write_table(pa.Table.from_pylist(kept_batch, schema=COMMON_SCHEMA))
                wrote_any = True
        if not wrote_any:
            writer.write_table(pa.Table.from_pylist([], schema=COMMON_SCHEMA))

    total_removed = input_rows - kept_rows
    return {
        "source_dataset": dataset_name,
        "file": dest_parquet.name,
        "input_rows": input_rows,
        "independent_rule_hit_rows": hits,
        "sequential_removed_rows": drops,
        "total_removed_rows": total_removed,
        "total_removed_pct": _pct(total_removed, input_rows),
        "removed_unique_hashes": len(removed_unique_hashes),
        "kept_rows": kept_rows,
        "kept_unique_hashes": len(kept_hashes),
        "label_0": label_0,
        "label_1": label_1,
        "positive_rate_pct": _pct(label_1, kept_rows),
        "devign_projects_remaining": {
            **devign_proj_rows,
            "kept_rows_without_ffmpeg_qemu": kept_rows - devign_proj_rows["total"],
        },
    }


def _verify_clean_outputs(
    clean_root: Path,
    eval_hashes: set[str],
    eval_commits: set[str],
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Read back cleaned training outputs to guarantee zero eval leaks and zero label conflicts."""
    summary: dict[str, Any] = {}
    for fname in ("primevul_train_clean.parquet", "bigvul_clean.parquet"):
        pf = pq.ParquetFile(clean_root / fname)
        label_masks: dict[str, int] = defaultdict(int)
        leaked_hashes = 0
        leaked_commits = 0
        rows = 0
        for batch in pf.iter_batches(
            batch_size=batch_size, columns=["function_code", "commit", "label"]
        ):
            data = batch.to_pydict()
            for code, commit, lbl in zip(
                data["function_code"], data["commit"], data["label"]
            ):
                rows += 1
                digest = hash_normalized_code(code)
                if digest is None:
                    raise AssertionError(f"Empty code found in cleaned output {fname}")
                if digest in eval_hashes:
                    leaked_hashes += 1
                if str(commit) in eval_commits:
                    leaked_commits += 1
                label_masks[digest] |= 2 if int(lbl) == 1 else 1

        conflicts = sum(1 for m in label_masks.values() if m == 3)
        if leaked_hashes or leaked_commits or conflicts:
            raise AssertionError(
                f"Clean verification failed for {fname}: leaked_hashes={leaked_hashes}, "
                f"leaked_commits={leaked_commits}, conflicts={conflicts}"
            )
        summary[fname] = {
            "rows": rows,
            "leaked_eval_hashes": leaked_hashes,
            "leaked_eval_commits": leaked_commits,
            "internal_label_conflicts": conflicts,
        }
    return summary


def run_cleaning(
    repo_root: Path,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Execute full lossless-to-clean pipeline and write cleaning_manifest.json."""
    processed_root = repo_root / "ml" / "data" / "processed"
    clean_root = repo_root / "ml" / "data" / "clean"
    clean_root.mkdir(parents=True, exist_ok=True)

    pairs = _collect_commit_pairs(processed_root, batch_size=batch_size)
    normalizer = CommitNormalizer.from_project_commits(pairs)
    scan = _scan_labels_dates_and_commits(
        processed_root, normalizer, batch_size=batch_size
    )

    eval_sets = scan["eval_sets"]
    intra_masks = scan["intra_masks"]
    cross_conflicts = scan["cross_all_conflict_hashes"]

    eval_outputs = {
        "primevul_validation": _copy_untouched_eval(
            processed_root / "primevul.parquet",
            clean_root / "primevul_validation.parquet",
            ("validation",),
            normalizer=None,
            batch_size=batch_size,
        ),
        "primevul_test": _copy_untouched_eval(
            processed_root / "primevul.parquet",
            clean_root / "primevul_test.parquet",
            ("test",),
            normalizer=None,
            batch_size=batch_size,
        ),
        "devign_eval": _copy_untouched_eval(
            processed_root / "devign.parquet",
            clean_root / "devign_eval.parquet",
            SPLITS,
            normalizer=normalizer,
            batch_size=batch_size,
        ),
    }

    pv_intra_conflicts = {
        h for h, m in intra_masks["primevul"].items() if m == 3
    }
    bv_intra_conflicts = {
        h for h, m in intra_masks["bigvul"].items() if m == 3
    }

    train_outputs = {
        "primevul_train_clean": _clean_training_pool(
            processed_root / "primevul.parquet",
            clean_root / "primevul_train_clean.parquet",
            dataset_name="primevul",
            allowed_splits=("train",),
            intra_conflict_hashes=pv_intra_conflicts,
            cross_conflict_hashes=cross_conflicts,
            eval_hashes=eval_sets["hashes"],
            eval_commits=eval_sets["commits"],
            eval_project_commits=eval_sets["project_commits"],
            normalizer=normalizer,
            deduplicate_by_hash=True,
            batch_size=batch_size,
        ),
        "bigvul_clean": _clean_training_pool(
            processed_root / "bigvul.parquet",
            clean_root / "bigvul_clean.parquet",
            dataset_name="bigvul",
            allowed_splits=SPLITS,
            intra_conflict_hashes=bv_intra_conflicts,
            cross_conflict_hashes=cross_conflicts,
            eval_hashes=eval_sets["hashes"],
            eval_commits=eval_sets["commits"],
            eval_project_commits=eval_sets["project_commits"],
            normalizer=normalizer,
            deduplicate_by_hash=True,
            batch_size=batch_size,
        ),
    }

    verification = _verify_clean_outputs(
        clean_root,
        eval_hashes=eval_sets["hashes"],
        eval_commits=eval_sets["commits"],
        batch_size=batch_size,
    )

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "date_non_empty_rows": scan["date_non_empty_rows"],
        "commit_normalization": scan["commit_normalization"],
        "label_conflict_summary": {
            "intra_dataset_conflict_hashes": {
                ds: sum(1 for m in intra_masks[ds].values() if m == 3)
                for ds in DEFAULT_DATASETS
            },
            "cross_training_pools_union_conflict_hashes": len(
                scan["cross_train_conflict_hashes"]
            ),
            "all_datasets_union_conflict_hashes": len(cross_conflicts),
        },
        "eval_self_checks": scan["eval_self_checks"],
        "eval_outputs": eval_outputs,
        "training_outputs": train_outputs,
        "post_clean_verification": verification,
    }
    manifest_path = clean_root / "cleaning_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean processed datasets into ml/data/clean/ with commit normalization and purge logs."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="Batch size for streaming Arrow Parquet read/write.",
    )
    return parser.parse_args(argv)


def main(
    argv: Optional[list[str]] = None,
    repo_root: Optional[Path] = None,
) -> int:
    args = parse_args(argv)
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[4]
    manifest = run_cleaning(root, batch_size=args.batch_size)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
