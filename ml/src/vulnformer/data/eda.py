"""Exploratory Data Analysis (EDA) on training tracks and PrimeVul validation only.

Safety contract:
    Reads ONLY Track A, Track B, their backing clean training Parquets, and
    ``primevul_validation.parquet``. Never touches ``primevul_test``, ``devign``,
    or ``ml/data/processed/``. Uses a pure regex code tokenizer (no transformers).
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow.parquet as pq

from vulnformer.data.commits import CommitNormalizer, normalize_project_key
from vulnformer.data.common import write_json_lf
from vulnformer.data.splits import read_track_rows

_CODE_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"
    r"|0[xX][0-9a-fA-F]+[uUlL]*"
    r"|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[uUlLfF]*"
    r"|->|::|<<=|>>=|<<|>>|[=!<>+\-*/%&|^]=|\+\+|--|&&|\|\|"
    r"|[^\s]"
)
_CWE_RE = re.compile(r"CWE-(\d+)", re.IGNORECASE)
_FORBIDDEN_REL_TERMS: tuple[str, ...] = ("test", "devign", "processed")


def tokenize_code_approx(code: Optional[str]) -> list[str]:
    """Tokenize C/C++ source approximately with regex (no pretrained tokenizer)."""
    if not code:
        return []
    return _CODE_TOKEN_RE.findall(str(code))


def parse_cwe_ids(raw_cwe: Optional[str]) -> list[str]:
    """Extract sorted unique normalized ``CWE-<num>`` identifiers from raw metadata."""
    if raw_cwe is None:
        return []
    matches = {f"CWE-{num}" for num in _CWE_RE.findall(str(raw_cwe))}
    return sorted(matches)


def _assert_safe_eda_paths(repo_root: Path, paths: Sequence[Path]) -> None:
    """Abort if any EDA input path points to test, Devign, or raw/processed files."""
    resolved_root = repo_root.resolve()
    for path in paths:
        resolved = path.resolve()
        try:
            rel_parts = [part.lower() for part in resolved.relative_to(resolved_root).parts]
        except ValueError:
            rel_parts = [resolved.name.lower()]
        for part in rel_parts:
            for forbidden in _FORBIDDEN_REL_TERMS:
                if forbidden in part:
                    raise AssertionError(
                        f"Forbidden EDA input path '{resolved}': matched disallowed term '{forbidden}'."
                    )


def resolve_eda_input_paths(repo_root: Path) -> dict[str, Path]:
    """Return validated allowed EDA input paths (training tracks + PrimeVul validation only)."""
    paths = {
        "track_a_tsv": repo_root / "ml" / "data" / "splits" / "track_a_primevul.tsv",
        "track_b_tsv": repo_root / "ml" / "data" / "splits" / "track_b_combined.tsv",
        "primevul_train_clean": repo_root / "ml" / "data" / "clean" / "primevul_train_clean.parquet",
        "bigvul_clean": repo_root / "ml" / "data" / "clean" / "bigvul_clean.parquet",
        "primevul_validation": repo_root / "ml" / "data" / "clean" / "primevul_validation.parquet",
    }
    _assert_safe_eda_paths(repo_root, list(paths.values()))
    return paths


def _load_clean_table_rows(
    parquet_path: Path,
    batch_size: int = 10_000,
) -> dict[str, dict[str, Any]]:
    pf = pq.ParquetFile(parquet_path)
    out: dict[str, dict[str, Any]] = {}
    for batch in pf.iter_batches(
        batch_size=batch_size,
        columns=["id", "source_dataset", "project", "commit", "function_code", "label", "cwe_ids"],
    ):
        data = batch.to_pydict()
        for row_id, ds_name, proj, commit, code, lbl, cwe in zip(
            data["id"],
            data["source_dataset"],
            data["project"],
            data["commit"],
            data["function_code"],
            data["label"],
            data["cwe_ids"],
        ):
            out[str(row_id)] = {
                "id": str(row_id),
                "source_dataset": str(ds_name),
                "project": str(proj),
                "commit": str(commit),
                "function_code": str(code),
                "label": int(lbl),
                "cwe_ids": cwe,
            }
    return out


def _attach_normalized_commits_and_tokens(
    rows: list[dict[str, Any]],
    normalizer: CommitNormalizer,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in rows:
        tokens = tuple(tokenize_code_approx(row["function_code"]))
        norm_commit = normalizer.normalize(row["project"], row["commit"])
        enriched.append(
            {
                **row,
                "project_key": norm_commit.project_key,
                "canonical_commit": norm_commit.canonical_commit,
                "tokens": tokens,
                "approx_tokens": len(tokens),
                "char_length": len(row["function_code"]),
                "parsed_cwes": parse_cwe_ids(row["cwe_ids"]),
            }
        )
    return enriched


def _pct(part: int, whole: int) -> float:
    return round((part / whole) * 100.0, 4) if whole else 0.0


def _length_stats(lengths: Sequence[int]) -> dict[str, Any]:
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "min": int(np.min(arr)),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": int(np.max(arr)),
        "mean": round(float(np.mean(arr)), 2),
        "pct_gt_128": _pct(int(np.sum(arr > 128)), len(arr)),
        "pct_gt_256": _pct(int(np.sum(arr > 256)), len(arr)),
        "pct_gt_512": _pct(int(np.sum(arr > 512)), len(arr)),
        "pct_gt_1024": _pct(int(np.sum(arr > 1024)), len(arr)),
    }


def _label_rate_by_length_quantile(
    rows: list[dict[str, Any]],
    n_quantiles: int = 5,
) -> list[dict[str, Any]]:
    """Bucket rows into quantile token-length ranges without splitting equal lengths."""
    lengths = np.asarray([r["approx_tokens"] for r in rows], dtype=np.int64)
    probs = np.linspace(0.0, 1.0, n_quantiles + 1)
    raw_edges = [int(round(float(val))) for val in np.quantile(lengths, probs)]

    # Keep interior boundaries strictly increasing so buckets map cleanly to disjoint [lo, hi] spans.
    interior: list[int] = []
    min_len = int(np.min(lengths))
    max_len = int(np.max(lengths))
    for edge in raw_edges[1:-1]:
        if edge > min_len and edge <= max_len and (not interior or edge > interior[-1]):
            interior.append(edge)

    buckets: list[dict[str, int]] = [
        {"rows": 0, "label_0": 0, "label_1": 0, "token_min": max_len, "token_max": min_len}
        for _ in range(len(interior) + 1)
    ]
    for r in rows:
        tlen = r["approx_tokens"]
        b_idx = bisect_left(interior, tlen)
        b = buckets[b_idx]
        b["rows"] += 1
        if r["label"] == 1:
            b["label_1"] += 1
        else:
            b["label_0"] += 1
        if tlen < b["token_min"]:
            b["token_min"] = tlen
        if tlen > b["token_max"]:
            b["token_max"] = tlen

    out: list[dict[str, Any]] = []
    for idx, b in enumerate(buckets):
        if b["rows"] == 0:
            continue
        out.append(
            {
                "quantile": f"Q{len(out) + 1}",
                "token_min": b["token_min"],
                "token_max": b["token_max"],
                "rows": b["rows"],
                "label_0": b["label_0"],
                "label_1": b["label_1"],
                "positive_rate_pct": _pct(b["label_1"], b["rows"]),
            }
        )
    return out


def _project_summary(
    rows: list[dict[str, Any]],
    min_project_rows: int = 100,
    top_n: int = 15,
) -> dict[str, Any]:
    total_rows = len(rows)
    total_pos = sum(1 for r in rows if r["label"] == 1)

    proj_stats: dict[str, dict[str, Any]] = {}
    proj_display_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        pkey = row["project_key"]
        proj_display_counts[pkey][row["project"]] += 1
        entry = proj_stats.setdefault(pkey, {"rows": 0, "label_1": 0})
        entry["rows"] += 1
        if row["label"] == 1:
            entry["label_1"] += 1

    records: list[dict[str, Any]] = []
    for pkey, st in proj_stats.items():
        display = proj_display_counts[pkey].most_common(1)[0][0]
        records.append(
            {
                "project": display,
                "project_key": pkey,
                "rows": st["rows"],
                "label_1": st["label_1"],
                "positive_rate_pct": _pct(st["label_1"], st["rows"]),
                "rows_share_pct": _pct(st["rows"], total_rows),
                "positives_share_pct": _pct(st["label_1"], total_pos),
            }
        )

    by_rows = sorted(records, key=lambda r: (-r["rows"], -r["label_1"], r["project"]))
    by_positives = sorted(records, key=lambda r: (-r["label_1"], -r["rows"], r["project"]))
    eligible_min = [r for r in by_rows if r["rows"] >= min_project_rows]

    top10_rows = by_rows[:10]
    top10_pos = by_positives[:10]
    top10_rows_pos_sum = sum(r["label_1"] for r in top10_rows)
    top10_rows_total_sum = sum(r["rows"] for r in top10_rows)
    top10_pos_sum = sum(r["label_1"] for r in top10_pos)

    return {
        "total_unique_projects": len(records),
        "min_project_rows_threshold": int(min_project_rows),
        "projects_meeting_min_rows": len(eligible_min),
        "top_projects_min_count": eligible_min[:top_n],
        "top_10_by_rows": {
            "positives_share_pct": _pct(top10_rows_pos_sum, total_pos),
            "rows_share_pct": _pct(top10_rows_total_sum, total_rows),
            "total_rows": top10_rows_total_sum,
            "total_positives": top10_rows_pos_sum,
            "projects": top10_rows,
        },
        "top_10_by_positives": {
            "positives_share_pct": _pct(top10_pos_sum, total_pos),
            "total_positives": top10_pos_sum,
            "projects": top10_pos,
        },
    }


def _max_sibling_token_similarity(
    vuln_tokens: tuple[str, ...],
    safe_tokens_sorted: list[tuple[int, tuple[str, ...]]],
    safe_token_set: set[tuple[str, ...]],
) -> float:
    """Find max SequenceMatcher token similarity against same-commit safe siblings."""
    if not vuln_tokens:
        return 0.0
    if vuln_tokens in safe_token_set:
        return 1.0

    v_len = len(vuln_tokens)
    # 2 * min(v_len, s_len) / (v_len + s_len) >= 0.80 requires s_len in [2/3 * v_len, 3/2 * v_len]
    min_s_len = int(v_len * 0.66)
    max_s_len = int(v_len * 1.50) + 1
    lengths_only = [item[0] for item in safe_tokens_sorted]
    lo = bisect_left(lengths_only, min_s_len)
    hi = bisect_right(lengths_only, max_s_len)

    best = 0.0
    sm = SequenceMatcher(None, vuln_tokens, ())
    for idx in range(lo, hi):
        _, s_tokens = safe_tokens_sorted[idx]
        sm.set_seq2(s_tokens)
        if sm.real_quick_ratio() < 0.80 or sm.quick_ratio() < 0.80:
            continue
        ratio = sm.ratio()
        if ratio > best:
            best = ratio
            if best >= 0.90:
                # We only distinguish >= 0.80 and >= 0.90; exact max up to 1.0 not needed once >= 0.90
                return best
    return best


def _commit_group_and_sibling_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["project_key"], row["canonical_commit"])].append(row)

    sizes = np.asarray([len(grp) for grp in groups.values()], dtype=np.int64)
    total_positives = sum(1 for r in rows if r["label"] == 1)

    groups_gt_1_with_pos = 0
    groups_gt_3_with_pos = 0
    pos_in_mixed = 0
    near_dup_80 = 0
    near_dup_90 = 0

    for grp in groups.values():
        pos_rows = [r for r in grp if r["label"] == 1]
        neg_rows = [r for r in grp if r["label"] == 0]
        if pos_rows and len(grp) > 1:
            groups_gt_1_with_pos += 1
        if pos_rows and len(grp) > 3:
            groups_gt_3_with_pos += 1
        if not pos_rows or not neg_rows:
            continue

        pos_in_mixed += len(pos_rows)
        safe_sorted = sorted((r["approx_tokens"], r["tokens"]) for r in neg_rows)
        safe_set = {toks for _, toks in safe_sorted}

        for v_row in pos_rows:
            best_sim = _max_sibling_token_similarity(v_row["tokens"], safe_sorted, safe_set)
            if best_sim >= 0.80:
                near_dup_80 += 1
            if best_sim >= 0.90:
                near_dup_90 += 1

    return {
        "commit_groups": {
            "group_count": len(groups),
            "singleton_groups": int(np.sum(sizes == 1)),
            "groups_gt_1": int(np.sum(sizes > 1)),
            "groups_gt_1_with_positive": groups_gt_1_with_pos,
            "groups_gt_3_with_positive": groups_gt_3_with_pos,
            "mean_group_size": round(float(np.mean(sizes)), 3),
            "median_group_size": round(float(np.median(sizes)), 2),
            "p95_group_size": round(float(np.percentile(sizes, 95)), 2),
            "max_group_size": int(np.max(sizes)),
        },
        "near_identical_safe_siblings": {
            "similarity_method": "regex_token_sequence_matcher_within_project_commit",
            "total_positives": total_positives,
            "positives_in_mixed_commits": pos_in_mixed,
            "positives_in_mixed_commits_pct": _pct(pos_in_mixed, total_positives),
            "positives_with_near_identical_safe_sibling_ge_80": near_dup_80,
            "positives_with_near_identical_safe_sibling_pct_80": _pct(
                near_dup_80, total_positives
            ),
            "positives_with_near_identical_safe_sibling_ge_90": near_dup_90,
            "positives_with_near_identical_safe_sibling_pct_90": _pct(
                near_dup_90, total_positives
            ),
        },
    }


def _cwe_summary(rows: list[dict[str, Any]], top_n: int = 15) -> dict[str, Any]:
    total_rows = len(rows)
    total_pos = sum(1 for r in rows if r["label"] == 1)
    rows_with_cwe = 0
    pos_with_cwe = 0
    neg_with_cwe = 0
    cwe_total: Counter[str] = Counter()
    cwe_pos: Counter[str] = Counter()

    for r in rows:
        cwes = r["parsed_cwes"]
        if cwes:
            rows_with_cwe += 1
            if r["label"] == 1:
                pos_with_cwe += 1
            else:
                neg_with_cwe += 1
            for cwe in cwes:
                cwe_total[cwe] += 1
                if r["label"] == 1:
                    cwe_pos[cwe] += 1

    ranked = sorted(cwe_total.keys(), key=lambda c: (-cwe_pos[c], -cwe_total[c], c))
    top_cwes = [
        {
            "cwe": cwe,
            "rows": int(cwe_total[cwe]),
            "label_1": int(cwe_pos[cwe]),
            "share_of_positives_with_cwe_pct": _pct(int(cwe_pos[cwe]), pos_with_cwe),
        }
        for cwe in ranked[:top_n]
    ]
    return {
        "rows_with_cwe": rows_with_cwe,
        "rows_with_cwe_pct": _pct(rows_with_cwe, total_rows),
        "positives_with_cwe": pos_with_cwe,
        "pct_positives_with_cwe": _pct(pos_with_cwe, total_pos),
        "negatives_with_cwe": neg_with_cwe,
        "unique_cwe_count": len(cwe_total),
        "top_cwes": top_cwes,
    }


def summarize_eda_split(
    rows: list[dict[str, Any]],
    *,
    min_project_rows: int = 100,
) -> dict[str, Any]:
    """Compute full EDA stats for one isolated split (Track A, Track B, or PrimeVul val)."""
    if not rows:
        raise ValueError("Cannot summarize an empty EDA split.")

    total = len(rows)
    pos = sum(1 for r in rows if r["label"] == 1)
    neg = total - pos
    ds_counts = dict(sorted(Counter(r["source_dataset"] for r in rows).items()))

    token_lengths = [r["approx_tokens"] for r in rows]
    char_lengths = [r["char_length"] for r in rows]
    group_sibling = _commit_group_and_sibling_summary(rows)

    return {
        "class_balance": {
            "rows": total,
            "label_0": neg,
            "label_1": pos,
            "positive_rate_pct": _pct(pos, total),
            "source_dataset_counts": ds_counts,
        },
        "length_distribution": {
            "tokenizer": "regex_code_tokens_approx",
            "approx_tokens": _length_stats(token_lengths),
            "char_length": {
                "min": min(char_lengths),
                "p50": round(float(np.percentile(char_lengths, 50)), 2),
                "p95": round(float(np.percentile(char_lengths, 95)), 2),
                "max": max(char_lengths),
                "mean": round(float(np.mean(char_lengths)), 2),
            },
        },
        "label_rate_by_length_quantile": _label_rate_by_length_quantile(rows, n_quantiles=5),
        "projects": _project_summary(rows, min_project_rows=min_project_rows),
        "commit_groups": group_sibling["commit_groups"],
        "near_identical_safe_siblings": group_sibling["near_identical_safe_siblings"],
        "cwe": _cwe_summary(rows),
    }


def _select_hashed_samples(
    rows: list[dict[str, Any]],
    *,
    label: int,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    candidates = [r for r in rows if r["label"] == label]
    ordered = sorted(
        candidates,
        key=lambda r: (
            hashlib.sha256(f"{seed}:{r['id']}".encode("utf-8")).hexdigest(),
            r["id"],
        ),
    )
    return ordered[:count]


def _write_spot_check_markdown(
    output_path: Path,
    vuln_samples: list[dict[str, Any]],
    safe_samples: list[dict[str, Any]],
    seed: int,
) -> None:
    lines: list[str] = [
        "# Training Spot-Check Samples (Manual Label-Noise Audit)\n\n",
        f"- Source: `track_b_combined` (training pool only; sampled by `SHA-256(seed:id)`, `seed={seed}`)\n",
        f"- Counts: **{len(vuln_samples)} vulnerable** (`label = 1`) + **{len(safe_samples)} safe** (`label = 0`)\n\n",
    ]
    for title, group in (
        (f"## Vulnerable Samples ({len(vuln_samples)})\n\n", vuln_samples),
        (f"## Safe Samples ({len(safe_samples)})\n\n", safe_samples),
    ):
        lines.append(title)
        for idx, r in enumerate(group, start=1):
            cwes = ", ".join(r["parsed_cwes"]) if r["parsed_cwes"] else "none"
            lines.append(
                f"### {idx}. `{r['id']}` ({r['source_dataset']}, `{r['project']}`, "
                f"commit `{r['canonical_commit'][:12]}`, label `{r['label']}`, "
                f"CWE `{cwes}`, tokens `{r['approx_tokens']}`)\n\n"
                f"```c\n{r['function_code'].rstrip()}\n```\n\n"
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes("".join(lines).encode("utf-8"))


def run_eda(
    repo_root: Path,
    *,
    seed: int = 42,
    min_project_rows: int = 100,
    spot_vuln_count: int = 30,
    spot_safe_count: int = 10,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Run Task 3 EDA strictly on Track A, Track B, and PrimeVul validation."""
    paths = resolve_eda_input_paths(repo_root)

    pv_clean_map = _load_clean_table_rows(paths["primevul_train_clean"], batch_size=batch_size)
    bv_clean_map = _load_clean_table_rows(paths["bigvul_clean"], batch_size=batch_size)
    clean_maps = {"primevul": pv_clean_map, "bigvul": bv_clean_map}

    track_a_meta = read_track_rows(paths["track_a_tsv"])
    track_b_meta = read_track_rows(paths["track_b_tsv"])
    track_a_raw = [clean_maps[m["source_dataset"]][m["id"]] for m in track_a_meta]
    track_b_raw = [clean_maps[m["source_dataset"]][m["id"]] for m in track_b_meta]
    val_raw = list(_load_clean_table_rows(paths["primevul_validation"], batch_size=batch_size).values())

    # Build commit normalizer strictly from these allowed EDA inputs (normalizing raw val commits).
    normalizer = CommitNormalizer.from_project_commits(
        [(r["project"], r["commit"]) for r in (*track_b_raw, *val_raw)]
    )

    track_a_rows = _attach_normalized_commits_and_tokens(track_a_raw, normalizer)
    track_b_rows = _attach_normalized_commits_and_tokens(track_b_raw, normalizer)
    val_rows = _attach_normalized_commits_and_tokens(val_raw, normalizer)

    vuln_spot = _select_hashed_samples(track_b_rows, label=1, count=spot_vuln_count, seed=seed)
    safe_spot = _select_hashed_samples(track_b_rows, label=0, count=spot_safe_count, seed=seed)

    spot_check_rel = "results/raw/spot_check_train_40.md"
    _write_spot_check_markdown(repo_root / spot_check_rel, vuln_spot, safe_spot, seed=seed)

    summary = {
        "schema_version": 1,
        "seed": int(seed),
        "allowed_inputs": [
            str(p.relative_to(repo_root)).replace("\\", "/") for p in paths.values()
        ],
        "splits": {
            "track_a_primevul": summarize_eda_split(track_a_rows, min_project_rows=min_project_rows),
            "track_b_combined": summarize_eda_split(track_b_rows, min_project_rows=min_project_rows),
            "primevul_validation": summarize_eda_split(val_rows, min_project_rows=min_project_rows),
        },
        "spot_check": {
            "source_track": "track_b_combined",
            "sampling_method": "sha256_seed_id",
            "seed": int(seed),
            "vulnerable_count": len(vuln_spot),
            "safe_count": len(safe_spot),
            "output_file": spot_check_rel,
            "vulnerable_sample_ids": [r["id"] for r in vuln_spot],
            "safe_sample_ids": [r["id"] for r in safe_spot],
        },
    }
    write_json_lf(repo_root / "results" / "eda_summary.json", summary)
    return summary


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Task 3 EDA strictly on training tracks (A, B) and PrimeVul validation."
    )
    parser.add_argument("--seed", type=int, default=42, help="Hash seed for spot-check sampling.")
    parser.add_argument(
        "--min-project-rows",
        type=int,
        default=100,
        help="Minimum rows required for the filtered top-projects table.",
    )
    parser.add_argument("--spot-vuln-count", type=int, default=30)
    parser.add_argument("--spot-safe-count", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10_000)
    return parser.parse_args(argv)


def main(
    argv: Optional[list[str]] = None,
    repo_root: Optional[Path] = None,
) -> int:
    args = parse_args(argv)
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[4]
    summary = run_eda(
        root,
        seed=args.seed,
        min_project_rows=args.min_project_rows,
        spot_vuln_count=args.spot_vuln_count,
        spot_safe_count=args.spot_safe_count,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
