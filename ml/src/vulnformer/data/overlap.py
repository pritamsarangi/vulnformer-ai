from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
from typing import Any, Optional

import pyarrow.parquet as pq

DEFAULT_DATASETS = ("devign", "bigvul", "primevul")
SPLITS = ("train", "validation", "test")


def normalize_code(code: Optional[str]) -> str:
    """Collapse all whitespace runs into single ASCII spaces for canonical matching."""
    if code is None:
        return ""
    return " ".join(str(code).split())


def hash_normalized_code(code: Optional[str]) -> Optional[str]:
    """Return SHA-256 hex digest of normalized code, or None when empty."""
    normalized = normalize_code(code)
    if not normalized:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class DatasetHashIndex:
    """Compact per-dataset hash index keeping only digests, row counts, and label masks."""

    name: str
    total_rows: int = 0
    non_empty_rows: int = 0
    empty_rows: int = 0
    all_hashes: set[str] = field(default_factory=set)
    # Bitmask per hash: 1 -> label 0 seen, 2 -> label 1 seen, 3 -> both labels seen.
    label_masks: dict[str, int] = field(default_factory=dict)
    hash_row_counts: dict[str, int] = field(default_factory=dict)
    split_hashes: dict[str, set[str]] = field(
        default_factory=lambda: {split: set() for split in SPLITS}
    )
    split_rows: dict[str, int] = field(
        default_factory=lambda: {split: 0 for split in SPLITS}
    )


def collect_dataset_hashes(
    dataset_name: str,
    parquet_path: Path,
    batch_size: int = 10_000,
) -> DatasetHashIndex:
    """Stream a processed Parquet file and index normalized-code SHA-256 hashes."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Processed Parquet file not found: {parquet_path}")

    index = DatasetHashIndex(name=dataset_name)
    pf = pq.ParquetFile(parquet_path)
    columns = ["source_split", "function_code", "label"]

    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        data = batch.to_pydict()
        for split_raw, code, label_raw in zip(
            data["source_split"],
            data["function_code"],
            data["label"],
        ):
            index.total_rows += 1
            split_name = str(split_raw or "unknown").strip() or "unknown"
            if split_name not in SPLITS:
                raise ValueError(
                    f"Unexpected split name {split_name!r} in '{dataset_name}'. "
                    f"Expected one of {SPLITS}; fix the ingestion mapping."
                )
            index.split_rows[split_name] = index.split_rows.get(split_name, 0) + 1

            label = int(label_raw) if label_raw is not None else -1
            if label not in (0, 1):
                raise ValueError(
                    f"Expected binary label 0 or 1 in '{dataset_name}', got {label_raw!r}"
                )

            digest = hash_normalized_code(code)
            if digest is None:
                index.empty_rows += 1
                continue

            index.non_empty_rows += 1
            index.all_hashes.add(digest)
            index.split_hashes.setdefault(split_name, set()).add(digest)
            index.hash_row_counts[digest] = index.hash_row_counts.get(digest, 0) + 1
            bit = 2 if label == 1 else 1
            index.label_masks[digest] = index.label_masks.get(digest, 0) | bit

    return index


def _pct(part: int, whole: int) -> float:
    return round((part / whole) * 100.0, 4) if whole else 0.0


def _summarize_within_dataset(index: DatasetHashIndex) -> dict[str, Any]:
    """Summarize intra-dataset duplicates, label conflicts, and intra-split leakage."""
    unique_count = len(index.all_hashes)
    dup_rows = index.non_empty_rows - unique_count
    conflicting_labels = sum(1 for mask in index.label_masks.values() if mask == 3)

    splits_summary = {
        split: {
            "rows": index.split_rows.get(split, 0),
            "unique_hashes": len(index.split_hashes.get(split, set())),
        }
        for split in sorted(index.split_rows.keys())
        if index.split_rows.get(split, 0) > 0 or split in SPLITS
    }

    split_overlap = {
        f"{split_a}_vs_{split_b}": len(
            index.split_hashes.get(split_a, set())
            & index.split_hashes.get(split_b, set())
        )
        for split_a, split_b in combinations(SPLITS, 2)
    }

    return {
        "total_rows": index.total_rows,
        "non_empty_rows": index.non_empty_rows,
        "empty_rows": index.empty_rows,
        "unique_hashes": unique_count,
        "within_dataset_duplicate_rows": dup_rows,
        "within_dataset_duplicate_pct": _pct(dup_rows, index.non_empty_rows),
        "conflicting_label_hashes": conflicting_labels,
        "splits": splits_summary,
        "within_dataset_split_overlap_unique_hashes": split_overlap,
    }


def _compare_pair(idx_a: DatasetHashIndex, idx_b: DatasetHashIndex) -> dict[str, Any]:
    """Compute exact hash intersection, row exposure, label agreement, and split matrix."""
    shared_hashes = idx_a.all_hashes & idx_b.all_hashes
    rows_a_matching_b = sum(idx_a.hash_row_counts[h] for h in shared_hashes)
    rows_b_matching_a = sum(idx_b.hash_row_counts[h] for h in shared_hashes)

    agreed_0 = 0
    agreed_1 = 0
    disagreed_opposite = 0
    ambiguous_within_either = 0
    for digest in shared_hashes:
        mask_a = idx_a.label_masks[digest]
        mask_b = idx_b.label_masks[digest]
        if mask_a == 1 and mask_b == 1:
            agreed_0 += 1
        elif mask_a == 2 and mask_b == 2:
            agreed_1 += 1
        elif (mask_a, mask_b) in {(1, 2), (2, 1)}:
            disagreed_opposite += 1
        else:
            ambiguous_within_either += 1

    split_matrix = {
        split_a: {
            split_b: len(
                idx_a.split_hashes.get(split_a, set())
                & idx_b.split_hashes.get(split_b, set())
            )
            for split_b in SPLITS
        }
        for split_a in SPLITS
    }

    return {
        "dataset_a": idx_a.name,
        "dataset_b": idx_b.name,
        "shared_unique_hashes": len(shared_hashes),
        f"rows_in_{idx_a.name}_matching_{idx_b.name}": rows_a_matching_b,
        f"pct_of_{idx_a.name}_rows": _pct(rows_a_matching_b, idx_a.non_empty_rows),
        f"rows_in_{idx_b.name}_matching_{idx_a.name}": rows_b_matching_a,
        f"pct_of_{idx_b.name}_rows": _pct(rows_b_matching_a, idx_b.non_empty_rows),
        "label_breakdown_on_shared_hashes": {
            "agreed_label_0": agreed_0,
            "agreed_label_1": agreed_1,
            "disagreed_opposite_labels": disagreed_opposite,
            "ambiguous_multi_label_within_dataset": ambiguous_within_either,
        },
        "split_overlap_unique_hashes": split_matrix,
    }


def analyze_cross_dataset_overlap(
    dataset_parquets: dict[str, Path],
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Compute within-dataset deduplication stats and pairwise overlap across datasets."""
    if not dataset_parquets:
        raise ValueError("dataset_parquets must not be empty.")

    indices: dict[str, DatasetHashIndex] = {}
    for name, path in dataset_parquets.items():
        indices[name] = collect_dataset_hashes(name, path, batch_size=batch_size)

    dataset_names = list(dataset_parquets.keys())
    pairwise = {
        f"{name_a}_vs_{name_b}": _compare_pair(indices[name_a], indices[name_b])
        for name_a, name_b in combinations(dataset_names, 2)
    }

    hash_sets = [idx.all_hashes for idx in indices.values()]
    union_hashes = set.union(*hash_sets) if hash_sets else set()
    common_all_hashes = set.intersection(*hash_sets) if len(hash_sets) >= 2 else set()

    return {
        "datasets": {
            name: _summarize_within_dataset(idx) for name, idx in indices.items()
        },
        "pairwise": pairwise,
        "global_summary": {
            "total_rows_across_datasets": sum(idx.total_rows for idx in indices.values()),
            "total_unique_hashes_union": len(union_hashes),
            "shared_across_all_datasets_unique_hashes": len(common_all_hashes),
        },
    }


def audit_bigvul_before_after(
    bigvul_raw_dir: Path,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Verify on raw BigVul Parquet files how func_before and func_after compare by vul label."""
    if not bigvul_raw_dir.exists():
        return {"available": False, "files_checked": []}

    parquet_files = sorted(
        p
        for p in bigvul_raw_dir.rglob("*.parquet")
        if p.is_file() and ".cache" not in p.parts
    )
    if not parquet_files:
        return {"available": False, "files_checked": []}

    def _empty_bucket() -> dict[str, int]:
        return {
            "rows": 0,
            "identical_exact": 0,
            "differ_whitespace_only": 0,
            "differ_code": 0,
            "missing_func_after": 0,
        }

    by_label = {"vul_0": _empty_bucket(), "vul_1": _empty_bucket()}
    files_checked: list[str] = []

    for pq_path in parquet_files:
        pf = pq.ParquetFile(pq_path)
        cols = set(pf.schema_arrow.names)
        if not {"func_before", "func_after", "vul"}.issubset(cols):
            continue
        files_checked.append(pq_path.relative_to(bigvul_raw_dir).as_posix())

        for batch in pf.iter_batches(
            batch_size=batch_size,
            columns=["func_before", "func_after", "vul"],
        ):
            data = batch.to_pydict()
            for before_raw, after_raw, vul_raw in zip(
                data["func_before"],
                data["func_after"],
                data["vul"],
            ):
                vul = int(vul_raw) if vul_raw is not None else -1
                if vul not in (0, 1):
                    raise ValueError(f"Unexpected BigVul 'vul' label: {vul_raw!r}")
                bucket = by_label[f"vul_{vul}"]
                bucket["rows"] += 1

                if after_raw is None or not str(after_raw).strip():
                    bucket["missing_func_after"] += 1
                    continue

                before_str = str(before_raw or "")
                after_str = str(after_raw)
                if before_str == after_str:
                    bucket["identical_exact"] += 1
                elif normalize_code(before_str) == normalize_code(after_str):
                    bucket["differ_whitespace_only"] += 1
                else:
                    bucket["differ_code"] += 1

    if not files_checked:
        return {"available": False, "files_checked": []}

    return {
        "available": True,
        "files_checked": files_checked,
        "by_vul_label": by_label,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure normalized-code overlap across ingested datasets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DEFAULT_DATASETS,
        default=list(DEFAULT_DATASETS),
        help="Processed datasets to include in overlap analysis.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="Batch size for streaming Arrow Parquet reads.",
    )
    parser.add_argument(
        "--skip-bigvul-audit",
        action="store_true",
        help="Skip raw BigVul func_before vs func_after comparison.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[4]
    processed_root = repo_root / "ml" / "data" / "processed"
    raw_bigvul_dir = repo_root / "ml" / "data" / "raw" / "bigvul"

    dataset_parquets = {
        name: processed_root / f"{name}.parquet" for name in args.datasets
    }
    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "normalization": "whitespace_collapse_sha256",
        **analyze_cross_dataset_overlap(
            dataset_parquets,
            batch_size=args.batch_size,
        ),
    }

    if not args.skip_bigvul_audit:
        report["bigvul_before_after_audit"] = audit_bigvul_before_after(
            raw_bigvul_dir,
            batch_size=args.batch_size,
        )

    out_path = processed_root / "cross_dataset_overlap.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())