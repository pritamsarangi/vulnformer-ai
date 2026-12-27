from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Callable, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from vulnformer.data.common import COMMON_SCHEMA, DATASET_REPOS, SPLITS
from vulnformer.data.hf_utils import compute_dir_size_bytes, configure_hf_cache

_CPP_EXTENSIONS = {".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx"}
_SHA_SIDECAR_NAME = ".revision_sha"


def _clean_optional_str(value: Any) -> Optional[str]:
    """Convert raw metadata value to stripped string or None if empty/NaN."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    return text


def _require_non_empty_str(
    value: Any,
    field_name: str,
    dataset_name: str,
    row_id: str,
) -> str:
    """Require non-empty project/commit metadata so empty keys cannot silently merge."""
    cleaned = _clean_optional_str(value)
    if cleaned is None:
        raise ValueError(
            f"Missing or empty '{field_name}' in dataset '{dataset_name}' at row '{row_id}'."
        )
    return cleaned


def _extract_code_preserve_bytes(value: Any) -> str:
    """Return function code unchanged byte-for-byte for strings, mapping None to ''."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _format_cwe_ids(value: Any) -> Optional[str]:
    """Normalize CWE list or scalar into a comma-separated string or None."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        cleaned = [item for item in (_clean_optional_str(v) for v in value) if item]
        return ",".join(cleaned) if cleaned else None
    return _clean_optional_str(value)


def _parse_binary_label(value: Any) -> int:
    """Strictly parse a binary vulnerability label into 0 or 1."""
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int):
        if value in (0, 1):
            return value
    elif isinstance(value, float):
        if not math.isnan(value) and value in (0.0, 1.0):
            return int(value)
    elif isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"0", "false"}:
            return 0
        if norm in {"1", "true"}:
            return 1
    raise ValueError(f"Invalid binary vulnerability label: {value!r}")


def infer_c_cpp_language(
    file_name: Optional[str] = None,
    explicit_lang: Optional[str] = None,
) -> str:
    """Infer 'c', 'cpp', or 'c/c++' from an explicit tag or file extension."""
    if explicit_lang:
        norm = explicit_lang.strip().lower()
        if norm == "c":
            return "c"
        if norm in {"cpp", "c++"}:
            return "cpp"
        if norm == "c/c++":
            return "c/c++"

    if file_name:
        suffix = Path(file_name.strip()).suffix.lower()
        if suffix == ".c":
            return "c"
        if suffix in _CPP_EXTENSIONS:
            return "cpp"
    return "c/c++"


def _select_parquet_splits(filenames: list[str], dataset_name: str) -> dict[str, str]:
    """Locate unambiguous train, validation, and test Parquet files from repo siblings."""
    parquets = [f for f in filenames if f.lower().endswith(".parquet")]
    selected: dict[str, str] = {}
    for split_name, tokens in (
        ("train", ("train",)),
        ("validation", ("validation", "valid", "dev")),
        ("test", ("test",)),
    ):
        matches = [
            f
            for f in parquets
            if any(tok in Path(f).name.lower() for tok in tokens)
        ]
        if not matches:
            raise FileNotFoundError(
                f"Missing '{split_name}' parquet file for {dataset_name}. Found: {parquets}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous '{split_name}' parquet matches for {dataset_name}: {sorted(matches)}"
            )
        selected[split_name] = matches[0]
    return selected


def select_devign_files(filenames: list[str]) -> dict[str, str]:
    return _select_parquet_splits(filenames, "devign")


def select_bigvul_files(filenames: list[str]) -> dict[str, str]:
    return _select_parquet_splits(filenames, "bigvul")


def select_primevul_files(filenames: list[str]) -> dict[str, str]:
    """Select unambiguous PrimeVul train/valid/test JSONL files (excluding paired variants)."""
    targets = {
        "primevul_train.jsonl": "train",
        "primevul_valid.jsonl": "validation",
        "primevul_test.jsonl": "test",
    }
    matches_by_base: dict[str, list[str]] = {name: [] for name in targets}
    for f in filenames:
        base = Path(f).name.lower()
        if base in targets:
            matches_by_base[base].append(f)

    selected: dict[str, str] = {}
    for base, matches in matches_by_base.items():
        if not matches:
            raise FileNotFoundError(
                f"Missing PrimeVul split file '{base}'. Found: {filenames}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous matches for PrimeVul split file '{base}': {sorted(matches)}"
            )
        selected[targets[base]] = matches[0]
    return selected


def _write_sha_sidecar(dataset_dir: Path, sha: str) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / _SHA_SIDECAR_NAME).write_text(sha.strip() + "\n", encoding="utf-8")


def _resolve_recorded_sha(
    dataset_name: str,
    dataset_dir: Path,
    existing_manifest: dict[str, Any],
) -> str:
    """Resolve previously recorded SHA from raw sidecar or existing manifest; raise if absent."""
    sidecar = dataset_dir / _SHA_SIDECAR_NAME
    if sidecar.is_file():
        sha = sidecar.read_text(encoding="utf-8").strip()
        if sha:
            return sha

    prior_entry = existing_manifest.get("datasets", {}).get(dataset_name, {})
    prior_sha = _clean_optional_str(prior_entry.get("revision_sha"))
    if prior_sha:
        _write_sha_sidecar(dataset_dir, prior_sha)
        return prior_sha

    raise RuntimeError(
        f"Cannot run --skip-download for '{dataset_name}': no recorded revision_sha "
        f"found in {sidecar} or prior ingestion_manifest.json."
    )


def download_dataset_splits(
    repo_id: str,
    raw_root: Path,
    dataset_name: str,
    selector: Callable[[list[str]], dict[str, str]],
) -> dict[str, Any]:
    """Resolve HF commit SHA and download selected split files into ml/data/raw/<dataset>/."""
    configure_hf_cache(raw_root)
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    sha = info.sha
    if not sha:
        raise RuntimeError(f"Could not resolve commit SHA for dataset '{repo_id}'.")

    available = [s.rfilename for s in (info.siblings or [])]
    split_map = selector(available)

    dest_dir = raw_root.resolve() / dataset_name
    dest_dir.mkdir(parents=True, exist_ok=True)
    _write_sha_sidecar(dest_dir, sha)

    local_files: dict[str, Path] = {}
    for split_name, remote_file in split_map.items():
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=remote_file,
            repo_type="dataset",
            revision=sha,
            local_dir=dest_dir,
        )
        local_files[split_name] = Path(downloaded)

    return {
        "repo_id": repo_id,
        "revision_sha": sha,
        "remote_files": split_map,
        "local_files": local_files,
    }


def _find_first_column(columns: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    lookup = {col.lower(): col for col in columns}
    for cand in candidates:
        if cand.lower() in lookup:
            return lookup[cand.lower()]
    return None


def _new_stats_accumulator() -> dict[str, Any]:
    return {
        "total_rows": 0,
        "label_0": 0,
        "label_1": 0,
        "empty_code_rows": 0,
        "projects": set(),
        "commits": set(),
        "splits": {},
    }


def _update_stats(stats: dict[str, Any], split_name: str, rows: list[dict[str, Any]]) -> None:
    split_stats = stats["splits"].setdefault(
        split_name,
        {"rows": 0, "label_0": 0, "label_1": 0, "empty_code_rows": 0},
    )
    for row in rows:
        stats["total_rows"] += 1
        split_stats["rows"] += 1
        if row["label"] == 1:
            stats["label_1"] += 1
            split_stats["label_1"] += 1
        else:
            stats["label_0"] += 1
            split_stats["label_0"] += 1
        if not row["function_code"].strip():
            stats["empty_code_rows"] += 1
            split_stats["empty_code_rows"] += 1
        stats["projects"].add(row["project"])
        stats["commits"].add(row["commit"])


def _finalize_stats(
    stats: dict[str, Any],
    raw_columns: list[str],
    raw_dtypes: dict[str, str],
) -> dict[str, Any]:
    total = stats["total_rows"]
    pos_rate = round((stats["label_1"] / total) * 100.0, 4) if total else 0.0
    return {
        "raw_columns": raw_columns,
        "raw_dtypes": raw_dtypes,
        "total_rows": total,
        "label_0": stats["label_0"],
        "label_1": stats["label_1"],
        "positive_rate_pct": pos_rate,
        "empty_code_rows": stats["empty_code_rows"],
        "unique_projects": len(stats["projects"]),
        "unique_commits": len(stats["commits"]),
        "splits": stats["splits"],
    }


def ingest_devign_files(
    split_files: dict[str, Path],
    output_parquet: Path,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Losslessly normalize Devign Parquet splits into COMMON_SCHEMA Parquet."""
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    stats = _new_stats_accumulator()
    raw_columns: list[str] = []
    raw_dtypes: dict[str, str] = {}
    wrote_any = False

    with pq.ParquetWriter(output_parquet, schema=COMMON_SCHEMA, compression="zstd") as writer:
        for split_name in SPLITS:
            if split_name not in split_files:
                continue
            pf = pq.ParquetFile(split_files[split_name])
            if not raw_columns:
                raw_columns = list(pf.schema_arrow.names)
                raw_dtypes = {f.name: str(f.type) for f in pf.schema_arrow}

            row_offset = 0
            for batch in pf.iter_batches(batch_size=batch_size):
                records = batch.to_pylist()
                normalized: list[dict[str, Any]] = []
                for rec in records:
                    raw_id = _clean_optional_str(rec.get("id")) or str(row_offset)
                    row_offset += 1
                    row_uid = f"devign:{split_name}:{raw_id}"
                    normalized.append(
                        {
                            "id": row_uid,
                            "source_dataset": "devign",
                            "source_split": split_name,
                            "project": _require_non_empty_str(
                                rec.get("project"), "project", "devign", row_uid
                            ),
                            "commit": _require_non_empty_str(
                                rec.get("commit_id"), "commit_id", "devign", row_uid
                            ),
                            "language": "c",
                            "function_code": _extract_code_preserve_bytes(rec.get("func")),
                            "label": _parse_binary_label(rec.get("target")),
                            "cve_id": None,
                            "date": None,
                            "cwe_ids": None,
                        }
                    )
                if normalized:
                    _update_stats(stats, split_name, normalized)
                    writer.write_table(pa.Table.from_pylist(normalized, schema=COMMON_SCHEMA))
                    wrote_any = True

        if not wrote_any:
            writer.write_table(pa.Table.from_pylist([], schema=COMMON_SCHEMA))

    return _finalize_stats(stats, raw_columns, raw_dtypes)


def ingest_bigvul_files(
    split_files: dict[str, Path],
    output_parquet: Path,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Losslessly normalize BigVul Parquet splits (func_before) into COMMON_SCHEMA Parquet."""
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    stats = _new_stats_accumulator()
    raw_columns: list[str] = []
    raw_dtypes: dict[str, str] = {}
    wrote_any = False

    with pq.ParquetWriter(output_parquet, schema=COMMON_SCHEMA, compression="zstd") as writer:
        for split_name in SPLITS:
            if split_name not in split_files:
                continue
            pf = pq.ParquetFile(split_files[split_name])
            cols = list(pf.schema_arrow.names)
            if not raw_columns:
                raw_columns = cols
                raw_dtypes = {f.name: str(f.type) for f in pf.schema_arrow}

            code_col = _find_first_column(cols, ("func_before", "func", "code"))
            label_col = _find_first_column(cols, ("vul", "target", "label"))
            if not code_col or not label_col:
                raise KeyError(f"Could not find BigVul code/label columns in {cols}")

            id_col = _find_first_column(cols, ("index", "id", "Unnamed: 0"))
            project_col = _find_first_column(cols, ("project",))
            commit_col = _find_first_column(cols, ("commit_id", "commit"))
            lang_col = _find_first_column(cols, ("lang", "language"))
            file_col = _find_first_column(cols, ("file_name", "files_changed"))
            cve_col = _find_first_column(cols, ("CVE ID", "cve_id", "cve"))
            date_col = _find_first_column(
                cols, ("Publish Date", "Update Date", "commit_date", "date")
            )
            cwe_col = _find_first_column(cols, ("CWE ID", "cwe_id", "cwe"))

            if not project_col or not commit_col:
                raise KeyError(f"Could not find BigVul project/commit columns in {cols}")

            row_offset = 0
            for batch in pf.iter_batches(batch_size=batch_size):
                records = batch.to_pylist()
                normalized: list[dict[str, Any]] = []
                for rec in records:
                    raw_id = (
                        _clean_optional_str(rec.get(id_col)) if id_col else None
                    ) or str(row_offset)
                    row_offset += 1
                    row_uid = f"bigvul:{split_name}:{raw_id}"
                    file_hint = _clean_optional_str(rec.get(file_col)) if file_col else None
                    lang_hint = _clean_optional_str(rec.get(lang_col)) if lang_col else None
                    normalized.append(
                        {
                            "id": row_uid,
                            "source_dataset": "bigvul",
                            "source_split": split_name,
                            "project": _require_non_empty_str(
                                rec.get(project_col), "project", "bigvul", row_uid
                            ),
                            "commit": _require_non_empty_str(
                                rec.get(commit_col), commit_col, "bigvul", row_uid
                            ),
                            "language": infer_c_cpp_language(file_hint, lang_hint),
                            "function_code": _extract_code_preserve_bytes(rec.get(code_col)),
                            "label": _parse_binary_label(rec.get(label_col)),
                            "cve_id": (
                                _clean_optional_str(rec.get(cve_col)) if cve_col else None
                            ),
                            "date": (
                                _clean_optional_str(rec.get(date_col)) if date_col else None
                            ),
                            "cwe_ids": (
                                _format_cwe_ids(rec.get(cwe_col)) if cwe_col else None
                            ),
                        }
                    )
                if normalized:
                    _update_stats(stats, split_name, normalized)
                    writer.write_table(pa.Table.from_pylist(normalized, schema=COMMON_SCHEMA))
                    wrote_any = True

        if not wrote_any:
            writer.write_table(pa.Table.from_pylist([], schema=COMMON_SCHEMA))

    return _finalize_stats(stats, raw_columns, raw_dtypes)


def ingest_primevul_files(
    split_files: dict[str, Path],
    output_parquet: Path,
    batch_size: int = 10_000,
) -> dict[str, Any]:
    """Stream-parse PrimeVul JSONL splits losslessly into COMMON_SCHEMA Parquet."""
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    stats = _new_stats_accumulator()
    raw_columns_set: list[str] = []
    raw_dtypes: dict[str, str] = {}
    wrote_any = False

    with pq.ParquetWriter(output_parquet, schema=COMMON_SCHEMA, compression="zstd") as writer:
        for split_name in SPLITS:
            if split_name not in split_files:
                continue
            jsonl_path = split_files[split_name]
            buffer: list[dict[str, Any]] = []

            with jsonl_path.open("r", encoding="utf-8") as handle:
                for line_idx, raw_line in enumerate(handle):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    rec = json.loads(stripped)
                    if not raw_columns_set:
                        raw_columns_set = [str(k) for k in rec.keys()]
                        raw_dtypes = {str(k): type(v).__name__ for k, v in rec.items()}

                    raw_id = (
                        _clean_optional_str(rec.get("idx"))
                        or _clean_optional_str(rec.get("id"))
                        or str(line_idx)
                    )
                    row_uid = f"primevul:{split_name}:{raw_id}"
                    label_val = rec["target"] if "target" in rec else rec.get("vul")
                    file_name = _clean_optional_str(rec.get("file_name"))

                    buffer.append(
                        {
                            "id": row_uid,
                            "source_dataset": "primevul",
                            "source_split": split_name,
                            "project": _require_non_empty_str(
                                rec.get("project"), "project", "primevul", row_uid
                            ),
                            "commit": _require_non_empty_str(
                                rec.get("commit_id"), "commit_id", "primevul", row_uid
                            ),
                            "language": infer_c_cpp_language(file_name),
                            "function_code": _extract_code_preserve_bytes(rec.get("func")),
                            "label": _parse_binary_label(label_val),
                            "cve_id": _clean_optional_str(rec.get("cve")),
                            "date": _clean_optional_str(rec.get("commit_date"))
                            or _clean_optional_str(rec.get("date")),
                            "cwe_ids": _format_cwe_ids(rec.get("cwe")),
                        }
                    )

                    if len(buffer) >= batch_size:
                        _update_stats(stats, split_name, buffer)
                        writer.write_table(
                            pa.Table.from_pylist(buffer, schema=COMMON_SCHEMA)
                        )
                        wrote_any = True
                        buffer.clear()

            if buffer:
                _update_stats(stats, split_name, buffer)
                writer.write_table(pa.Table.from_pylist(buffer, schema=COMMON_SCHEMA))
                wrote_any = True
                buffer.clear()

        if not wrote_any:
            writer.write_table(pa.Table.from_pylist([], schema=COMMON_SCHEMA))

    return _finalize_stats(stats, raw_columns_set, raw_dtypes)


def _discover_existing_splits(
    raw_dir: Path,
    selector: Callable[[list[str]], dict[str, str]],
) -> dict[str, Path]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory does not exist: {raw_dir}")
    rel_files = [
        p.relative_to(raw_dir).as_posix()
        for p in raw_dir.rglob("*")
        if p.is_file() and ".cache" not in p.parts and p.name != _SHA_SIDECAR_NAME
    ]
    split_map = selector(rel_files)
    return {split: raw_dir / rel for split, rel in split_map.items()}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and ingest PrimeVul, BigVul, and Devign into common Parquet schema."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("devign", "bigvul", "primevul"),
        default=["devign", "bigvul", "primevul"],
        help="Which datasets to ingest (default: all three).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use files under ml/data/raw/<dataset>/ while preserving recorded SHAs.",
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
    raw_root = root / "ml" / "data" / "raw"
    processed_root = root / "ml" / "data" / "processed"
    processed_root.mkdir(parents=True, exist_ok=True)

    manifest_path = processed_root / "ingestion_manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    selectors: dict[str, Callable[[list[str]], dict[str, str]]] = {
        "devign": select_devign_files,
        "bigvul": select_bigvul_files,
        "primevul": select_primevul_files,
    }
    ingestors: dict[str, Callable[[dict[str, Path], Path, int], dict[str, Any]]] = {
        "devign": ingest_devign_files,
        "bigvul": ingest_bigvul_files,
        "primevul": ingest_primevul_files,
    }

    manifest: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": dict(existing_manifest.get("datasets", {})),
    }

    for name in args.datasets:
        repo_id = DATASET_REPOS[name]
        selector = selectors[name]
        if args.skip_download:
            revision_sha = _resolve_recorded_sha(name, raw_root / name, existing_manifest)
            split_files = _discover_existing_splits(raw_root / name, selector)
            remote_files = {
                split: path.relative_to(raw_root / name).as_posix()
                for split, path in split_files.items()
            }
        else:
            dl = download_dataset_splits(
                repo_id=repo_id,
                raw_root=raw_root,
                dataset_name=name,
                selector=selector,
            )
            revision_sha = dl["revision_sha"]
            split_files = dl["local_files"]
            remote_files = dl["remote_files"]

        out_parquet = processed_root / f"{name}.parquet"
        stats = ingestors[name](split_files, out_parquet, args.batch_size)
        manifest["datasets"][name] = {
            "repo_id": repo_id,
            "revision_sha": revision_sha,
            "remote_files": remote_files,
            "processed_file": out_parquet.relative_to(root).as_posix(),
            "processed_bytes": out_parquet.stat().st_size,
            "stats": stats,
        }

    manifest["storage"] = {
        "raw_dir_bytes": compute_dir_size_bytes(raw_root),
        "processed_dir_bytes": compute_dir_size_bytes(processed_root),
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
