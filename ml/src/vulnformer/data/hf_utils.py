from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from typing import Any, Optional


def configure_hf_cache(raw_dir: Path) -> Path:
    """Direct all Hugging Face Hub and Datasets caches inside ml/data/raw/."""
    cache_root = raw_dir.resolve() / ".hf_cache"
    hub_cache = cache_root / "hub"
    datasets_cache = cache_root / "datasets"
    hub_cache.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    return cache_root


def pick_non_test_parquet(filenames: list[str]) -> str:
    """Choose a non-test Parquet file from repo filenames (prefer validation, then train)."""
    parquets = [name for name in filenames if name.lower().endswith(".parquet")]
    non_test = [name for name in parquets if "test" not in Path(name).name.lower()]
    if not non_test:
        raise FileNotFoundError(
            f"No non-test .parquet files found in repository files: {filenames}"
        )

    for preferred in ("valid", "validation", "dev"):
        for name in non_test:
            if preferred in Path(name).name.lower():
                return name

    for name in non_test:
        if "train" in Path(name).name.lower():
            return name

    return sorted(non_test)[0]


def fetch_dataset_file(
    repo_id: str,
    raw_dir: Path,
    dataset_subdir: str,
    filename: Optional[str] = None,
) -> dict[str, Any]:
    """Resolve exact HF dataset commit SHA and download one file into raw_dir."""
    cache_root = configure_hf_cache(raw_dir)

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(repo_id=repo_id, files_metadata=True)
    sha = info.sha
    if not sha:
        raise RuntimeError(f"Could not resolve commit SHA for dataset '{repo_id}'.")

    available_files = [sibling.rfilename for sibling in (info.siblings or [])]
    chosen_file = filename if filename is not None else pick_non_test_parquet(available_files)

    dest_dir = raw_dir.resolve() / dataset_subdir
    dest_dir.mkdir(parents=True, exist_ok=True)

    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=chosen_file,
        repo_type="dataset",
        revision=sha,
        local_dir=dest_dir,
    )

    return {
        "repo_id": repo_id,
        "revision_sha": sha,
        "filename": chosen_file,
        "local_path": str(Path(downloaded_path)),
        "hf_cache_root": str(cache_root),
    }


def compute_dir_size_bytes(directory: Path) -> int:
    """Recursively compute total byte size of files inside directory."""
    if not directory.exists():
        return 0
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def inspect_parquet_slice(
    parquet_path: Path,
    raw_dir: Path,
    sample_rows: int = 5,
) -> dict[str, Any]:
    """Load a small slice via datasets -> pyarrow -> pandas -> numpy and summarize."""
    if sample_rows < 1:
        raise ValueError("sample_rows must be >= 1")

    cache_root = configure_hf_cache(raw_dir)
    datasets_cache = cache_root / "datasets"

    from datasets import load_dataset
    import numpy as np
    import pandas as pd

    ds = load_dataset(
        "parquet",
        data_files={"sample": str(parquet_path)},
        split=f"sample[:{sample_rows}]",
        cache_dir=str(datasets_cache),
    )
    df = ds.to_pandas()
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas.DataFrame, got {type(df)}")

    code_col = "func" if "func" in df.columns else str(df.columns[0])
    char_lengths = np.asarray([len(str(val)) for val in df[code_col]], dtype=np.int64)

    preview_rows: list[dict[str, Any]] = []
    for record in df.head(2).to_dict(orient="records"):
        compact: dict[str, Any] = {}
        for key, value in record.items():
            text = str(value)
            compact[str(key)] = text[:80] + "..." if len(text) > 80 else text
        preview_rows.append(compact)

    versions = {}
    for pkg in ("datasets", "huggingface_hub", "pyarrow", "numpy", "pandas"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    return {
        "python_version": sys.version.split()[0],
        "versions": versions,
        "rows_loaded": int(len(df)),
        "columns": [str(col) for col in df.columns],
        "pandas_dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "code_column_checked": code_col,
        "numpy_char_len_stats": {
            "min": int(char_lengths.min()) if len(char_lengths) else 0,
            "max": int(char_lengths.max()) if len(char_lengths) else 0,
            "mean": round(float(char_lengths.mean()), 2) if len(char_lengths) else 0.0,
        },
        "preview_rows": preview_rows,
        "raw_dir_bytes": compute_dir_size_bytes(raw_dir),
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify HF datasets + pyarrow + pandas + numpy on a non-test slice."
    )
    parser.add_argument(
        "--repo",
        default="google/code_x_glue_cc_defect_detection",
        help="Hugging Face dataset repo ID to smoke-test.",
    )
    parser.add_argument(
        "--subdir",
        default="devign_smoke",
        help="Subdirectory under ml/data/raw/ to store the downloaded slice file.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=5,
        help="Number of rows to load into pandas/numpy.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[4]
    raw_dir = repo_root / "ml" / "data" / "raw"

    download_info = fetch_dataset_file(
        repo_id=args.repo,
        raw_dir=raw_dir,
        dataset_subdir=args.subdir,
    )
    slice_report = inspect_parquet_slice(
        parquet_path=Path(download_info["local_path"]),
        raw_dir=raw_dir,
        sample_rows=args.rows,
    )

    output = {
        "download": {
            "repo_id": download_info["repo_id"],
            "revision_sha": download_info["revision_sha"],
            "filename": download_info["filename"],
            "relative_local_path": str(
                Path(download_info["local_path"]).resolve().relative_to(repo_root)
            ),
        },
        "inspection": slice_report,
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())