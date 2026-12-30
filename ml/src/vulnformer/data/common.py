from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import pyarrow as pa

DEFAULT_DATASETS: tuple[str, ...] = ("devign", "bigvul", "primevul")
SPLITS: tuple[str, ...] = ("train", "validation", "test")

DATASET_REPOS: dict[str, str] = {
    "devign": "google/code_x_glue_cc_defect_detection",
    "bigvul": "bstee615/bigvul",
    "primevul": "starsofchance/PrimeVul",
}

COMMON_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source_dataset", pa.string()),
        ("source_split", pa.string()),
        ("project", pa.string()),
        ("commit", pa.string()),
        ("language", pa.string()),
        ("function_code", pa.string()),
        ("label", pa.int8()),
        ("cve_id", pa.string()),
        ("date", pa.string()),
        ("cwe_ids", pa.string()),
    ]
)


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


def is_devign_project(project: Optional[str]) -> bool:
    """Return True if project name matches Devign's two projects (FFmpeg / qemu)."""
    lowered = (project or "").strip().lower()
    return "ffmpeg" in lowered or "qemu" in lowered


def write_json_lf(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON with strict LF line endings on every OS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))

