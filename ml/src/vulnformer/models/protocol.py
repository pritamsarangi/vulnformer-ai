"""Shared evaluation protocol: path safety guards, provenance hashes, git gate, and data loaders."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import gc
import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Iterator, Mapping, Optional, Sequence

import pyarrow.parquet as pq

from vulnformer.data.commits import CommitNormalizer
from vulnformer.data.splits import read_track_rows
from vulnformer.eval.bootstrap import bootstrap_commit_group_cis
from vulnformer.eval.metrics import evaluate_score_predictions, metrics_at_threshold

FORBIDDEN_VAL_TERMS: tuple[str, ...] = ("test", "devign", "processed", "raw")
ALLOWED_TRACK_C_TSVS: frozenset[str] = frozenset(
    {
        "track_c_primevul_no_devign_projects.tsv",
        "track_c_combined_no_devign_projects.tsv",
    }
)
PRIMARY_TRACK_SPECS: tuple[tuple[str, str], ...] = (
    ("track_a_primevul", "track_a_primevul.tsv"),
    ("track_b_combined", "track_b_combined.tsv"),
    ("track_c_primevul_no_devign_projects", "track_c_primevul_no_devign_projects.tsv"),
    ("track_c_combined_no_devign_projects", "track_c_combined_no_devign_projects.tsv"),
)
VAL_AP_PARITY_TOL = 1e-6
MANDATORY_FLOOR_BASELINES: tuple[str, ...] = (
    "regex_rule.classic",
    "regex_rule.broad",
    "length_only",
)
_MIB = 1024.0 * 1024.0


class _WinProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def read_process_memory_bytes() -> dict[str, Optional[int]]:
    """Read current RSS, OS process peak RSS, and private memory bytes without external deps."""
    if sys.platform == "win32":
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            fn = k32.K32GetProcessMemoryInfo
            fn.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_WinProcessMemoryCountersEx),
                wintypes.DWORD,
            ]
            fn.restype = wintypes.BOOL
            pmc = _WinProcessMemoryCountersEx()
            pmc.cb = ctypes.sizeof(pmc)
            if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return {
                    "rss_bytes": int(pmc.WorkingSetSize),
                    "process_peak_rss_bytes": int(pmc.PeakWorkingSetSize),
                    "private_bytes": int(pmc.PrivateUsage),
                    "process_peak_commit_bytes": int(pmc.PeakPagefileUsage),
                }
        except OSError:
            pass

    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        rss_bytes: Optional[int] = None
        hwm_bytes: Optional[int] = None
        for line in proc_status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    rss_bytes = int(parts[1]) * 1024
            elif line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    hwm_bytes = int(parts[1]) * 1024
        if rss_bytes is not None or hwm_bytes is not None:
            return {
                "rss_bytes": rss_bytes,
                "process_peak_rss_bytes": hwm_bytes if hwm_bytes is not None else rss_bytes,
                "private_bytes": None,
                "process_peak_commit_bytes": None,
            }

    try:
        import resource

        max_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        scale = 1 if sys.platform == "darwin" else 1024
        peak_b = max_rss * scale
        return {
            "rss_bytes": peak_b,
            "process_peak_rss_bytes": peak_b,
            "private_bytes": None,
            "process_peak_commit_bytes": None,
        }
    except Exception:
        return {
            "rss_bytes": None,
            "process_peak_rss_bytes": None,
            "private_bytes": None,
            "process_peak_commit_bytes": None,
        }


def _bytes_to_mb(num_bytes: Optional[int]) -> Optional[float]:
    if num_bytes is None:
        return None
    return round(float(num_bytes) / _MIB, 3)


class ResourceTracker:
    """Thread-safe wall-clock timer and RSS/private-memory peak sampler for a single step/track."""

    def __init__(self, sample_interval_s: float = 0.05) -> None:
        self.sample_interval_s = float(sample_interval_s)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t_start = 0.0
        self.elapsed_seconds = 0.0
        self.rss_before_bytes: Optional[int] = None
        self.rss_after_bytes: Optional[int] = None
        self.peak_rss_bytes: Optional[int] = None
        self.peak_private_bytes: Optional[int] = None
        self.end_snap: dict[str, Optional[int]] = {}

    def sample(self) -> None:
        snap = read_process_memory_bytes()
        rss = snap.get("rss_bytes")
        priv = snap.get("private_bytes")
        with self._lock:
            if rss is not None and (self.peak_rss_bytes is None or rss > self.peak_rss_bytes):
                self.peak_rss_bytes = rss
            if priv is not None and (self.peak_private_bytes is None or priv > self.peak_private_bytes):
                self.peak_private_bytes = priv

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.sample_interval_s):
            self.sample()

    def start(self) -> None:
        snap = read_process_memory_bytes()
        self.rss_before_bytes = snap.get("rss_bytes")
        self.peak_rss_bytes = snap.get("rss_bytes")
        self.peak_private_bytes = snap.get("private_bytes")
        self._t_start = time.perf_counter()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.elapsed_seconds = round(time.perf_counter() - self._t_start, 3)
        self.sample()
        self.end_snap = read_process_memory_bytes()
        self.rss_after_bytes = self.end_snap.get("rss_bytes")

    def to_dict(self) -> dict[str, Any]:
        rss_before_mb = _bytes_to_mb(self.rss_before_bytes)
        rss_after_mb = _bytes_to_mb(self.rss_after_bytes)
        peak_rss_mb = _bytes_to_mb(self.peak_rss_bytes)
        peak_delta_mb: Optional[float] = None
        if self.peak_rss_bytes is not None and self.rss_before_bytes is not None:
            peak_delta_mb = round(max(0, self.peak_rss_bytes - self.rss_before_bytes) / _MIB, 3)
        return {
            "elapsed_seconds": float(self.elapsed_seconds),
            "rss_before_mb": rss_before_mb,
            "rss_after_mb": rss_after_mb,
            "peak_rss_mb": peak_rss_mb,
            "peak_rss_delta_mb": peak_delta_mb,
            "peak_private_mb": _bytes_to_mb(self.peak_private_bytes),
            "process_peak_rss_mb": _bytes_to_mb(self.end_snap.get("process_peak_rss_bytes")),
            "process_peak_commit_mb": _bytes_to_mb(self.end_snap.get("process_peak_commit_bytes")),
            "sampling_interval_seconds": self.sample_interval_s,
        }


@contextmanager
def measure_resource_usage(
    sample_interval_s: float = 0.05,
    *,
    collect_gc: bool = False,
) -> Iterator[ResourceTracker]:
    """Measure wall-clock time and peak RSS/private RAM over the wrapped block."""
    if collect_gc:
        gc.collect()
    tracker = ResourceTracker(sample_interval_s=sample_interval_s)
    tracker.start()
    try:
        yield tracker
    finally:
        tracker.stop()


def assert_safe_val_paths(repo_root: Path, paths: Sequence[Path]) -> None:
    """Abort if validation-stage paths reference test, Devign, processed, or raw artifacts."""
    resolved_root = repo_root.resolve()
    for path in paths:
        resolved = path.resolve()
        try:
            rel_parts = [part.lower() for part in resolved.relative_to(resolved_root).parts]
        except ValueError:
            rel_parts = [resolved.name.lower()]
        for idx, part in enumerate(rel_parts):
            # Allow Track C TSVs whose filename intentionally includes 'no_devign_projects'.
            if (
                idx == len(rel_parts) - 1
                and part in ALLOWED_TRACK_C_TSVS
                and (len(rel_parts) < 2 or rel_parts[-2] == "splits")
            ):
                continue
            for forbidden in FORBIDDEN_VAL_TERMS:
                if forbidden in part:
                    raise AssertionError(
                        f"Forbidden validation input path '{resolved}': matched '{forbidden}'."
                    )


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 of an existing file."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing for provenance hash: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_provenance_hashes(repo_root: Path, cfg_path: Path) -> dict[str, str]:
    """Hash experiment config plus frozen eval and split manifests."""
    splits_root = repo_root / "ml" / "data" / "splits"
    return {
        "config_sha256": sha256_file(cfg_path),
        "eval_manifest_sha256": sha256_file(splits_root / "eval_manifest.json"),
        "splits_manifest_sha256": sha256_file(splits_root / "splits_manifest.json"),
    }


def verify_provenance_matches(
    expected: Mapping[str, Any],
    actual: Mapping[str, str],
) -> None:
    """Abort if config or manifest SHA-256 hashes changed since validation."""
    for key in ("config_sha256", "eval_manifest_sha256", "splits_manifest_sha256"):
        exp_val = expected.get(key)
        act_val = actual.get(key)
        if not exp_val or exp_val != act_val:
            raise RuntimeError(
                f"Frozen validation provenance mismatch for '{key}': "
                f"expected {exp_val!r}, got {act_val!r}. "
                "Re-run '--stage val' before running '--stage test'."
            )


def find_git_exe(repo_root: Path) -> Optional[str]:
    """Locate git on PATH or via local GitHub Desktop installation."""
    git_exe = shutil.which("git")
    if git_exe:
        return git_exe
    if not (repo_root / ".git").exists():
        return None
    local_app = Path.home() / "AppData" / "Local" / "GitHubDesktop"
    if local_app.is_dir():
        candidates = sorted(local_app.glob("app-*/resources/app/git/cmd/git.exe"))
        if candidates:
            return str(candidates[-1])
    return None


def capture_env_snapshot(repo_root: Path) -> dict[str, Any]:
    """Run scripts/capture_env.py and resolve git_dirty via GitHub Desktop git if needed."""
    capture_script = repo_root / "scripts" / "capture_env.py"
    if not capture_script.is_file():
        return {"error": f"Missing {capture_script}"}
    spec = importlib.util.spec_from_file_location("vulnformer_capture_env", capture_script)
    if spec is None or spec.loader is None:
        return {"error": f"Could not load {capture_script}"}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.collect_env_info(repo_root=repo_root)

    if env.get("git_dirty") is None and (repo_root / ".git").exists():
        git_exe = find_git_exe(repo_root)
        if git_exe:
            try:
                proc = subprocess.run(
                    [git_exe, "-C", str(repo_root), "status", "--porcelain"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if proc.returncode == 0:
                    env["git_dirty"] = bool(proc.stdout.strip())
            except (OSError, subprocess.SubprocessError):
                pass
    return env


def enforce_clean_git_or_allow_dirty(
    env: Mapping[str, Any],
    *,
    allow_dirty: bool,
) -> None:
    """Refuse to write experiment outputs when git_dirty is True or None unless --allow-dirty."""
    git_dirty = env.get("git_dirty")
    if git_dirty is not False and not allow_dirty:
        status_label = "git_dirty=True" if git_dirty is True else "git_dirty=None"
        raise RuntimeError(
            f"Working tree state is {status_label}. "
            "Commit/clean changes first (git_dirty=False) or pass --allow-dirty to write results."
        )


def load_clean_rows_by_id(
    parquet_path: Path,
    batch_size: int = 10_000,
) -> dict[str, dict[str, Any]]:
    """Load clean Parquet rows keyed by unique ID."""
    pf = pq.ParquetFile(parquet_path)
    out: dict[str, dict[str, Any]] = {}
    for batch in pf.iter_batches(
        batch_size=batch_size,
        columns=["id", "source_dataset", "project", "commit", "function_code", "label"],
    ):
        data = batch.to_pydict()
        for row_id, ds_name, proj, commit, code, lbl in zip(
            data["id"],
            data["source_dataset"],
            data["project"],
            data["commit"],
            data["function_code"],
            data["label"],
        ):
            out[str(row_id)] = {
                "id": str(row_id),
                "source_dataset": str(ds_name),
                "project": str(proj),
                "commit": str(commit),
                "function_code": str(code),
                "label": int(lbl),
            }
    return out


def load_track_dataset(
    tsv_path: Path,
    clean_maps: Mapping[str, Mapping[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Materialize rows for a split TSV from preloaded clean Parquet ID maps."""
    track_meta = read_track_rows(tsv_path)
    return [clean_maps[m["source_dataset"]][m["id"]] for m in track_meta]


def group_ids_for_rows(
    rows: Sequence[Mapping[str, Any]],
    normalizer: CommitNormalizer,
) -> list[str]:
    """Build normalized ``project\\tcommit`` group identifiers per row."""
    groups: list[str] = []
    for row in rows:
        norm = normalizer.normalize(row["project"], row["commit"])
        groups.append(f"{norm.project_key}\t{norm.canonical_commit}")
    return groups


def evaluate_scored_with_thresholds_and_ci(
    *,
    y_true: Sequence[int],
    scores: Sequence[float],
    group_ids: Sequence[str],
    frozen_thresholds: Mapping[str, float],
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate continuous predictions with standard metrics, frozen thresholds, and cluster CIs."""
    metrics_out = evaluate_score_predictions(
        y_true,
        scores,
        group_ids=group_ids,
        group_ks=(1, 3),
        threshold=float(frozen_thresholds["f1_optimal"]),
    )
    metrics_out["operating_point_val_fpr_1pct"] = metrics_at_threshold(
        y_true, scores, float(frozen_thresholds["fpr_1pct"])
    )
    metrics_out["operating_point_val_fpr_5pct"] = metrics_at_threshold(
        y_true, scores, float(frozen_thresholds["fpr_5pct"])
    )
    metrics_out["bootstrap_ci"] = bootstrap_commit_group_cis(
        y_true,
        scores,
        group_ids,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return metrics_out
