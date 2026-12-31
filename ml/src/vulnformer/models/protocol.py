"""Shared evaluation protocol: path safety guards, provenance hashes, git gate, and data loaders."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping, Optional, Sequence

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
