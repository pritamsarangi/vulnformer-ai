"""Validation tuning stage runner (strictly isolated from PrimeVul test and Devign)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping

from vulnformer.data.commits import CommitNormalizer
from vulnformer.data.common import is_devign_project, write_json_lf
from vulnformer.eval.metrics import recall_at_fpr
from vulnformer.models import protocol
from vulnformer.models.linear_baselines import (
    fit_length_baseline,
    score_length_baseline,
    select_f1_optimal_threshold,
    tune_track_on_validation,
)
from vulnformer.models.regex_baseline import evaluate_regex_rule_sets


def run_validation_stage(
    repo_root: Path,
    cfg: Mapping[str, Any],
    *,
    cfg_path: Path,
    config_rel: str,
    dev_run: bool = False,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Run Task 4 validation tuning strictly on training tracks and PrimeVul validation."""
    env = protocol.capture_env_snapshot(repo_root)
    protocol.enforce_clean_git_or_allow_dirty(env, allow_dirty=allow_dirty)

    t_start = time.perf_counter()
    batch_size = int(cfg.get("batch_size", 10_000))
    seed = int(cfg.get("seed", 42))
    max_iter = int(cfg.get("tfidf_grid", {}).get("max_iter", 1000))
    n_bootstrap = int(cfg.get("bootstrap_iterations", 500))

    if dev_run:
        track_specs: tuple[tuple[str, str], ...] = (
            ("track_d_dev_small", "track_d_dev_small.tsv"),
        )
        input_paths: dict[str, Path] = {
            "track_d_tsv": repo_root / "ml" / "data" / "splits" / "track_d_dev_small.tsv",
            "primevul_train_clean": repo_root / "ml" / "data" / "clean" / "primevul_train_clean.parquet",
            "primevul_validation": repo_root / "ml" / "data" / "clean" / "primevul_validation.parquet",
        }
    else:
        track_specs = protocol.PRIMARY_TRACK_SPECS
        input_paths = {
            **{
                f"{name}_tsv": repo_root / "ml" / "data" / "splits" / fname
                for name, fname in track_specs
            },
            "primevul_train_clean": repo_root / "ml" / "data" / "clean" / "primevul_train_clean.parquet",
            "bigvul_clean": repo_root / "ml" / "data" / "clean" / "bigvul_clean.parquet",
            "primevul_validation": repo_root / "ml" / "data" / "clean" / "primevul_validation.parquet",
        }

    protocol.assert_safe_val_paths(repo_root, list(input_paths.values()))
    provenance = protocol.compute_provenance_hashes(repo_root, cfg_path)

    clean_maps: dict[str, dict[str, dict[str, Any]]] = {
        "primevul": protocol.load_clean_rows_by_id(input_paths["primevul_train_clean"], batch_size),
    }
    if "bigvul_clean" in input_paths:
        clean_maps["bigvul"] = protocol.load_clean_rows_by_id(input_paths["bigvul_clean"], batch_size)

    loaded_tracks: dict[str, list[dict[str, Any]]] = {}
    for track_name, tsv_file in track_specs:
        loaded_tracks[track_name] = protocol.load_track_dataset(
            repo_root / "ml" / "data" / "splits" / tsv_file, clean_maps
        )
        if "_no_devign_projects" in track_name:
            for row in loaded_tracks[track_name]:
                if is_devign_project(row["project"]):
                    raise AssertionError(
                        f"Track '{track_name}' contains Devign project {row['project']!r}."
                    )

    val_rows = list(
        protocol.load_clean_rows_by_id(input_paths["primevul_validation"], batch_size).values()
    )
    all_train_rows = [r for rows in loaded_tracks.values() for r in rows]
    normalizer = CommitNormalizer.from_project_commits(
        [(r["project"], r["commit"]) for r in (*all_train_rows, *val_rows)]
    )

    val_codes = [r["function_code"] for r in val_rows]
    val_labels = [int(r["label"]) for r in val_rows]
    val_groups = protocol.group_ids_for_rows(val_rows, normalizer)

    regex_val = evaluate_regex_rule_sets(cfg["regex_rule_sets"], val_codes, val_labels)

    length_val: dict[str, Any] = {}
    tfidf_val: dict[str, Any] = {}
    for track_name, train_rows in loaded_tracks.items():
        len_clf, len_diag = fit_length_baseline(
            [r["function_code"] for r in train_rows],
            [int(r["label"]) for r in train_rows],
            seed=seed,
            max_iter=max_iter,
        )
        len_scores = score_length_baseline(len_clf, val_codes)
        len_thresholds = {
            "f1_optimal": select_f1_optimal_threshold(val_labels, len_scores),
            "fpr_1pct": recall_at_fpr(val_labels, len_scores, 0.01)["threshold"],
            "fpr_5pct": recall_at_fpr(val_labels, len_scores, 0.05)["threshold"],
        }
        length_val[track_name] = {
            "train_rows": len(train_rows),
            "train_positives": sum(int(r["label"]) for r in train_rows),
            "fit_diagnostics": len_diag,
            "frozen_thresholds": len_thresholds,
            "validation_metrics": protocol.evaluate_scored_with_thresholds_and_ci(
                y_true=val_labels,
                scores=len_scores,
                group_ids=val_groups,
                frozen_thresholds=len_thresholds,
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
        }
        tfidf_val[track_name] = tune_track_on_validation(
            track_name, train_rows, val_rows, val_groups, cfg
        )

    elapsed_seconds = round(time.perf_counter() - t_start, 3)
    output: dict[str, Any] = {
        "schema_version": 1,
        "stage": "validation",
        "dev_run": bool(dev_run),
        "never_used_for_reported_results": bool(dev_run),
        "elapsed_seconds": elapsed_seconds,
        "config_file": config_rel,
        "seed": seed,
        "provenance": provenance,
        "environment": env,
        "allowed_inputs": [
            str(p.relative_to(repo_root)).replace("\\", "/") for p in input_paths.values()
        ],
        "validation_split": {
            "name": "primevul_validation",
            "rows": len(val_rows),
            "positives": sum(val_labels),
        },
        "baselines": {
            "regex_rule": regex_val,
            "length_only": length_val,
            "tfidf_logreg": tfidf_val,
        },
    }
    out_key = "dev_output_path" if dev_run else "val_output_path"
    default_out = "results/phase1_baselines_dev.json" if dev_run else "results/phase1_baselines_val.json"
    out_path = repo_root / str(cfg.get(out_key, default_out))
    write_json_lf(out_path, output)
    return output
