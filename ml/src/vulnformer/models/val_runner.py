"""Validation tuning stage runner (strictly isolated from PrimeVul test and Devign)."""

from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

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


TRACKS_REQUIRING_BIGVUL: frozenset[str] = frozenset(
    {"track_b_combined", "track_c_combined_no_devign_projects"}
)


def resolve_validation_tracks(
    selected_tracks: Optional[Sequence[str]],
    *,
    dev_run: bool,
) -> tuple[tuple[tuple[str, str], ...], bool]:
    """Validate and resolve validation tracks and whether this is a partial track run."""
    parsed: list[str] = []
    seen: set[str] = set()
    for raw in selected_tracks or ():
        for part in str(raw).split(","):
            name = part.strip()
            if name and name not in seen:
                seen.add(name)
                parsed.append(name)

    if dev_run:
        if parsed and parsed != ["track_d_dev_small"]:
            raise ValueError(
                "--tracks cannot be combined with --dev-run "
                "(use '--tracks track_a_primevul' without --dev-run)."
            )
        return (("track_d_dev_small", "track_d_dev_small.tsv"),), False

    if not parsed:
        return protocol.PRIMARY_TRACK_SPECS, False

    valid_map = dict(protocol.PRIMARY_TRACK_SPECS)
    unknown = [name for name in parsed if name not in valid_map]
    if unknown:
        raise ValueError(
            f"Unknown validation track(s): {unknown}. "
            f"Valid tracks: {list(valid_map.keys())}."
        )
    resolved = tuple((name, tsv) for name, tsv in protocol.PRIMARY_TRACK_SPECS if name in seen)
    partial = len(resolved) < len(protocol.PRIMARY_TRACK_SPECS)
    return resolved, partial


def _max_opt(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    return max(present) if present else None


def run_validation_stage(
    repo_root: Path,
    cfg: Mapping[str, Any],
    *,
    cfg_path: Path,
    config_rel: str,
    dev_run: bool = False,
    allow_dirty: bool = False,
    selected_tracks: Optional[Sequence[str]] = None,
    output_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run Task 4 validation tuning strictly on training tracks and PrimeVul validation."""
    env = protocol.capture_env_snapshot(repo_root)
    protocol.enforce_clean_git_or_allow_dirty(env, allow_dirty=allow_dirty)

    t_start = time.perf_counter()
    batch_size = int(cfg.get("batch_size", 10_000))
    seed = int(cfg.get("seed", 42))
    max_iter = int(cfg.get("tfidf_grid", {}).get("max_iter", 1000))
    n_bootstrap = int(cfg.get("bootstrap_iterations", 500))

    track_specs, partial_tracks_run = resolve_validation_tracks(
        selected_tracks, dev_run=dev_run
    )
    need_bigvul = any(name in TRACKS_REQUIRING_BIGVUL for name, _ in track_specs)

    input_paths: dict[str, Path] = {
        f"{name}_tsv": repo_root / "ml" / "data" / "splits" / fname
        for name, fname in track_specs
    }
    input_paths["primevul_train_clean"] = (
        repo_root / "ml" / "data" / "clean" / "primevul_train_clean.parquet"
    )
    if need_bigvul:
        input_paths["bigvul_clean"] = (
            repo_root / "ml" / "data" / "clean" / "bigvul_clean.parquet"
        )
    input_paths["primevul_validation"] = (
        repo_root / "ml" / "data" / "clean" / "primevul_validation.parquet"
    )

    protocol.assert_safe_val_paths(repo_root, list(input_paths.values()))
    provenance = protocol.compute_provenance_hashes(repo_root, cfg_path)

    with protocol.measure_resource_usage(collect_gc=True) as load_mon:
        clean_maps: dict[str, dict[str, dict[str, Any]]] = {
            "primevul": protocol.load_clean_rows_by_id(
                input_paths["primevul_train_clean"], batch_size
            ),
        }
        if need_bigvul:
            clean_maps["bigvul"] = protocol.load_clean_rows_by_id(
                input_paths["bigvul_clean"], batch_size
            )
        load_mon.sample()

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
        load_mon.sample()

    with protocol.measure_resource_usage(collect_gc=False) as regex_mon:
        regex_val = evaluate_regex_rule_sets(cfg["regex_rule_sets"], val_codes, val_labels)
        regex_mon.sample()

    length_val: dict[str, Any] = {}
    tfidf_val: dict[str, Any] = {}
    track_resources: dict[str, Any] = {}
    for track_name, train_rows in loaded_tracks.items():
        with protocol.measure_resource_usage(collect_gc=True) as len_mon:
            len_clf, len_diag = fit_length_baseline(
                [r["function_code"] for r in train_rows],
                [int(r["label"]) for r in train_rows],
                seed=seed,
                max_iter=max_iter,
            )
            len_mon.sample()
            len_scores = score_length_baseline(len_clf, val_codes)
            len_thresholds = {
                "f1_optimal": select_f1_optimal_threshold(val_labels, len_scores),
                "fpr_1pct": recall_at_fpr(val_labels, len_scores, 0.01)["threshold"],
                "fpr_5pct": recall_at_fpr(val_labels, len_scores, 0.05)["threshold"],
            }
            len_metrics = protocol.evaluate_scored_with_thresholds_and_ci(
                y_true=val_labels,
                scores=len_scores,
                group_ids=val_groups,
                frozen_thresholds=len_thresholds,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            len_mon.sample()

        len_res = len_mon.to_dict()
        length_val[track_name] = {
            "train_rows": len(train_rows),
            "train_positives": sum(int(r["label"]) for r in train_rows),
            "elapsed_seconds": len_res["elapsed_seconds"],
            "resource_usage": len_res,
            "fit_diagnostics": len_diag,
            "frozen_thresholds": len_thresholds,
            "validation_metrics": len_metrics,
        }

        tfidf_entry = tune_track_on_validation(
            track_name, train_rows, val_rows, val_groups, cfg
        )
        tfidf_val[track_name] = tfidf_entry
        tf_res = tfidf_entry["resource_usage"]

        track_resources[track_name] = {
            "train_rows": len(train_rows),
            "train_positives": sum(int(r["label"]) for r in train_rows),
            "elapsed_seconds": round(
                float(len_res["elapsed_seconds"]) + float(tf_res["elapsed_seconds"]), 3
            ),
            "length_only_elapsed_seconds": len_res["elapsed_seconds"],
            "tfidf_logreg_elapsed_seconds": tf_res["elapsed_seconds"],
            "peak_rss_mb": _max_opt([len_res.get("peak_rss_mb"), tf_res.get("peak_rss_mb")]),
            "peak_private_mb": _max_opt(
                [len_res.get("peak_private_mb"), tf_res.get("peak_private_mb")]
            ),
            "process_peak_rss_mb": _max_opt(
                [len_res.get("process_peak_rss_mb"), tf_res.get("process_peak_rss_mb")]
            ),
        }
        gc.collect()

    elapsed_seconds = round(time.perf_counter() - t_start, 3)
    end_mem = protocol.read_process_memory_bytes()
    process_peak_rss_mb = protocol._bytes_to_mb(end_mem.get("process_peak_rss_bytes"))
    process_peak_commit_mb = protocol._bytes_to_mb(end_mem.get("process_peak_commit_bytes"))
    load_res = load_mon.to_dict()
    regex_res = regex_mon.to_dict()

    output: dict[str, Any] = {
        "schema_version": 1,
        "stage": "validation",
        "dev_run": bool(dev_run),
        "partial_tracks_run": bool(partial_tracks_run),
        "selected_tracks": [name for name, _ in track_specs],
        "never_used_for_reported_results": bool(dev_run or partial_tracks_run),
        "mandatory_floor_baselines": list(protocol.MANDATORY_FLOOR_BASELINES),
        "elapsed_seconds": elapsed_seconds,
        "peak_rss_mb": process_peak_rss_mb,
        "peak_private_mb": _max_opt(
            [
                load_res.get("peak_private_mb"),
                regex_res.get("peak_private_mb"),
                *(r.get("peak_private_mb") for r in track_resources.values()),
            ]
        ),
        "process_peak_commit_mb": process_peak_commit_mb,
        "stage_resources": {
            "data_loading": load_res,
            "regex_rule": regex_res,
        },
        "track_resources": track_resources,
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
    if output_path is not None:
        out_path = output_path if output_path.is_absolute() else (repo_root / output_path)
    else:
        out_key = "dev_output_path" if dev_run else "val_output_path"
        default_out = (
            "results/phase1_baselines_dev.json" if dev_run else "results/phase1_baselines_val.json"
        )
        out_path = repo_root / str(cfg.get(out_key, default_out))
    test_default = (
        repo_root / str(cfg.get("test_output_path", "results/phase1_baselines_test.json"))
    ).resolve()
    if out_path.resolve() == test_default:
        raise ValueError("Validation stage cannot write to test_output_path.")
    write_json_lf(out_path, output)
    return output
