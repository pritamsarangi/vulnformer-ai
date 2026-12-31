"""One-time frozen test and Devign evaluation runner."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from vulnformer.data.commits import CommitNormalizer
from vulnformer.data.common import is_devign_project, write_json_lf
from vulnformer.data.splits import read_track_rows
from vulnformer.eval.metrics import average_precision, recall_at_fpr
from vulnformer.models import protocol
from vulnformer.models.linear_baselines import (
    fit_length_baseline,
    fit_tfidf_logreg,
    make_vectorizer,
    score_length_baseline,
    select_f1_optimal_threshold,
)
from vulnformer.models.regex_baseline import evaluate_regex_rule_sets


def assert_val_ap_parity(
    model_name: str,
    *,
    frozen_val_ap: float,
    refitted_val_ap: float,
) -> dict[str, Any]:
    """Assert refitted model's validation average precision matches frozen value within tolerance."""
    abs_diff = abs(refitted_val_ap - frozen_val_ap)
    if abs_diff > protocol.VAL_AP_PARITY_TOL:
        raise AssertionError(
            f"Validation average precision parity check failed for '{model_name}': "
            f"frozen={frozen_val_ap:.12f}, refitted={refitted_val_ap:.12f}, "
            f"diff={abs_diff:.3e} > {protocol.VAL_AP_PARITY_TOL}"
        )
    return {
        "frozen_val_ap": float(frozen_val_ap),
        "refitted_val_ap": float(refitted_val_ap),
        "abs_diff": float(abs_diff),
        "tolerance": protocol.VAL_AP_PARITY_TOL,
        "passed": True,
    }


def fit_and_score_frozen_tfidf(
    *,
    track_name: str,
    train_rows: Sequence[Mapping[str, Any]],
    val_payload: Mapping[str, Any],
    eval_targets: Mapping[str, Mapping[str, Any]],
    frozen_entry: Mapping[str, Any],
    seed: int,
    max_iter: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """Refit frozen TF-IDF config, assert validation AP parity, and score eval targets once."""
    best_cfg = frozen_entry["best_config"]
    frozen_thresholds = frozen_entry["frozen_thresholds"]
    frozen_val_ap = float(frozen_entry["validation_metrics"]["average_precision"])

    vectorizer = make_vectorizer(best_cfg)
    X_train = vectorizer.fit_transform([r["function_code"] for r in train_rows])
    train_labels = [int(r["label"]) for r in train_rows]
    clf, fit_diag = fit_tfidf_logreg(
        X_train,
        train_labels,
        c_val=float(best_cfg["C"]),
        class_weight=best_cfg.get("class_weight"),
        seed=seed,
        max_iter=max_iter,
    )

    val_scores = [
        float(p)
        for p in clf.predict_proba(vectorizer.transform(val_payload["codes"]))[:, 1]
    ]
    refit_val_ap = average_precision(val_payload["labels"], val_scores)
    parity = assert_val_ap_parity(
        f"tfidf_logreg.{track_name}",
        frozen_val_ap=frozen_val_ap,
        refitted_val_ap=refit_val_ap,
    )

    evaluated: dict[str, Any] = {
        "train_rows": len(train_rows),
        "train_positives": sum(train_labels),
        "vocab_size": int(len(vectorizer.vocabulary_)),
        "frozen_config": dict(best_cfg),
        "frozen_thresholds": dict(frozen_thresholds),
        "fit_diagnostics": fit_diag,
        "val_parity_recheck": parity,
        "evals": {},
    }
    for eval_name, payload in eval_targets.items():
        X_eval = vectorizer.transform(payload["codes"])
        scores = [float(p) for p in clf.predict_proba(X_eval)[:, 1]]
        evaluated["evals"][eval_name] = protocol.evaluate_scored_with_thresholds_and_ci(
            y_true=payload["labels"],
            scores=scores,
            group_ids=payload["groups"],
            frozen_thresholds=frozen_thresholds,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    return evaluated


def require_both_classes(split_name: str, labels: Sequence[int]) -> None:
    """Fail loudly with context if a split lacks positive or negative samples."""
    pos = sum(int(x) for x in labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        raise ValueError(
            f"Secondary Devign split '{split_name}' must contain both positive and negative "
            f"classes (got rows={len(labels)}, positives={pos}, negatives={neg})."
        )


def run_secondary_devign_ablation(
    *,
    splits_root: Path,
    devign_clean_map: Mapping[str, dict[str, Any]],
    normalizer: CommitNormalizer,
    frozen_cfg: Mapping[str, Any],
    seed: int,
    max_iter: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    """Run clearly separated Devign-only FFmpeg <-> qemu 85/15 cross-project transfer check."""

    def _eval_direction(
        train_file: str,
        val_file: str,
        test_file: str,
    ) -> dict[str, Any]:
        tr_rows = protocol.load_track_dataset(splits_root / train_file, {"devign": devign_clean_map})
        va_rows = protocol.load_track_dataset(splits_root / val_file, {"devign": devign_clean_map})
        te_rows = protocol.load_track_dataset(splits_root / test_file, {"devign": devign_clean_map})

        tr_labels = [int(r["label"]) for r in tr_rows]
        va_labels = [int(r["label"]) for r in va_rows]
        te_labels = [int(r["label"]) for r in te_rows]
        require_both_classes(train_file, tr_labels)
        require_both_classes(val_file, va_labels)
        require_both_classes(test_file, te_labels)

        vectorizer = make_vectorizer(frozen_cfg)
        X_tr = vectorizer.fit_transform([r["function_code"] for r in tr_rows])
        clf, fit_diag = fit_tfidf_logreg(
            X_tr,
            tr_labels,
            c_val=float(frozen_cfg["C"]),
            class_weight=frozen_cfg.get("class_weight"),
            seed=seed,
            max_iter=max_iter,
        )

        va_scores = [
            float(p)
            for p in clf.predict_proba(
                vectorizer.transform([r["function_code"] for r in va_rows])
            )[:, 1]
        ]
        va_thresholds = {
            "f1_optimal": select_f1_optimal_threshold(va_labels, va_scores),
            "fpr_1pct": recall_at_fpr(va_labels, va_scores, 0.01)["threshold"],
            "fpr_5pct": recall_at_fpr(va_labels, va_scores, 0.05)["threshold"],
        }
        va_groups = protocol.group_ids_for_rows(va_rows, normalizer)

        te_scores = [
            float(p)
            for p in clf.predict_proba(
                vectorizer.transform([r["function_code"] for r in te_rows])
            )[:, 1]
        ]
        te_groups = protocol.group_ids_for_rows(te_rows, normalizer)

        return {
            "train_rows": len(tr_rows),
            "val_rows": len(va_rows),
            "test_rows": len(te_rows),
            "fit_diagnostics": fit_diag,
            "val_frozen_thresholds": va_thresholds,
            "val_metrics": protocol.evaluate_scored_with_thresholds_and_ci(
                y_true=va_labels,
                scores=va_scores,
                group_ids=va_groups,
                frozen_thresholds=va_thresholds,
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "test_metrics": protocol.evaluate_scored_with_thresholds_and_ci(
                y_true=te_labels,
                scores=te_scores,
                group_ids=te_groups,
                frozen_thresholds=va_thresholds,
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
        }

    return {
        "experiment_type": "secondary_two_group_ablation",
        "warning": (
            "Devign holds only N=2 projects (FFmpeg and qemu). "
            "Never compare against primary PrimeVul benchmark numbers."
        ),
        "never_comparable_to_primary_benchmark": True,
        "ffmpeg_to_qemu": _eval_direction(
            "secondary_devign_ffmpeg_train.tsv",
            "secondary_devign_ffmpeg_val.tsv",
            "secondary_devign_qemu_clean.tsv",
        ),
        "qemu_to_ffmpeg": _eval_direction(
            "secondary_devign_qemu_train.tsv",
            "secondary_devign_qemu_val.tsv",
            "secondary_devign_ffmpeg_clean.tsv",
        ),
    }


def run_test_stage(
    repo_root: Path,
    cfg: Mapping[str, Any],
    *,
    cfg_path: Path,
    config_rel: str,
    dev_run: bool = False,
    force: bool = False,
    allow_dirty: bool = False,
    selected_tracks: Optional[Sequence[str]] = None,
    output_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run final one-time test and Devign evaluation using frozen validation artifacts."""
    if dev_run:
        raise ValueError("--dev-run is only supported with '--stage val', never '--stage test'.")
    if selected_tracks:
        raise ValueError("--tracks is only supported with '--stage val', never '--stage test'.")
    if output_path is not None:
        raise ValueError("--output is only supported with '--stage val', never '--stage test'.")

    env = protocol.capture_env_snapshot(repo_root)
    protocol.enforce_clean_git_or_allow_dirty(env, allow_dirty=allow_dirty)

    test_out = repo_root / str(cfg.get("test_output_path", "results/phase1_baselines_test.json"))
    if test_out.is_file() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing test output '{test_out}' without --force."
        )

    val_out_path = repo_root / str(cfg.get("val_output_path", "results/phase1_baselines_val.json"))
    if not val_out_path.is_file():
        raise FileNotFoundError(
            f"Missing frozen validation results '{val_out_path}'. "
            "Run '--stage val' before running '--stage test'."
        )

    val_frozen = json.loads(val_out_path.read_text(encoding="utf-8"))
    if val_frozen.get("dev_run"):
        raise ValueError("Cannot run '--stage test' from a '--dev-run' validation file.")
    if val_frozen.get("partial_tracks_run"):
        raise ValueError(
            "Cannot run '--stage test' from a partial '--tracks' validation file; "
            "re-run full '--stage val' across all primary tracks."
        )

    actual_prov = protocol.compute_provenance_hashes(repo_root, cfg_path)
    protocol.verify_provenance_matches(val_frozen.get("provenance", {}), actual_prov)

    t_start = time.perf_counter()
    batch_size = int(cfg.get("batch_size", 10_000))
    seed = int(cfg.get("seed", 42))
    max_iter = int(cfg.get("tfidf_grid", {}).get("max_iter", 1000))
    n_bootstrap = int(cfg.get("bootstrap_iterations", 500))

    splits_root = repo_root / "ml" / "data" / "splits"
    clean_root = repo_root / "ml" / "data" / "clean"
    eval_manifest = json.loads((splits_root / "eval_manifest.json").read_text(encoding="utf-8"))

    clean_maps = {
        "primevul": protocol.load_clean_rows_by_id(clean_root / "primevul_train_clean.parquet", batch_size),
        "bigvul": protocol.load_clean_rows_by_id(clean_root / "bigvul_clean.parquet", batch_size),
    }
    loaded_tracks = {
        track_name: protocol.load_track_dataset(splits_root / tsv_file, clean_maps)
        for track_name, tsv_file in protocol.PRIMARY_TRACK_SPECS
    }
    for track_name in ("track_c_primevul_no_devign_projects", "track_c_combined_no_devign_projects"):
        for row in loaded_tracks[track_name]:
            if is_devign_project(row["project"]):
                raise AssertionError(
                    f"Track '{track_name}' contains Devign project {row['project']!r} ({row['id']!r})."
                )

    pv_val_rows = list(
        protocol.load_clean_rows_by_id(clean_root / "primevul_validation.parquet", batch_size).values()
    )
    pv_test_rows = list(
        protocol.load_clean_rows_by_id(clean_root / "primevul_test.parquet", batch_size).values()
    )
    devign_all_map = protocol.load_clean_rows_by_id(clean_root / "devign_eval.parquet", batch_size)
    devign_scoring_meta = read_track_rows(splits_root / "devign_scoring_ids.tsv")
    expected_dev_count = int(eval_manifest["eval_sets"]["devign_scoring"]["row_count"])
    if len(devign_scoring_meta) != expected_dev_count:
        raise AssertionError(
            f"devign_scoring_ids.tsv count {len(devign_scoring_meta)} != manifest {expected_dev_count}"
        )
    devign_scoring_rows = [devign_all_map[m["id"]] for m in devign_scoring_meta]
    devign_scoring_map = {r["id"]: r for r in devign_scoring_rows}

    normalizer = CommitNormalizer.from_project_commits(
        [
            (r["project"], r["commit"])
            for r in (*loaded_tracks["track_b_combined"], *pv_val_rows, *pv_test_rows, *devign_scoring_rows)
        ]
    )

    val_payload = {
        "codes": [r["function_code"] for r in pv_val_rows],
        "labels": [int(r["label"]) for r in pv_val_rows],
    }
    eval_targets = {
        "primevul_test": {
            "codes": [r["function_code"] for r in pv_test_rows],
            "labels": [int(r["label"]) for r in pv_test_rows],
            "groups": protocol.group_ids_for_rows(pv_test_rows, normalizer),
        },
        "devign_scoring": {
            "codes": [r["function_code"] for r in devign_scoring_rows],
            "labels": [int(r["label"]) for r in devign_scoring_rows],
            "groups": protocol.group_ids_for_rows(devign_scoring_rows, normalizer),
        },
    }

    regex_results = {
        eval_name: evaluate_regex_rule_sets(cfg["regex_rule_sets"], target["codes"], target["labels"])
        for eval_name, target in eval_targets.items()
    }

    len_frozen_map = val_frozen["baselines"]["length_only"]
    length_results: dict[str, Any] = {}
    for track_name, train_rows in loaded_tracks.items():
        len_entry = len_frozen_map[track_name]
        len_clf, len_diag = fit_length_baseline(
            [r["function_code"] for r in train_rows],
            [int(r["label"]) for r in train_rows],
            seed=seed,
            max_iter=max_iter,
        )
        recheck_scores = score_length_baseline(len_clf, val_payload["codes"])
        recheck_ap = average_precision(val_payload["labels"], recheck_scores)
        parity = assert_val_ap_parity(
            f"length_only.{track_name}",
            frozen_val_ap=float(len_entry["validation_metrics"]["average_precision"]),
            refitted_val_ap=recheck_ap,
        )
        length_results[track_name] = {
            "fit_diagnostics": len_diag,
            "val_parity_recheck": parity,
            "frozen_thresholds": dict(len_entry["frozen_thresholds"]),
            "evals": {
                eval_name: protocol.evaluate_scored_with_thresholds_and_ci(
                    y_true=target["labels"],
                    scores=score_length_baseline(len_clf, target["codes"]),
                    group_ids=target["groups"],
                    frozen_thresholds=len_entry["frozen_thresholds"],
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )
                for eval_name, target in eval_targets.items()
            },
        }

    tf_frozen_map = val_frozen["baselines"]["tfidf_logreg"]
    tfidf_results = {
        "standard": {
            track_name: fit_and_score_frozen_tfidf(
                track_name=track_name,
                train_rows=loaded_tracks[track_name],
                val_payload=val_payload,
                eval_targets=eval_targets,
                frozen_entry=tf_frozen_map[track_name],
                seed=seed,
                max_iter=max_iter,
                n_bootstrap=n_bootstrap,
            )
            for track_name in ("track_a_primevul", "track_b_combined")
        },
        "strict_project_external_no_devign_projects": {
            track_name: fit_and_score_frozen_tfidf(
                track_name=track_name,
                train_rows=loaded_tracks[track_name],
                val_payload=val_payload,
                eval_targets={"devign_scoring": eval_targets["devign_scoring"]},
                frozen_entry=tf_frozen_map[track_name],
                seed=seed,
                max_iter=max_iter,
                n_bootstrap=n_bootstrap,
            )
            for track_name in (
                "track_c_primevul_no_devign_projects",
                "track_c_combined_no_devign_projects",
            )
        },
    }

    secondary_devign = run_secondary_devign_ablation(
        splits_root=splits_root,
        devign_clean_map=devign_scoring_map,
        normalizer=normalizer,
        frozen_cfg=tf_frozen_map["track_a_primevul"]["best_config"],
        seed=seed,
        max_iter=max_iter,
        n_bootstrap=n_bootstrap,
    )

    output = {
        "schema_version": 1,
        "stage": "test",
        "mandatory_floor_baselines": list(protocol.MANDATORY_FLOOR_BASELINES),
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "config_file": config_rel,
        "frozen_validation_file": str(cfg.get("val_output_path", "results/phase1_baselines_val.json")),
        "seed": seed,
        "provenance": actual_prov,
        "environment": env,
        "eval_sets_evaluated": {
            "primevul_test": {
                "rows": len(pv_test_rows),
                "positives": sum(eval_targets["primevul_test"]["labels"]),
            },
            "devign_scoring": {
                "rows": len(devign_scoring_rows),
                "positives": sum(eval_targets["devign_scoring"]["labels"]),
            },
        },
        "baselines": {
            "regex_rule": regex_results,
            "length_only": length_results,
            "tfidf_logreg": tfidf_results,
        },
        "secondary_devign_ablation": secondary_devign,
    }
    write_json_lf(test_out, output)
    return output
