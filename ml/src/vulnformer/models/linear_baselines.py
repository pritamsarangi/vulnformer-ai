"""Linear and TF-IDF Logistic Regression baselines, threshold selection, and tuning."""

from __future__ import annotations

import time
from typing import Any, Mapping, Optional, Sequence
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from vulnformer.data.eda import tokenize_code_approx
from vulnformer.eval.metrics import average_precision, recall_at_fpr
from vulnformer.models.protocol import (
    evaluate_scored_with_thresholds_and_ci,
    measure_resource_usage,
)


def _length_features(codes: Sequence[str]) -> np.ndarray:
    counts = np.fromiter(
        (len(tokenize_code_approx(code)) for code in codes),
        dtype=np.float64,
        count=len(codes),
    )
    return np.log1p(counts).reshape(-1, 1)


def fit_with_diagnostics(
    clf: LogisticRegression,
    X_train: Any,
    y_train: np.ndarray,
    *,
    max_iter: int,
) -> dict[str, Any]:
    """Fit classifier while recording n_iter_ and any sklearn ConvergenceWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X_train, y_train)
    conv_warnings = [
        str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    n_iter = [int(x) for x in np.atleast_1d(clf.n_iter_).tolist()]
    return {
        "n_iter": n_iter,
        "max_iter": int(max_iter),
        "converged": len(conv_warnings) == 0,
        "convergence_warnings": conv_warnings,
    }


def fit_length_baseline(
    train_codes: Sequence[str],
    train_labels: Sequence[int],
    seed: int,
    max_iter: int = 1000,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Fit length-only Logistic Regression sanity model on log1p(approx_tokens)."""
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=int(max_iter),
        random_state=int(seed),
    )
    diag = fit_with_diagnostics(
        clf,
        _length_features(train_codes),
        np.asarray(train_labels, dtype=np.int64),
        max_iter=int(max_iter),
    )
    return clf, diag


def score_length_baseline(clf: LogisticRegression, codes: Sequence[str]) -> list[float]:
    return [float(p) for p in clf.predict_proba(_length_features(codes))[:, 1]]


def select_f1_optimal_threshold(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Pick the validation score cutoff ``score >= t`` maximizing F1."""
    pairs = sorted(zip(y_score, y_true), key=lambda x: float(x[0]), reverse=True)
    total_pos = sum(int(lbl) for _, lbl in pairs)
    if total_pos == 0:
        raise ValueError("Cannot select F1 threshold with zero positive labels.")

    tp = 0
    fp = 0
    best_tuple = (-1.0, -1.0, float(pairs[0][0]))
    idx = 0
    n = len(pairs)
    while idx < n:
        score = float(pairs[idx][0])
        while idx < n and float(pairs[idx][0]) == score:
            if int(pairs[idx][1]) == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        fn = total_pos - tp
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        candidate = (f1, prec, score)
        if candidate > best_tuple:
            best_tuple = candidate
    return float(best_tuple[2])


def make_vectorizer(vec_cfg: Mapping[str, Any]) -> TfidfVectorizer:
    """Create C/C++ code-aware TF-IDF vectorizer."""
    return TfidfVectorizer(
        tokenizer=tokenize_code_approx,
        token_pattern=None,
        lowercase=False,
        ngram_range=tuple(int(x) for x in vec_cfg["ngram_range"]),
        min_df=int(vec_cfg["min_df"]),
        max_features=int(vec_cfg["max_features"]),
        sublinear_tf=bool(vec_cfg.get("sublinear_tf", True)),
        dtype=np.float32,
    )


def fit_tfidf_logreg(
    X_train: Any,
    y_train: Sequence[int],
    *,
    c_val: float,
    class_weight: Optional[str],
    seed: int,
    max_iter: int,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Fit Logistic Regression on sparse TF-IDF features with diagnostics."""
    clf = LogisticRegression(
        C=float(c_val),
        class_weight=class_weight,
        max_iter=int(max_iter),
        random_state=int(seed),
    )
    diag = fit_with_diagnostics(
        clf,
        X_train,
        np.asarray(y_train, dtype=np.int64),
        max_iter=int(max_iter),
    )
    return clf, diag


def top_weighted_tokens(
    vectorizer: TfidfVectorizer,
    clf: LogisticRegression,
    top_n: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    """Return top positive and negative weighted tokens from a trained linear model."""
    names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[0]
    order_desc = np.argsort(coefs)[::-1]
    order_asc = np.argsort(coefs)
    return {
        "top_positive": [
            {"token": str(names[idx]), "weight": round(float(coefs[idx]), 6)}
            for idx in order_desc[:top_n]
        ],
        "top_negative": [
            {"token": str(names[idx]), "weight": round(float(coefs[idx]), 6)}
            for idx in order_asc[:top_n]
        ],
    }


def tune_track_on_validation(
    track_name: str,
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    val_group_ids: Sequence[str],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Sweep TF-IDF + Logistic Regression grid strictly against PrimeVul validation."""
    with measure_resource_usage(collect_gc=True) as res_tracker:
        seed = int(cfg["seed"])
        max_iter = int(cfg["tfidf_grid"].get("max_iter", 1000))
        n_bootstrap = int(cfg.get("bootstrap_iterations", 500))

        train_codes = [r["function_code"] for r in train_rows]
        train_labels = [int(r["label"]) for r in train_rows]
        val_codes = [r["function_code"] for r in val_rows]
        val_labels = [int(r["label"]) for r in val_rows]

        trials: list[dict[str, Any]] = []
        best_record: Optional[dict[str, Any]] = None
        best_pair: Optional[
            tuple[TfidfVectorizer, LogisticRegression, list[float], dict[str, Any]]
        ] = None

        for vec_cfg in cfg["tfidf_grid"]["vectorizers"]:
            t_vec0 = time.perf_counter()
            vectorizer = make_vectorizer(vec_cfg)
            X_train = vectorizer.fit_transform(train_codes)
            res_tracker.sample()
            X_val = vectorizer.transform(val_codes)
            res_tracker.sample()
            vec_elapsed = time.perf_counter() - t_vec0
            vocab_size = int(len(vectorizer.vocabulary_))

            for clf_cfg in cfg["tfidf_grid"]["classifiers"]:
                t_fit0 = time.perf_counter()
                c_val = float(clf_cfg["C"])
                class_weight = clf_cfg.get("class_weight")
                clf, diag = fit_tfidf_logreg(
                    X_train,
                    train_labels,
                    c_val=c_val,
                    class_weight=class_weight,
                    seed=seed,
                    max_iter=max_iter,
                )
                res_tracker.sample()
                val_scores = [float(p) for p in clf.predict_proba(X_val)[:, 1]]
                val_ap = average_precision(val_labels, val_scores)
                r_fpr1 = recall_at_fpr(val_labels, val_scores, 0.01)
                r_fpr5 = recall_at_fpr(val_labels, val_scores, 0.05)
                clf_elapsed = round(time.perf_counter() - t_fit0, 3)

                trial = {
                    "vectorizer_name": str(vec_cfg["name"]),
                    "ngram_range": [int(x) for x in vec_cfg["ngram_range"]],
                    "min_df": int(vec_cfg["min_df"]),
                    "max_features": int(vec_cfg["max_features"]),
                    "sublinear_tf": bool(vec_cfg.get("sublinear_tf", True)),
                    "vocab_size": vocab_size,
                    "C": c_val,
                    "class_weight": class_weight,
                    "val_average_precision": val_ap,
                    "val_recall_at_fpr_1pct": r_fpr1["recall"],
                    "val_recall_at_fpr_5pct": r_fpr5["recall"],
                    "vectorize_seconds_shared": round(vec_elapsed, 3),
                    "elapsed_seconds": clf_elapsed,
                    "fit_diagnostics": diag,
                }
                trials.append(trial)

                if best_record is None or val_ap > best_record["val_average_precision"]:
                    best_record = trial
                    best_pair = (vectorizer, clf, val_scores, diag)

        assert best_record is not None and best_pair is not None
        best_vec, best_clf, best_val_scores, best_diag = best_pair

        f1_thr = select_f1_optimal_threshold(val_labels, best_val_scores)
        fpr1_thr = recall_at_fpr(val_labels, best_val_scores, 0.01)["threshold"]
        fpr5_thr = recall_at_fpr(val_labels, best_val_scores, 0.05)["threshold"]

        frozen_thresholds = {
            "f1_optimal": f1_thr,
            "fpr_1pct": fpr1_thr,
            "fpr_5pct": fpr5_thr,
        }
        best_metrics = evaluate_scored_with_thresholds_and_ci(
            y_true=val_labels,
            scores=best_val_scores,
            group_ids=val_group_ids,
            frozen_thresholds=frozen_thresholds,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        top_tokens = top_weighted_tokens(best_vec, best_clf, top_n=20)
        res_tracker.sample()

    resources = res_tracker.to_dict()
    return {
        "train_track": track_name,
        "train_rows": len(train_rows),
        "train_positives": sum(train_labels),
        "elapsed_seconds": resources["elapsed_seconds"],
        "resource_usage": resources,
        "selection_criterion": "primevul_validation_average_precision",
        "best_config": best_record,
        "best_fit_diagnostics": best_diag,
        "frozen_thresholds": frozen_thresholds,
        "validation_metrics": best_metrics,
        "top_tokens": top_tokens,
        "all_trials": trials,
    }
