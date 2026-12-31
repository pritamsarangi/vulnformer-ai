"""Clustered commit-group bootstrap confidence intervals for ranking metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from vulnformer.eval.metrics import average_precision, recall_at_fpr


def fast_ap_and_recall_at_fpr(
    labels_arr: np.ndarray,
    scores_arr: np.ndarray,
    *,
    total_pos: int,
    total_neg: int,
) -> tuple[float, float, float]:
    """Vectorized exact average precision and recall@FPR(1%, 5%) matching metrics.py tie rules."""
    order = np.argsort(-scores_arr, kind="mergesort")
    s_sorted = scores_arr[order]
    y_sorted = labels_arr[order]

    # End index of each distinct score block (all tied scores share one step).
    distinct_end = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tps = np.cumsum(y_sorted, dtype=np.int64)[distinct_end]
    fps = (distinct_end + 1) - tps

    recalls = tps / float(total_pos)
    precisions = tps / (tps + fps).astype(np.float64)
    ap = float(np.sum(np.diff(np.r_[0.0, recalls]) * precisions))

    fprs = np.r_[0.0, fps / float(total_neg)]
    tprs = np.r_[0.0, recalls]
    r_fpr1 = float(np.max(tprs[fprs <= 0.01]))
    r_fpr5 = float(np.max(tprs[fprs <= 0.05]))
    return ap, r_fpr1, r_fpr5


def bootstrap_commit_group_cis(
    y_true: Sequence[int],
    y_score: Sequence[float],
    group_ids: Sequence[str],
    *,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute seeded commit-group (cluster) bootstrap 95% CIs for AP and recall@FPR 1%/5%."""
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap!r}")
    if len(y_true) != len(y_score) or len(y_true) != len(group_ids):
        raise ValueError("y_true, y_score, and group_ids must have equal length.")

    grouped_y: dict[str, list[int]] = defaultdict(list)
    grouped_s: dict[str, list[float]] = defaultdict(list)
    for lbl, sc, gid in zip(y_true, y_score, group_ids):
        grouped_y[str(gid)].append(int(lbl))
        grouped_s[str(gid)].append(float(sc))

    sorted_keys = sorted(grouped_y.keys())
    grp_y_arrs = [np.asarray(grouped_y[k], dtype=np.int64) for k in sorted_keys]
    grp_s_arrs = [np.asarray(grouped_s[k], dtype=np.float64) for k in sorted_keys]
    n_groups = len(sorted_keys)

    point_ap = average_precision(y_true, y_score)
    point_r1 = float(recall_at_fpr(y_true, y_score, 0.01)["recall"])
    point_r5 = float(recall_at_fpr(y_true, y_score, 0.05)["recall"])

    rng = np.random.default_rng(int(seed))
    ap_samples: list[float] = []
    r1_samples: list[float] = []
    r5_samples: list[float] = []
    skipped_degenerate = 0

    for _ in range(int(n_bootstrap)):
        sampled_idx = rng.integers(0, n_groups, size=n_groups)
        y_rep = np.concatenate([grp_y_arrs[idx] for idx in sampled_idx])
        s_rep = np.concatenate([grp_s_arrs[idx] for idx in sampled_idx])
        total_pos = int(np.sum(y_rep))
        total_neg = len(y_rep) - total_pos
        if total_pos == 0 or total_neg == 0:
            skipped_degenerate += 1
            continue
        ap_b, r1_b, r5_b = fast_ap_and_recall_at_fpr(
            y_rep, s_rep, total_pos=total_pos, total_neg=total_neg
        )
        ap_samples.append(ap_b)
        r1_samples.append(r1_b)
        r5_samples.append(r5_b)

    def _summarize(point: float, samples: list[float]) -> dict[str, Any]:
        if len(samples) < 2:
            return {
                "point": float(point),
                "ci95_low": None,
                "ci95_high": None,
                "std": None,
                "n_valid": len(samples),
            }
        arr = np.asarray(samples, dtype=np.float64)
        return {
            "point": float(point),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
            "std": float(np.std(arr, ddof=1)),
            "n_valid": len(samples),
        }

    return {
        "method": "commit_group_bootstrap",
        "group_unit": "(project, normalized_commit)",
        "n_groups": n_groups,
        "n_bootstrap": int(n_bootstrap),
        "skipped_degenerate_replicates": skipped_degenerate,
        "seed": int(seed),
        "average_precision": _summarize(point_ap, ap_samples),
        "recall_at_fpr_1pct": _summarize(point_r1, r1_samples),
        "recall_at_fpr_5pct": _summarize(point_r5, r5_samples),
    }
