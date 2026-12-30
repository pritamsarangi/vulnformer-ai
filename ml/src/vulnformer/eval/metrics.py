"""Evaluation metrics for vulnerability detection and ranked function triage.

Ranking tie-handling rule (``TIE_HANDLING_RULE = "fractional_random_expectation"``):
When multiple items share the exact same score and a tied block straddles a cutoff
``K`` (``rem`` remaining slots out of ``m`` tied items containing ``p`` positives),
each tied item is equally likely under uniform random tie-breaking, contributing exact
expected true positives ``p * (rem / m)``. This is deterministic (zero RNG variance)
and equals the expectation over all tie permutations.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Iterable, Optional, Sequence

from sklearn.metrics import average_precision_score

TIE_HANDLING_RULE = "fractional_random_expectation"


def _validate_binary_scores(
    y_true: Sequence[int],
    y_score: Sequence[float],
) -> tuple[list[int], list[float]]:
    if len(y_true) != len(y_score):
        raise ValueError(
            f"y_true ({len(y_true)}) and y_score ({len(y_score)}) must have equal length."
        )
    if len(y_true) == 0:
        raise ValueError("y_true and y_score must not be empty.")

    labels: list[int] = []
    scores: list[float] = []
    for idx, (lbl_raw, sc_raw) in enumerate(zip(y_true, y_score)):
        if isinstance(lbl_raw, bool):
            lbl = int(lbl_raw)
        elif isinstance(lbl_raw, (int,)) or hasattr(lbl_raw, "__index__"):
            lbl = int(lbl_raw)
        else:
            raise ValueError(f"Expected binary integer label at index {idx}, got {lbl_raw!r}")
        if lbl not in (0, 1):
            raise ValueError(f"Labels must be binary 0 or 1; got {lbl_raw!r} at index {idx}")

        score = float(sc_raw)
        if not math.isfinite(score):
            raise ValueError(f"Scores must be finite floats; got {sc_raw!r} at index {idx}")
        labels.append(lbl)
        scores.append(score)

    return labels, scores


def _score_blocks_descending(
    labels: Sequence[int],
    scores: Sequence[float],
) -> list[tuple[float, int, int]]:
    """Aggregate items into distinct score blocks sorted descending: (score, count, positives)."""
    blocks: dict[float, list[int]] = defaultdict(list)
    for lbl, score in zip(labels, scores):
        blocks[score].append(lbl)

    return [
        (score, len(lbls), sum(lbls))
        for score, lbls in sorted(blocks.items(), key=lambda kv: kv[0], reverse=True)
    ]


def _expected_tp_at_k(
    labels: Sequence[int],
    scores: Sequence[float],
    budget_k: int,
) -> float:
    """Compute exact expected TP in top budget_k under uniform random tie-breaking."""
    if budget_k <= 0:
        return 0.0
    remaining = min(budget_k, len(labels))
    expected_tp = 0.0
    for _, block_size, block_pos in _score_blocks_descending(labels, scores):
        if remaining <= 0:
            break
        if block_size <= remaining:
            expected_tp += float(block_pos)
            remaining -= block_size
        else:
            expected_tp += float(block_pos) * (remaining / block_size)
            remaining = 0
    return expected_tp


def _top_fraction_budget(total_items: int, fraction: float) -> int:
    if not math.isfinite(fraction) or fraction <= 0.0 or fraction > 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")
    return max(1, min(total_items, int(round(total_items * fraction))))


def average_precision(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute average precision (AP / area under precision-recall step curve)."""
    labels, scores = _validate_binary_scores(y_true, y_score)
    if sum(labels) == 0:
        raise ValueError("average_precision requires at least one positive label.")
    return float(average_precision_score(labels, scores))


def binary_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, Any]:
    """Compute confusion matrix and single-operating-point metrics (for rule baselines or thresholded scores)."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true ({len(y_true)}) and y_pred ({len(y_pred)}) must have equal length."
        )
    if len(y_true) == 0:
        raise ValueError("y_true and y_pred must not be empty.")

    tp = fp = tn = fn = 0
    for idx, (lbl_raw, pred_raw) in enumerate(zip(y_true, y_pred)):
        lbl = int(lbl_raw)
        pred = int(pred_raw)
        if lbl not in (0, 1) or pred not in (0, 1):
            raise ValueError(f"Binary 0/1 values required at index {idx}: label={lbl_raw!r}, pred={pred_raw!r}")
        if lbl == 1 and pred == 1:
            tp += 1
        elif lbl == 0 and pred == 1:
            fp += 1
        elif lbl == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    total = len(y_true)
    pos = tp + fn
    neg = tn + fp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / pos if pos > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / neg if neg > 0 else 0.0

    return {
        "total": total,
        "support_positive": pos,
        "support_negative": neg,
        "predicted_positive": tp + fp,
        "positive_rate": pos / total,
        "predicted_positive_rate": (tp + fp) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def metrics_at_threshold(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    """Threshold scores with ``score >= threshold`` and compute operating-point metrics."""
    labels, scores = _validate_binary_scores(y_true, y_score)
    if math.isnan(threshold):
        raise ValueError("threshold must not be NaN.")
    preds = [1 if sc >= threshold else 0 for sc in scores]
    out = binary_classification_metrics(labels, preds)
    out["threshold"] = float(threshold)
    return out


def top_fraction_summary(
    y_true: Sequence[int],
    y_score: Sequence[float],
    fraction: float,
) -> dict[str, Any]:
    """Compute precision and recall when inspecting the top ``fraction`` of ranked items."""
    labels, scores = _validate_binary_scores(y_true, y_score)
    total_pos = sum(labels)
    if total_pos == 0:
        raise ValueError("top_fraction metrics require at least one positive label.")

    budget_k = _top_fraction_budget(len(labels), fraction)
    expected_tp = _expected_tp_at_k(labels, scores, budget_k)
    return {
        "fraction": float(fraction),
        "budget_k": budget_k,
        "total_items": len(labels),
        "total_positives": total_pos,
        "expected_tp": expected_tp,
        "precision": expected_tp / budget_k,
        "recall": expected_tp / total_pos,
        "tie_rule": TIE_HANDLING_RULE,
    }


def precision_at_top_fraction(
    y_true: Sequence[int],
    y_score: Sequence[float],
    fraction: float,
) -> float:
    """Return expected precision within the top ``fraction`` of ranked items."""
    return float(top_fraction_summary(y_true, y_score, fraction)["precision"])


def recall_at_top_fraction(
    y_true: Sequence[int],
    y_score: Sequence[float],
    fraction: float,
) -> float:
    """Return expected recall within the top ``fraction`` of ranked items."""
    return float(top_fraction_summary(y_true, y_score, fraction)["recall"])


def recall_at_k_per_group(
    y_true: Sequence[int],
    y_score: Sequence[float],
    group_ids: Sequence[str],
    k: int,
    group_unit: str = "(project, commit) proxy",
) -> dict[str, Any]:
    """Compute macro Recall@k over groups with size > k and >= 1 positive.

    Intended as a ``(project, commit)`` proxy when true source file paths are unavailable
    in the common dataset schema.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    labels, scores = _validate_binary_scores(y_true, y_score)
    if len(group_ids) != len(labels):
        raise ValueError(
            f"group_ids ({len(group_ids)}) must match y_true ({len(labels)}) in length."
        )

    grouped_labels: dict[str, list[int]] = defaultdict(list)
    grouped_scores: dict[str, list[float]] = defaultdict(list)
    for idx, (gid_raw, lbl, sc) in enumerate(zip(group_ids, labels, scores)):
        gid = str(gid_raw).strip()
        if not gid:
            raise ValueError(f"Empty group_id at index {idx}.")
        grouped_labels[gid].append(lbl)
        grouped_scores[gid].append(sc)

    total_groups = len(grouped_labels)
    excluded_size_le_k = 0
    excluded_zero_positive_only = 0
    evaluated_sizes: list[int] = []
    all_sizes: list[int] = []
    per_group_recalls: list[float] = []
    sum_expected_tp = 0.0
    sum_eval_pos = 0

    for gid, grp_lbls in grouped_labels.items():
        grp_size = len(grp_lbls)
        grp_pos = sum(grp_lbls)
        all_sizes.append(grp_size)

        if grp_size <= k:
            excluded_size_le_k += 1
            continue
        if grp_pos == 0:
            excluded_zero_positive_only += 1
            continue

        expected_tp = _expected_tp_at_k(grp_lbls, grouped_scores[gid], k)
        per_group_recalls.append(expected_tp / grp_pos)
        evaluated_sizes.append(grp_size)
        sum_expected_tp += expected_tp
        sum_eval_pos += grp_pos

    evaluated_count = len(per_group_recalls)
    excluded_count = total_groups - evaluated_count
    mean_eval_size = (
        sum(evaluated_sizes) / evaluated_count if evaluated_count > 0 else 0.0
    )
    mean_all_size = sum(all_sizes) / total_groups if total_groups > 0 else 0.0

    return {
        "group_unit": group_unit,
        "eligibility_rule": f"group_size > {k} and group_positives >= 1",
        "k": int(k),
        "tie_rule": TIE_HANDLING_RULE,
        "total_group_count": total_groups,
        "evaluated_group_count": evaluated_count,
        "excluded_group_count": excluded_count,
        "excluded_size_le_k_count": excluded_size_le_k,
        "excluded_zero_positive_only_count": excluded_zero_positive_only,
        "mean_group_size": mean_eval_size,
        "mean_all_group_size": mean_all_size,
        "recall_at_k": (sum(per_group_recalls) / evaluated_count) if evaluated_count > 0 else None,
        "micro_recall_at_k": (sum_expected_tp / sum_eval_pos) if sum_eval_pos > 0 else None,
    }


def _operating_points(
    labels: Sequence[int],
    scores: Sequence[float],
) -> list[dict[str, float]]:
    """Build all achievable ``score >= threshold`` operating points in descending threshold order."""
    total_pos = sum(labels)
    total_neg = len(labels) - total_pos
    if total_pos == 0 or total_neg == 0:
        raise ValueError(
            "Threshold curve metrics require both positive and negative labels "
            f"(got positives={total_pos}, negatives={total_neg})."
        )

    points: list[dict[str, float]] = [
        {
            "threshold": float("inf"),
            "tp": 0.0,
            "fp": 0.0,
            "tpr": 0.0,
            "fpr": 0.0,
            "precision": 0.0,
        }
    ]
    tp = 0
    fp = 0
    for score, block_size, block_pos in _score_blocks_descending(labels, scores):
        tp += block_pos
        fp += block_size - block_pos
        predicted = tp + fp
        points.append(
            {
                "threshold": float(score),
                "tp": float(tp),
                "fp": float(fp),
                "tpr": tp / total_pos,
                "fpr": fp / total_neg,
                "precision": tp / predicted if predicted > 0 else 0.0,
            }
        )
    return points


def recall_at_fpr(
    y_true: Sequence[int],
    y_score: Sequence[float],
    max_fpr: float,
) -> dict[str, Any]:
    """Return maximum achievable recall with ``FPR <= max_fpr`` and its cutoff threshold."""
    if not math.isfinite(max_fpr) or max_fpr < 0.0 or max_fpr > 1.0:
        raise ValueError(f"max_fpr must be in [0, 1], got {max_fpr!r}")
    labels, scores = _validate_binary_scores(y_true, y_score)
    points = _operating_points(labels, scores)

    feasible = [pt for pt in points if pt["fpr"] <= max_fpr]
    best = max(feasible, key=lambda pt: (pt["tpr"], -pt["fpr"], pt["threshold"]))
    return {
        "target_max_fpr": float(max_fpr),
        "recall": float(best["tpr"]),
        "achieved_fpr": float(best["fpr"]),
        "precision": float(best["precision"]),
        "threshold": float(best["threshold"]),
        "tp": int(best["tp"]),
        "fp": int(best["fp"]),
    }


def fpr_at_recall(
    y_true: Sequence[int],
    y_score: Sequence[float],
    min_recall: float = 0.90,
) -> dict[str, Any]:
    """Return minimum achievable FPR with ``recall >= min_recall`` and its cutoff threshold."""
    if not math.isfinite(min_recall) or min_recall < 0.0 or min_recall > 1.0:
        raise ValueError(f"min_recall must be in [0, 1], got {min_recall!r}")
    labels, scores = _validate_binary_scores(y_true, y_score)
    points = _operating_points(labels, scores)

    feasible = [pt for pt in points if pt["tpr"] >= min_recall]
    best = min(feasible, key=lambda pt: (pt["fpr"], -pt["tpr"], -pt["threshold"]))
    return {
        "target_min_recall": float(min_recall),
        "fpr": float(best["fpr"]),
        "achieved_recall": float(best["tpr"]),
        "precision": float(best["precision"]),
        "threshold": float(best["threshold"]),
        "tp": int(best["tp"]),
        "fp": int(best["fp"]),
    }


def evaluate_score_predictions(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    group_ids: Optional[Sequence[str]] = None,
    group_ks: Iterable[int] = (1, 3),
    top_fractions: Iterable[float] = (0.01, 0.02, 0.05, 0.10),
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Compute the full standard metric suite for scored vulnerability predictions."""
    labels, scores = _validate_binary_scores(y_true, y_score)
    total = len(labels)
    pos = sum(labels)
    summary: dict[str, Any] = {
        "total": total,
        "support_positive": pos,
        "support_negative": total - pos,
        "positive_rate": pos / total,
        "average_precision": average_precision(labels, scores),
        "recall_at_fpr_1pct": recall_at_fpr(labels, scores, max_fpr=0.01),
        "recall_at_fpr_5pct": recall_at_fpr(labels, scores, max_fpr=0.05),
        "fpr_at_recall_90pct": fpr_at_recall(labels, scores, min_recall=0.90),
        "top_fractions": [
            top_fraction_summary(labels, scores, frac) for frac in top_fractions
        ],
        "tie_rule": TIE_HANDLING_RULE,
    }
    if group_ids is not None:
        summary["recall_at_k_per_group"] = {
            f"k_{int(k)}": recall_at_k_per_group(labels, scores, group_ids, k=int(k))
            for k in group_ks
        }
    if threshold is not None:
        summary["operating_point"] = metrics_at_threshold(labels, scores, threshold=threshold)
    return summary
