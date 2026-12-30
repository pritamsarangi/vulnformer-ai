from __future__ import annotations

import unittest

from sklearn.metrics import average_precision_score

from vulnformer.eval import metrics


class MetricsTests(unittest.TestCase):
    def test_average_precision_matches_sklearn_and_hand_worked_examples(self) -> None:
        # Hand-worked distinct scores: sorted desc -> [0.9(1), 0.8(0), 0.7(1), 0.4(0), 0.2(1)]
        # R steps at pos ranks: (1/3 - 0)*(1/1) + (2/3 - 1/3)*(2/3) + (3/3 - 2/3)*(3/5)
        y_true = [0, 1, 1, 0, 1]
        y_score = [0.4, 0.9, 0.2, 0.8, 0.7]
        expected_hand = (1.0 / 3.0) * 1.0 + (1.0 / 3.0) * (2.0 / 3.0) + (1.0 / 3.0) * (3.0 / 5.0)
        got = metrics.average_precision(y_true, y_score)
        self.assertAlmostEqual(got, expected_hand, places=12)
        self.assertAlmostEqual(got, float(average_precision_score(y_true, y_score)), places=12)

        # Tied scores: [0.9(1), 0.5(1), 0.5(0), 0.1(0)] -> distinct thresholds 0.9 and 0.5
        # At 0.9: tp=1, pred=1 -> R=0.5, P=1.0; at 0.5: tp=2, fp=1, pred=3 -> R=1.0, P=2/3
        tied_true = [0, 1, 0, 1]
        tied_score = [0.5, 0.9, 0.1, 0.5]
        expected_tied = 0.5 * 1.0 + 0.5 * (2.0 / 3.0)
        got_tied = metrics.average_precision(tied_true, tied_score)
        self.assertAlmostEqual(got_tied, expected_tied, places=12)
        self.assertAlmostEqual(
            got_tied, float(average_precision_score(tied_true, tied_score)), places=12
        )

    def test_top_fraction_fractional_tie_handling_hand_worked(self) -> None:
        # Scores [0.9, 0.5, 0.5, 0.5, 0.1], labels [1, 1, 0, 0, 0]
        # Top 40% of 5 = budget_k 2 -> slot 1 gets 0.9(tp=1), slot 2 gets 1 of 3 tied 0.5s (1/3 tp)
        # Expected TP = 4/3 -> precision = (4/3)/2 = 2/3, recall = (4/3)/2 = 2/3
        y_true = [0, 1, 0, 1, 0]
        y_score = [0.5, 0.9, 0.1, 0.5, 0.5]

        summary = metrics.top_fraction_summary(y_true, y_score, 0.4)
        self.assertEqual(summary["budget_k"], 2)
        self.assertEqual(summary["tie_rule"], metrics.TIE_HANDLING_RULE)
        self.assertAlmostEqual(summary["expected_tp"], 4.0 / 3.0, places=12)
        self.assertAlmostEqual(metrics.precision_at_top_fraction(y_true, y_score, 0.4), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(metrics.recall_at_top_fraction(y_true, y_score, 0.4), 2.0 / 3.0, places=12)

        # Verify float rounding avoids 100 * 0.14 -> 15 IEEE ceil trap
        y100 = [1] * 20 + [0] * 80
        s100 = list(reversed(range(100)))
        self.assertEqual(metrics.top_fraction_summary(y100, s100, 0.14)["budget_k"], 14)

    def test_recall_at_k_per_group_filters_exclusions_ties_and_reports_sizes(self) -> None:
        # Groups for k = 1:
        # g1 (size=3 > 1, pos=1): scores [0.9, 0.8, 0.1], labels [1, 0, 0] -> top 1 gets 1.0 tp -> recall 1.0
        # g2 (size=4 > 1, pos=2): tied top block size=2 ([0.5, 0.5], labels [1, 0]) -> 0.5 tp -> recall 0.25
        # g_small (size=1 <= 1, pos=1): excluded (size <= k)
        # g_neg (size=3 > 1, pos=0): excluded (zero positives)
        # Macro recall = (1.0 + 0.25) / 2 = 0.625; Micro recall = (1.0 + 0.5) / 3 = 0.5
        # Evaluated group mean size = (3 + 4) / 2 = 3.5; all group mean size = (3 + 4 + 1 + 3) / 4 = 2.75
        y_true = [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0]
        y_score = [0.9, 0.8, 0.1, 0.5, 0.5, 0.2, 0.1, 0.9, 0.7, 0.6, 0.5]
        groups = [
            "g1", "g1", "g1",
            "g2", "g2", "g2", "g2",
            "g_small",
            "g_neg", "g_neg", "g_neg",
        ]
        res = metrics.recall_at_k_per_group(y_true, y_score, groups, k=1)
        self.assertEqual(res["group_unit"], "(project, commit) proxy")
        self.assertEqual(res["total_group_count"], 4)
        self.assertEqual(res["evaluated_group_count"], 2)
        self.assertEqual(res["excluded_group_count"], 2)
        self.assertEqual(res["excluded_size_le_k_count"], 1)
        self.assertEqual(res["excluded_zero_positive_only_count"], 1)
        self.assertAlmostEqual(res["mean_group_size"], 3.5, places=12)
        self.assertAlmostEqual(res["mean_all_group_size"], 2.75, places=12)
        self.assertAlmostEqual(res["recall_at_k"], 0.625, places=12)
        self.assertAlmostEqual(res["micro_recall_at_k"], 0.5, places=12)

        # When no groups qualify (all size <= k), recall_at_k is None
        res_empty = metrics.recall_at_k_per_group([1, 0], [0.9, 0.1], ["a", "b"], k=1)
        self.assertIsNone(res_empty["recall_at_k"])
        self.assertEqual(res_empty["evaluated_group_count"], 0)
        self.assertEqual(res_empty["excluded_group_count"], 2)

    def test_recall_at_fpr_and_fpr_at_recall_with_ties_and_operating_point(self) -> None:
        # 20 negatives, 5 positives
        # Scores: 1 neg at 0.99; 4 pos at 0.90; 1 neg at 0.85; 1 pos + 1 neg tied at 0.70; 17 neg below
        y_true = [0] + [1] * 4 + [0] + [1, 0] + [0] * 17
        y_score = [0.99] + [0.90] * 4 + [0.85] + [0.70, 0.70] + [0.10] * 17

        # At max_fpr = 0.01 (<= 0.2 FP out of 20 -> 0 FP allowed): top neg 0.99 forces 1 FP before any TP -> recall 0.0
        r1 = metrics.recall_at_fpr(y_true, y_score, max_fpr=0.01)
        self.assertAlmostEqual(r1["recall"], 0.0, places=12)
        self.assertAlmostEqual(r1["achieved_fpr"], 0.0, places=12)
        self.assertEqual(r1["threshold"], float("inf"))

        # At max_fpr = 0.05 (<= 1 FP out of 20): threshold 0.90 gets 4/5 pos (0.8) and 1/20 neg (0.05)
        r5 = metrics.recall_at_fpr(y_true, y_score, max_fpr=0.05)
        self.assertAlmostEqual(r5["recall"], 0.8, places=12)
        self.assertAlmostEqual(r5["achieved_fpr"], 0.05, places=12)
        self.assertAlmostEqual(r5["threshold"], 0.90, places=12)

        # At min_recall = 0.90 (needs all 5 positives): threshold 0.70 includes tied neg -> 3/20 neg = 0.15 FPR
        f90 = metrics.fpr_at_recall(y_true, y_score, min_recall=0.90)
        self.assertAlmostEqual(f90["fpr"], 0.15, places=12)
        self.assertAlmostEqual(f90["achieved_recall"], 1.0, places=12)
        self.assertAlmostEqual(f90["threshold"], 0.70, places=12)

        # Discrete single operating point metrics (as used by regex baseline)
        op = metrics.binary_classification_metrics([1, 0, 1, 0, 0], [1, 1, 0, 0, 0])
        self.assertEqual(op["confusion_matrix"], {"tn": 2, "fp": 1, "fn": 1, "tp": 1})
        self.assertAlmostEqual(op["precision"], 0.5, places=12)
        self.assertAlmostEqual(op["recall"], 0.5, places=12)
        self.assertAlmostEqual(op["f1"], 0.5, places=12)
        self.assertAlmostEqual(op["fpr"], 1.0 / 3.0, places=12)

        bundle = metrics.evaluate_score_predictions(
            y_true, y_score, group_ids=["g1"] * len(y_true), group_ks=(1,), threshold=0.90
        )
        self.assertIn("average_precision", bundle)
        self.assertNotIn("pr_auc", bundle)
        self.assertAlmostEqual(bundle["operating_point"]["fpr"], 0.05, places=12)

    def test_validation_guards_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            metrics.average_precision([], [])
        with self.assertRaises(ValueError):
            metrics.average_precision([0, 0], [0.2, 0.8])
        with self.assertRaises(ValueError):
            metrics.recall_at_fpr([1, 1], [0.2, 0.8], 0.05)
        with self.assertRaises(ValueError):
            metrics.recall_at_top_fraction([0, 1], [0.2, 0.8], 0.0)
        with self.assertRaises(ValueError):
            metrics.average_precision([0, 2], [0.2, 0.8])
        with self.assertRaises(ValueError):
            metrics.average_precision([0, 1], [0.2, float("nan")])
