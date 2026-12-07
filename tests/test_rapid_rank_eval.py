"""Unit tests for rapid_rank_eval module."""

from __future__ import annotations

import math
import unittest

from kayak_river_rank.rapid_rank_eval import EvalSliceInput, RapidRankEvalService


class TestRapidRankEval(unittest.TestCase):
    def setUp(self) -> None:
        self.service = RapidRankEvalService()

    def test_ndcg_at_k_equals_one_for_ideal_order(self) -> None:
        sl = EvalSliceInput(
            slice_id="SL-IDEAL",
            ranked_ids=("0055", "0068", "0037"),
            ranked_grades=("Class III", "Class IV", "Class II"),
            relevance_by_id={"0055": 3.0, "0068": 2.0, "0037": 1.0},
            k=3,
        )
        m = self.service.evaluate_slice(sl)
        self.assertEqual(m.status_code, "EVAL_OK")
        self.assertAlmostEqual(m.ndcg_at_k, 1.0, places=12)
        self.assertAlmostEqual(m.mrr_at_k, 1.0, places=12)
        self.assertAlmostEqual(m.normalized_entropy, 1.0, places=12)
        self.assertEqual(m.max_consecutive_streak, 1)

    def test_empty_predictions_and_no_relevant_gt_safe_without_zero_division(self) -> None:
        empty_pred = EvalSliceInput(
            slice_id="SL-EMPTY-PRED",
            ranked_ids=(),
            ranked_grades=(),
            relevance_by_id={"0055": 3.0},
            k=5,
        )
        m1 = self.service.evaluate_slice(empty_pred)
        self.assertEqual(m1.status_code, "EMPTY_PREDICTIONS")
        self.assertEqual(m1.ndcg_at_k, 0.0)
        self.assertEqual(m1.mrr_at_k, 0.0)

        no_rel = EvalSliceInput(
            slice_id="SL-NO-REL",
            ranked_ids=("0055", "0037"),
            ranked_grades=("Class III", "Class II"),
            relevance_by_id={},
            k=5,
        )
        m2 = self.service.evaluate_slice(no_rel)
        self.assertEqual(m2.status_code, "NO_RELEVANT_GT")
        self.assertEqual(m2.ndcg_at_k, 0.0)

        both_empty = EvalSliceInput(
            slice_id="SL-BOTH-EMPTY",
            ranked_ids=(),
            ranked_grades=(),
            relevance_by_id={},
            k=5,
        )
        m3 = self.service.evaluate_slice(both_empty)
        self.assertEqual(m3.status_code, "EMPTY_BOTH")
        self.assertEqual(m3.ndcg_at_k, 0.0)

    def test_hazard_leak_rate_and_ood_precision_recall(self) -> None:
        sl = EvalSliceInput(
            slice_id="SL-LEAK",
            ranked_ids=("0011", "0055", "0068", "0037"),
            ranked_grades=("Class III", "Class III", "Class IV", "Class II"),
            relevance_by_id={"0055": 3.0, "0068": 2.0},
            hazardous_ids=("0011",),
            ood_ids=("0088", "0099"),
            rejected_ood_ids=("0088",),
            k=4,
        )
        m = self.service.evaluate_slice(sl)
        self.assertEqual(m.hazard_leak_count, 1)
        self.assertAlmostEqual(m.hazard_leak_rate, 0.25, places=12)
        self.assertAlmostEqual(m.ood_recall, 0.5, places=12)
        self.assertAlmostEqual(m.ood_precision, 1.0, places=12)
        self.assertEqual(m.max_consecutive_streak, 2)

    def test_single_grade_entropy_is_zero(self) -> None:
        sl = EvalSliceInput(
            slice_id="SL-MONO",
            ranked_ids=("0011", "0055", "0079"),
            ranked_grades=("Class III", "Class III", "Class III"),
            relevance_by_id={"0011": 1.0},
            k=3,
        )
        m = self.service.evaluate_slice(sl)
        self.assertEqual(m.diversity_entropy, 0.0)
        self.assertEqual(m.normalized_entropy, 0.0)
        self.assertEqual(m.max_consecutive_streak, 3)

    def test_batch_report_excludes_empty_slices_from_ndcg_mean(self) -> None:
        report = self.service.evaluate_slices(
            [
                EvalSliceInput(
                    "S1", ("0055", "0068"), ("Class III", "Class IV"), {"0055": 3.0, "0068": 2.0}, k=2
                ),
                EvalSliceInput("S2", (), (), {"0055": 3.0}, k=2),
                EvalSliceInput("S3", ("0055",), ("Class III",), {}, k=2),
            ]
        )
        self.assertEqual(report.total_slices, 3)
        self.assertEqual(report.scorable_ndcg_slices, 1)
        self.assertAlmostEqual(report.mean_ndcg_at_k, 1.0, places=12)
        self.assertEqual(
            report.status_counts,
            {"EVAL_OK": 1, "EMPTY_PREDICTIONS": 1, "NO_RELEVANT_GT": 1},
        )

    def test_raw_slice_dict_parsing_and_mrr_at_rank_2(self) -> None:
        m = self.service.evaluate_raw_slice(
            {
                "slice_id": "RAW-1",
                "ranked_ids": ["0096", "0055", "0037"],
                "ranked_grades": ["Class II", "Class III", "Class II"],
                "relevance_by_id": {"0055": 2.0},
                "k": 3,
            }
        )
        self.assertTrue(math.isfinite(m.ndcg_at_k))
        self.assertAlmostEqual(m.mrr_at_k, 0.5, places=12)


if __name__ == "__main__":
    unittest.main()
