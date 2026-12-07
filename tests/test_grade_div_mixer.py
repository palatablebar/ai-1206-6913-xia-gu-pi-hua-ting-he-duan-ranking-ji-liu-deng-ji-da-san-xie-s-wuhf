"""Unit tests for grade_div_mixer module."""

from __future__ import annotations

import unittest
from decimal import Decimal

from kayak_river_rank.grade_div_mixer import (
    GradeDiversityMixerService,
    RankedGradeCandidate,
    allocate_grade_quotas_decimal,
)


class TestGradeDivMixer(unittest.TestCase):
    def test_decimal_largest_remainder_strict_conservation(self) -> None:
        weights = {
            "Class II": "0.20",
            "Class III": "0.35",
            "Class IV": "0.30",
            "Class V": "0.15",
        }
        supply = {"Class II": 5, "Class III": 5, "Class IV": 5, "Class V": 5}
        plan = allocate_grade_quotas_decimal(total_slots=7, grade_weights=weights, supply_by_grade=supply)
        self.assertTrue(plan.conserved)
        self.assertEqual(sum(plan.quotas.values()), 7)
        self.assertEqual(plan.total_allocated, 7)

    def test_quota_redistribution_when_one_grade_hits_supply_cap(self) -> None:
        weights = {"Class II": "0.10", "Class III": "0.60", "Class IV": "0.30"}
        supply = {"Class II": 4, "Class III": 1, "Class IV": 5}
        plan = allocate_grade_quotas_decimal(total_slots=6, grade_weights=weights, supply_by_grade=supply)
        self.assertTrue(plan.conserved)
        self.assertEqual(plan.quotas["Class III"], 1)
        self.assertEqual(sum(plan.quotas.values()), 6)
        for grade, q in plan.quotas.items():
            self.assertLessEqual(q, supply[grade])

    def test_sliding_window_prevents_consecutive_same_grade_streaks(self) -> None:
        candidates = [
            RankedGradeCandidate("0011", "R1", "Class III", 3, 99.0),
            RankedGradeCandidate("0012", "R2", "Class III", 3, 98.0),
            RankedGradeCandidate("0013", "R3", "Class III", 3, 97.0),
            RankedGradeCandidate("0021", "R4", "Class IV", 4, 92.0),
            RankedGradeCandidate("0022", "R5", "Class IV", 4, 91.0),
            RankedGradeCandidate("0031", "R6", "Class II", 2, 85.0),
        ]
        mixer = GradeDiversityMixerService(window_size=3, max_consecutive_same_grade=1, max_per_window=2)
        res = mixer.mix(
            candidates,
            top_k=5,
            grade_weights={"Class II": "0.20", "Class III": "0.40", "Class IV": "0.40"},
        )
        self.assertEqual(len(res.selected), 5)
        self.assertEqual(res.max_consecutive_streak, 1)
        grades = [item.canonical_grade for item in res.selected]
        for idx in range(1, len(grades)):
            self.assertNotEqual(grades[idx], grades[idx - 1])

    def test_zero_supply_or_zero_top_k_returns_empty_conserved(self) -> None:
        plan = allocate_grade_quotas_decimal(
            total_slots=0,
            grade_weights={"Class III": "1.0"},
            supply_by_grade={"Class III": 3},
        )
        self.assertEqual(plan.total_allocated, 0)
        self.assertTrue(plan.conserved)

        mixer = GradeDiversityMixerService()
        res = mixer.mix([], top_k=5, grade_weights={"Class III": "1.0"})
        self.assertEqual(len(res.selected), 0)
        self.assertEqual(res.max_consecutive_streak, 0)

    def test_exact_decimal_tie_breaking_is_deterministic(self) -> None:
        weights = {"Class II": Decimal("0.25"), "Class III": Decimal("0.25"), "Class IV": Decimal("0.25"), "Class V": Decimal("0.25")}
        supply = {"Class II": 2, "Class III": 2, "Class IV": 2, "Class V": 2}
        plan_a = allocate_grade_quotas_decimal(5, weights, supply)
        plan_b = allocate_grade_quotas_decimal(5, weights, supply)
        self.assertEqual(plan_a.quotas, plan_b.quotas)
        self.assertEqual(sum(plan_a.quotas.values()), 5)

    def test_min_floors_respected_within_supply_limit(self) -> None:
        weights = {"Class II": "0.10", "Class III": "0.80", "Class IV": "0.10"}
        supply = {"Class II": 2, "Class III": 4, "Class IV": 2}
        plan = allocate_grade_quotas_decimal(
            total_slots=5,
            grade_weights=weights,
            supply_by_grade=supply,
            min_floors={"Class II": 1, "Class IV": 1},
        )
        self.assertGreaterEqual(plan.quotas["Class II"], 1)
        self.assertGreaterEqual(plan.quotas["Class IV"], 1)
        self.assertEqual(sum(plan.quotas.values()), 5)


if __name__ == "__main__":
    unittest.main()
