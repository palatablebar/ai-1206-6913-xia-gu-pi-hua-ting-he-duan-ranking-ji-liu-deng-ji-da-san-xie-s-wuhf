"""Unit tests for paddler_ctx_prep module."""

from __future__ import annotations

import math
import unittest

from kayak_river_rank.paddler_ctx_prep import (
    PaddlerContextPrepService,
    parse_rapid_grade,
)


class TestPaddlerCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.service = PaddlerContextPrepService(allow_step_up=0)

    def test_parse_rapid_grade_variants(self) -> None:
        self.assertEqual(parse_rapid_grade("Class III"), ("Class III", 3, ""))
        self.assertEqual(parse_rapid_grade("III+"), ("Class III", 3, "+"))
        self.assertEqual(parse_rapid_grade("class 4-"), ("Class IV", 4, "-"))
        self.assertEqual(parse_rapid_grade("V"), ("Class V", 5, ""))
        self.assertEqual(parse_rapid_grade("2"), ("Class II", 2, ""))
        self.assertEqual(parse_rapid_grade("unknown_grade"), (None, None, ""))

    def test_leading_zero_identifiers_preserved(self) -> None:
        req = self.service.prepare_request(
            {
                "request_id": "00012",
                "paddler_id": "00705",
                "skill_grade": "Class IV",
                "launch_time": "2026-12-06T06:00:00Z",
                "top_k": 5,
            }
        )
        self.assertEqual(req.request_id, "00012")
        self.assertEqual(req.paddler_id, "00705")
        reach = self.service.prepare_reach(
            {"reach_id": "0042", "gauge_id": "0009", "rapid_grade": "Class III"},
            paddler_skill_level=req.skill_level,
        )
        self.assertEqual(reach.reach_id, "0042")
        self.assertEqual(reach.gauge_id, "0009")

    def test_sentinel_values_replaced_with_baselines(self) -> None:
        reach = self.service.prepare_reach(
            {
                "reach_id": "0024",
                "gauge_id": "0102",
                "rapid_grade": "Class III",
                "drop_m_per_km": -999,
                "flow_velocity_mps": "N/A",
                "discharge_cms": "null",
                "optimal_discharge_cms": 60.0,
                "water_temp_c": float("nan"),
                "eddy_density": "-9999",
                "line_clarity_score": 0.8,
                "rescue_access_score": 0.75,
                "travel_lag_minutes": 15,
            },
            paddler_skill_level=4,
        )
        self.assertEqual(reach.sentinel_fallback_count, 5)
        self.assertTrue(math.isfinite(reach.drop_m_per_km))
        self.assertEqual(reach.flow_velocity_mps, 3.2)
        self.assertEqual(reach.discharge_cms, 60.0)
        self.assertEqual(reach.water_temp_c, 12.0)
        self.assertEqual(reach.eddy_density, 3.0)

    def test_invalid_skill_tier_marks_request_invalid(self) -> None:
        req = self.service.prepare_request(
            {
                "request_id": "REQ-BAD",
                "paddler_id": "00991",
                "skill_grade": "expert_unknown",
                "launch_time": "2026-12-06T08:00:00Z",
            }
        )
        self.assertFalse(req.is_valid)
        self.assertEqual(req.rejection_reason, "INVALID_SKILL_GRADE")
        self.assertEqual(req.canonical_skill_grade, "Class II")

    def test_skill_compatibility_filters_higher_grade_reaches(self) -> None:
        batch = self.service.prepare_batch(
            {
                "request_id": "REQ-1",
                "paddler_id": "00123",
                "skill_grade": "Class III",
                "launch_time": "2026-12-06T08:00:00Z",
            },
            [
                {"reach_id": "0011", "rapid_grade": "Class III"},
                {"reach_id": "0042", "rapid_grade": "Class V"},
                {"reach_id": "0037", "rapid_grade": "Class II"},
            ],
        )
        self.assertEqual([c.reach_id for c in batch.compatible_candidates], ["0011", "0037"])
        self.assertEqual(batch.rejected_for_skill, ("0042",))

    def test_top_k_and_numeric_bounds_clamped(self) -> None:
        req = self.service.prepare_request(
            {
                "request_id": "REQ-CLAMP",
                "paddler_id": "001",
                "skill_grade": "Class IV",
                "launch_time": "2026-12-06T08:00:00Z",
                "top_k": 999,
                "preferred_discharge_cms": 1.0,
            }
        )
        self.assertEqual(req.top_k, 25)
        self.assertEqual(req.preferred_discharge_cms, 5.0)


if __name__ == "__main__":
    unittest.main()
