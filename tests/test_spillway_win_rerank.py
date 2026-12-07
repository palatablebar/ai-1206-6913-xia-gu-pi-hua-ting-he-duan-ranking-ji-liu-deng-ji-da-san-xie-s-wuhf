"""Unit tests for spillway_win_rerank module."""

from __future__ import annotations

import unittest

from kayak_river_rank.spillway_win_rerank import (
    SpillwayWindowRerankService,
    half_open_contains,
    half_open_overlaps,
    parse_utc_timestamp,
)


class TestSpillwayWinRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SpillwayWindowRerankService()
        self.policy = {
            "max_gauge_age_hours": 18.0,
            "gauge_half_life_hours": 6.0,
            "spillway_safety_buffer_minutes": 15,
        }

    def test_half_open_utc_boundary_and_timezone_normalization(self) -> None:
        reach = {
            "reach_id": "0011",
            "river_name": "Nujiang",
            "canonical_grade": "Class III",
            "grade_level": 3,
            "gauge_observed_at": "2026-12-06T09:30:00+08:00",
            "travel_lag_minutes": 0,
            "spillway_windows": [
                {
                    "window_id": "SW-1",
                    "release_start": "2026-12-06T10:00:00+08:00",  # 02:00:00Z
                    "release_end": "2026-12-06T12:00:00+08:00",    # 04:00:00Z
                    "peak_discharge_cms": 280.0,
                }
            ],
        }
        # Exact start boundary 02:00:00Z must be EXCLUDED [start, end)
        at_start = self.service.evaluate_reach(
            reach, 80.0, "2026-12-06T02:00:00Z", self.policy, "h1", 1, apply_travel_lag=False
        )
        self.assertFalse(at_start.allowed)
        self.assertEqual(at_start.exclusion_reason, "SPILLWAY_DANGER_WINDOW")

        # Exact end boundary 04:00:00Z must be ALLOWED [start, end)
        at_end = self.service.evaluate_reach(
            reach, 80.0, "2026-12-06T04:00:00Z", self.policy, "h1", 1, apply_travel_lag=False
        )
        self.assertTrue(at_end.allowed)
        self.assertEqual(at_end.exclusion_reason, "NAVIGABLE_CLEAR")

    def test_adjacent_half_open_intervals_do_not_overlap(self) -> None:
        a0 = parse_utc_timestamp("2026-12-06T02:00:00Z")
        a1 = parse_utc_timestamp("2026-12-06T04:00:00Z")
        b0 = parse_utc_timestamp("2026-12-06T04:00:00Z")
        b1 = parse_utc_timestamp("2026-12-06T06:00:00Z")
        self.assertFalse(half_open_overlaps(a0, a1, b0, b1))
        self.assertTrue(half_open_contains(a0, a1, a0))
        self.assertFalse(half_open_contains(a0, a1, a1))

    def test_flood_wave_travel_lag_and_buffer_shift_danger_window(self) -> None:
        reach = {
            "reach_id": "0042",
            "river_name": "Yalong",
            "canonical_grade": "Class V",
            "grade_level": 5,
            "gauge_observed_at": "2026-12-06T05:00:00Z",
            "travel_lag_minutes": 30,
            "spillway_windows": [
                {
                    "window_id": "SW-42",
                    "release_start": "2026-12-06T04:00:00Z",
                    "release_end": "2026-12-06T05:00:00Z",
                }
            ],
        }
        # Effective window: [04:30Z, 05:45Z) with 30m lag + 15m safety buffer
        blocked = self.service.evaluate_reach(
            reach, 90.0, "2026-12-06T05:30:00Z", self.policy, "h1", 1, apply_travel_lag=True
        )
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.conflicting_window_ids, ("SW-42",))

        cleared = self.service.evaluate_reach(
            reach, 90.0, "2026-12-06T05:45:00Z", self.policy, "h1", 1, apply_travel_lag=True
        )
        self.assertTrue(cleared.allowed)

    def test_gauge_staleness_rejection_and_freshness_decay_ordering(self) -> None:
        fresh_reach = {
            "reach_id": "0055",
            "canonical_grade": "Class III",
            "grade_level": 3,
            "gauge_observed_at": "2026-12-06T05:30:00Z",
            "spillway_windows": [],
        }
        older_reach = {
            "reach_id": "0079",
            "canonical_grade": "Class III",
            "grade_level": 3,
            "gauge_observed_at": "2026-12-05T18:00:00Z",
            "spillway_windows": [],
        }
        stale_reach = {
            "reach_id": "0099",
            "canonical_grade": "Class III",
            "grade_level": 3,
            "gauge_observed_at": "2026-12-04T00:00:00Z",
            "spillway_windows": [],
        }
        outcome = self.service.rerank_candidates(
            [(older_reach, 80.0), (fresh_reach, 80.0), (stale_reach, 95.0)],
            launch_time="2026-12-06T06:00:00Z",
            policy_payload=self.policy,
            policy_hash="h1",
            cache_epoch=1,
        )
        self.assertEqual([d.reach_id for d in outcome.navigable_decisions], ["0055", "0079"])
        self.assertEqual(outcome.excluded_ids, ("0099",))

    def test_trip_duration_interval_overlap_detects_mid_trip_release(self) -> None:
        reach = {
            "reach_id": "0024",
            "canonical_grade": "Class IV",
            "grade_level": 4,
            "gauge_observed_at": "2026-12-06T05:00:00Z",
            "travel_lag_minutes": 0,
            "spillway_windows": [
                {
                    "window_id": "SW-MID",
                    "release_start": "2026-12-06T07:00:00Z",
                    "release_end": "2026-12-06T08:00:00Z",
                }
            ],
        }
        # Launch at 06:00Z for a 90m trip [06:00Z, 07:30Z) overlaps [07:00Z, 08:15Z)
        decision = self.service.evaluate_reach(
            reach, 85.0, "2026-12-06T06:00:00Z", self.policy, "h1", 1, trip_duration_minutes=90
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.exclusion_reason, "SPILLWAY_DANGER_WINDOW")

    def test_cache_invalidation_clears_rerank_entries(self) -> None:
        reach = {
            "reach_id": "0037",
            "canonical_grade": "Class II",
            "grade_level": 2,
            "gauge_observed_at": "2026-12-06T05:30:00Z",
            "spillway_windows": [],
        }
        d1 = self.service.evaluate_reach(reach, 70.0, "2026-12-06T06:00:00Z", self.policy, "h1", 1)
        d2 = self.service.evaluate_reach(reach, 70.0, "2026-12-06T06:00:00Z", self.policy, "h1", 1)
        self.assertFalse(d1.cache_hit)
        self.assertTrue(d2.cache_hit)
        cleared = self.service.invalidate_policy_cache("h2", 2)
        self.assertEqual(cleared, 1)
        self.assertEqual(self.service.cache_state().entry_count, 0)


if __name__ == "__main__":
    unittest.main()
