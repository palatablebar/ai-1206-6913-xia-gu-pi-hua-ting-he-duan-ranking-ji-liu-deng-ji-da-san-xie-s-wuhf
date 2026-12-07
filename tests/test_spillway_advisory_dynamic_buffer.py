"""Unit tests for dynamic spillway buffers, safety margins, advisory versioning and decay order."""

from __future__ import annotations

import unittest

from kayak_river_rank.spillway_win_rerank import (
    SpillwayWindowRerankService,
    StaleSpillwayAdvisoryError,
)


def _reach(**overrides):
    base = {
        "reach_id": "0042",
        "river_name": "Yalong",
        "canonical_grade": "Class V",
        "grade_level": 5,
        "gauge_observed_at": "2026-12-06T05:15:00Z",
        "discharge_cms": 105.0,
        "optimal_discharge_cms": 95.0,
        "spillway_dam_id": "DAM-YL-04",
        "travel_lag_minutes": 10,
        "spillway_windows": [],
    }
    base.update(overrides)
    return base


POLICY = {
    "max_gauge_age_hours": 18.0,
    "gauge_half_life_hours": 6.0,
    "spillway_safety_buffer_minutes": 15,
    "spillway_buffer_min_minutes": 5,
    "spillway_buffer_max_minutes": 90,
    "spillway_strong_peak_cms": 400.0,
    "spillway_peak_buffer_coef": 20.0,
    "spillway_gauge_age_buffer_coef": 0.5,
    "spillway_rising_limb_buffer_coef": 10.0,
}


class TestDynamicSafetyBuffer(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SpillwayWindowRerankService()

    def test_strong_peak_closes_reach_earlier_than_small_release(self) -> None:
        small = self.service._dynamic_buffer_minutes(100.0, 1.0, 50.0, 60.0, POLICY)
        strong = self.service._dynamic_buffer_minutes(480.0, 1.0, 105.0, 95.0, POLICY)
        # Small release never earns a leading (pre-peak) buffer; strong peaks do.
        self.assertEqual(small[0], 0)
        self.assertGreater(strong[0], 0)
        # Strong peak also receives the wider trailing cushion.
        self.assertGreater(strong[1], small[1])

    def test_buffer_widens_monotonically_with_peak_age_and_rising_limb(self) -> None:
        fresh = self.service._dynamic_buffer_minutes(300.0, 0.5, 60.0, 60.0, POLICY)[1]
        older = self.service._dynamic_buffer_minutes(300.0, 12.0, 60.0, 60.0, POLICY)[1]
        rising = self.service._dynamic_buffer_minutes(300.0, 0.5, 90.0, 60.0, POLICY)[1]
        higher_peak = self.service._dynamic_buffer_minutes(500.0, 0.5, 60.0, 60.0, POLICY)[1]
        self.assertGreater(older, fresh)
        self.assertGreater(rising, fresh)
        self.assertGreater(higher_peak, fresh)

    def test_buffer_is_clamped_to_policy_bounds(self) -> None:
        leading, trailing = self.service._dynamic_buffer_minutes(
            999999.0, 168.0, 5000.0, 1.0, POLICY
        )
        self.assertLessEqual(trailing, 90)
        self.assertLessEqual(leading, 90)
        minimal = self.service._dynamic_buffer_minutes(0.0, 0.0, 0.0, 60.0, POLICY)[1]
        self.assertGreaterEqual(minimal, 5)

    def test_apply_travel_lag_false_zeroes_both_buffers_and_lag(self) -> None:
        reach = _reach(
            spillway_windows=[
                {
                    "window_id": "SW-1",
                    "release_start": "2026-12-06T04:00:00Z",
                    "release_end": "2026-12-06T05:00:00Z",
                    "peak_discharge_cms": 480.0,
                }
            ]
        )
        decision = self.service.evaluate_reach(
            reach, 90.0, "2026-12-06T05:30:00Z", POLICY, "h1", 1, apply_travel_lag=False
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.applied_leading_buffer_minutes, 0)
        self.assertEqual(decision.applied_trailing_buffer_minutes, 0)
        self.assertEqual(decision.safety_margin_minutes, 30.0)


class TestSafetyMarginAnnotation(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SpillwayWindowRerankService()
        self.reach = _reach(
            spillway_windows=[
                {
                    "window_id": "SW-42",
                    "release_start": "2026-12-06T04:00:00Z",
                    "release_end": "2026-12-06T05:00:00Z",
                    "peak_discharge_cms": 480.0,
                }
            ]
        )

    def test_excluded_reach_reports_negative_margin_and_buffer_breakdown(self) -> None:
        # Strong peak (480 cms > 400 reference): 4m leading, 40m trailing buffer.
        # Effective window: [04:00 + 10m lag - 4m lead, 05:00 + 10m + 40m trail)
        # = [04:06Z, 05:50Z). Launch 05:30Z -> inside, margin = 05:30 -> 05:50 = -20 min.
        decision = self.service.evaluate_reach(
            self.reach, 90.0, "2026-12-06T05:30:00Z", POLICY, "h1", 1
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.exclusion_reason, "SPILLWAY_DANGER_WINDOW")
        self.assertEqual(decision.tightest_window_id, "SW-42")
        self.assertEqual(decision.safety_margin_minutes, -20.0)
        self.assertEqual(decision.applied_leading_buffer_minutes, 4)
        self.assertGreater(decision.applied_trailing_buffer_minutes, 15)

    def test_cleared_reach_reports_positive_spare_margin(self) -> None:
        # Gauge age 15m keeps the strong-peak trailing buffer at 40m, so the effective
        # window ends at 05:50Z; a 07:00Z launch leaves 70 minutes of spare margin.
        reach = dict(self.reach)
        reach["gauge_observed_at"] = "2026-12-06T06:45:00Z"
        decision = self.service.evaluate_reach(
            reach, 90.0, "2026-12-06T07:00:00Z", POLICY, "h1", 1
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.safety_margin_minutes, 70.0)
        self.assertEqual(decision.tightest_window_id, "SW-42")

    def test_reach_without_windows_has_unbounded_margin(self) -> None:
        decision = self.service.evaluate_reach(
            _reach(), 80.0, "2026-12-06T06:00:00Z", POLICY, "h1", 1
        )
        self.assertTrue(decision.allowed)
        self.assertIsNone(decision.safety_margin_minutes)
        self.assertIsNone(decision.tightest_window_id)

    def test_trip_overlapping_risk_window_is_excluded_with_overlap_margin(self) -> None:
        reach = _reach(
            travel_lag_minutes=0,
            spillway_windows=[
                {
                    "window_id": "SW-MID",
                    "release_start": "2026-12-06T07:00:00Z",
                    "release_end": "2026-12-06T08:00:00Z",
                    "peak_discharge_cms": 200.0,
                }
            ],
        )
        # 90-minute trip [06:00, 07:30) intersects the buffered window starting at 07:00.
        decision = self.service.evaluate_reach(
            reach, 85.0, "2026-12-06T06:00:00Z", POLICY, "h1", 1, trip_duration_minutes=90
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.exclusion_reason, "SPILLWAY_DANGER_WINDOW")
        self.assertLess(decision.safety_margin_minutes, 0.0)
        self.assertEqual(decision.conflicting_window_ids, ("SW-MID",))

    def test_trip_ending_exactly_at_effective_start_is_clear_half_open(self) -> None:
        reach = _reach(
            travel_lag_minutes=0,
            spillway_windows=[
                {
                    "window_id": "SW-EDGE",
                    "release_start": "2026-12-06T07:00:00Z",
                    "release_end": "2026-12-06T08:00:00Z",
                    "peak_discharge_cms": 100.0,
                }
            ],
        )
        # Small peak => no leading buffer; trip [06:40, 07:00) abuts [07:00, ...): no overlap.
        decision = self.service.evaluate_reach(
            reach, 85.0, "2026-12-06T06:40:00Z", POLICY, "h1", 1, trip_duration_minutes=20
        )
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.safety_margin_minutes, 0.0)


class TestAdvisoryVersioning(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SpillwayWindowRerankService()
        self.advisory_v2 = {
            "dam_id": "DAM-YL-04",
            "advisory_sequence": 2,
            "issued_at": "2026-12-06T03:00:00Z",
            "source": "yalong-hydro-bureau",
            "windows": [
                {
                    "window_id": "ADV-2-A",
                    "release_start": "2026-12-06T09:00:00Z",
                    "release_end": "2026-12-06T10:00:00Z",
                    "peak_discharge_cms": 520.0,
                }
            ],
        }

    def test_accepted_advisory_supersedes_embedded_windows_and_bumps_epoch(self) -> None:
        reach = _reach(
            spillway_windows=[
                {
                    "window_id": "OLD-EMBEDDED",
                    "release_start": "2026-12-06T04:00:00Z",
                    "release_end": "2026-12-06T05:00:00Z",
                    "peak_discharge_cms": 200.0,
                }
            ]
        )
        # Prime the cache using the embedded window.
        before = self.service.evaluate_reach(
            reach, 90.0, "2026-12-06T06:00:00Z", POLICY, "h1", 1
        )
        self.assertTrue(before.allowed)
        self.assertEqual(self.service.cache_state().entry_count, 1)

        result = self.service.ingest_advisory(self.advisory_v2)
        self.assertTrue(result.accepted)
        self.assertEqual(result.advisory_epoch, 1)
        self.assertEqual(result.cleared_cache_entries, 1)
        self.assertEqual(self.service.cache_state().entry_count, 0)

        after = self.service.evaluate_reach(
            reach, 90.0, "2026-12-06T06:00:00Z", POLICY, "h1", 1
        )
        self.assertEqual(after.advisory_dam_id, "DAM-YL-04")
        self.assertEqual(after.advisory_sequence, 2)
        self.assertEqual(after.tightest_window_id, "ADV-2-A")

    def test_out_of_order_old_advisory_never_overwrites_new_edition(self) -> None:
        self.service.ingest_advisory(self.advisory_v2)
        stale = {**self.advisory_v2, "advisory_sequence": 1, "windows": []}
        with self.assertRaises(StaleSpillwayAdvisoryError):
            self.service.ingest_advisory(stale)
        active = self.service.get_advisory("DAM-YL-04")
        self.assertIsNotNone(active)
        self.assertEqual(active.advisory_sequence, 2)
        self.assertEqual(len(active.windows), 1)
        self.assertEqual(self.service.cache_state().stale_advisory_rejections, 1)

    def test_duplicate_same_sequence_rejected_unless_explicitly_allowed(self) -> None:
        self.service.ingest_advisory(self.advisory_v2)
        duplicate = {**self.advisory_v2}
        with self.assertRaises(StaleSpillwayAdvisoryError):
            self.service.ingest_advisory(duplicate)
        duplicate["allow_same_sequence"] = True
        result = self.service.ingest_advisory(duplicate)
        self.assertTrue(result.accepted)
        self.assertEqual(result.active_sequence, 2)

    def test_new_advisory_invalidates_previous_rerank_immediately(self) -> None:
        reach = _reach()
        self.service.evaluate_reach(reach, 90.0, "2026-12-06T06:00:00Z", POLICY, "h1", 1)
        self.service.ingest_advisory(self.advisory_v2)
        # Same inputs must be recomputed (cache miss) against the new advisory epoch.
        decision = self.service.evaluate_reach(
            reach, 90.0, "2026-12-06T06:00:00Z", POLICY, "h1", 1
        )
        self.assertFalse(decision.cache_hit)
        self.assertEqual(decision.advisory_sequence, 2)

    def test_invalid_advisory_payload_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.service.ingest_advisory({"dam_id": "DAM-X", "advisory_sequence": 0})
        with self.assertRaises(ValueError):
            self.service.ingest_advisory(
                {
                    "dam_id": "DAM-X",
                    "advisory_sequence": 1,
                    "issued_at": "2026-12-06T00:00:00Z",
                    "windows": [
                        {
                            "window_id": "BAD",
                            "release_start": "2026-12-06T05:00:00Z",
                            "release_end": "2026-12-06T04:00:00Z",
                        }
                    ],
                }
            )

    def test_sequences_are_independent_per_dam(self) -> None:
        self.service.ingest_advisory(self.advisory_v2)
        other = {
            "dam_id": "DAM-NU-01",
            "advisory_sequence": 1,
            "issued_at": "2026-12-06T03:00:00Z",
            "windows": [],
        }
        result = self.service.ingest_advisory(other)
        self.assertTrue(result.accepted)
        self.assertEqual(self.service.cache_state().active_advisory_count, 2)


class TestDecayOrdering(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SpillwayWindowRerankService()

    def test_equal_base_score_older_observation_never_ranks_higher(self) -> None:
        fresh = _reach(
            reach_id="0055",
            gauge_observed_at="2026-12-06T05:30:00Z",
            spillway_dam_id="DAM-A",
        )
        older = _reach(
            reach_id="0079",
            gauge_observed_at="2026-12-05T18:00:00Z",
            spillway_dam_id="DAM-B",
        )
        outcome = self.service.rerank_candidates(
            [(older, 80.0), (fresh, 80.0)],
            launch_time="2026-12-06T06:00:00Z",
            policy_payload=POLICY,
            policy_hash="h1",
            cache_epoch=1,
        )
        self.assertEqual([d.reach_id for d in outcome.navigable_decisions], ["0055", "0079"])
        fresh_dec, older_dec = outcome.navigable_decisions
        self.assertGreater(fresh_dec.decay_factor, older_dec.decay_factor)
        self.assertGreater(fresh_dec.reranked_score, older_dec.reranked_score)

    def test_stale_observation_is_excluded_even_with_high_base_score(self) -> None:
        stale = _reach(reach_id="0099", gauge_observed_at="2026-12-04T00:00:00Z")
        outcome = self.service.rerank_candidates(
            [(stale, 95.0)],
            launch_time="2026-12-06T06:00:00Z",
            policy_payload=POLICY,
            policy_hash="h1",
            cache_epoch=1,
        )
        self.assertEqual(outcome.excluded_ids, ("0099",))
        self.assertEqual(outcome.decisions[0].exclusion_reason, "GAUGE_OBSERVATION_STALE")


if __name__ == "__main__":
    unittest.main()
