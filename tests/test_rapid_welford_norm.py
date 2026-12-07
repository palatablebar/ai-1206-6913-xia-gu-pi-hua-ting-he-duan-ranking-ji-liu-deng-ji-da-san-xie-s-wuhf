"""Unit tests for rapid_welford_norm module."""

from __future__ import annotations

import math
import statistics
import unittest

from kayak_river_rank.rapid_welford_norm import (
    RapidWelfordNormService,
    WelfordAccumulator,
)


class TestRapidWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.service = RapidWelfordNormService(eps=1e-6, ddof=0)

    def test_single_pass_matches_exact_population_stats(self) -> None:
        samples = [12.4, 18.2, 24.6, 15.8, 30.1, 21.3]
        acc = WelfordAccumulator("drop_m_per_km", eps=1e-9)
        accepted = acc.update_many(samples)
        self.assertEqual(accepted, len(samples))
        stats = acc.freeze(ddof=0)
        self.assertAlmostEqual(stats.mean, statistics.mean(samples), places=10)
        self.assertAlmostEqual(stats.variance, statistics.pvariance(samples), places=10)
        self.assertEqual(stats.status_code, "OK")

    def test_zero_variance_constant_series_avoids_division_by_zero(self) -> None:
        reaches = [
            {
                "reach_id": f"00{i}",
                "drop_m_per_km": 16.0,
                "flow_velocity_mps": 3.0,
                "discharge_cms": 55.0,
                "water_temp_c": 12.0,
                "eddy_density": 3.0,
            }
            for i in range(1, 5)
        ]
        snapshot = self.service.fit_snapshot(reaches)
        norm = self.service.normalize_reach(reaches[0], snapshot)
        for key, val in norm.z_scores.items():
            self.assertTrue(math.isfinite(val))
            self.assertEqual(val, 0.0, msg=f"expected 0.0 for constant feature {key}")
        self.assertEqual(len(norm.clamped_features), 5)
        self.assertTrue(all("ZERO_VARIANCE_CLAMPED" in flag for flag in norm.status_flags))

    def test_single_sample_ddof1_insufficient_samples_safe(self) -> None:
        acc = WelfordAccumulator("discharge_cms", eps=1e-6)
        acc.update(72.5)
        z, status = acc.standardize(80.0, ddof=1)
        self.assertEqual(status, "INSUFFICIENT_SAMPLES")
        self.assertTrue(math.isfinite(z))

    def test_nonfinite_inputs_rejected_without_corrupting_state(self) -> None:
        acc = WelfordAccumulator("flow_velocity_mps")
        self.assertTrue(acc.update(3.0))
        self.assertFalse(acc.update(float("nan")))
        self.assertFalse(acc.update(float("inf")))
        self.assertTrue(acc.update(5.0))
        self.assertEqual(acc.count, 2)
        self.assertEqual(acc.skipped_nonfinite, 2)
        self.assertAlmostEqual(acc.mean, 4.0, places=12)

    def test_chan_parallel_merge_matches_combined_pass(self) -> None:
        left_vals = [10.0, 14.0, 18.0, 22.0]
        right_vals = [25.0, 29.0, 31.0]
        a = WelfordAccumulator("drop_m_per_km")
        b = WelfordAccumulator("drop_m_per_km")
        c = WelfordAccumulator("drop_m_per_km")
        a.update_many(left_vals)
        b.update_many(right_vals)
        c.update_many(left_vals + right_vals)
        merged = a.merge(b)
        self.assertEqual(merged.count, c.count)
        self.assertAlmostEqual(merged.mean, c.mean, places=10)
        self.assertAlmostEqual(merged.m2, c.m2, places=10)

    def test_batch_normalization_against_frozen_snapshot_is_invariant(self) -> None:
        base_reaches = [
            {
                "reach_id": "0011",
                "drop_m_per_km": 14.0,
                "flow_velocity_mps": 2.8,
                "discharge_cms": 58.0,
                "water_temp_c": 13.0,
                "eddy_density": 3.2,
            },
            {
                "reach_id": "0024",
                "drop_m_per_km": 23.0,
                "flow_velocity_mps": 4.2,
                "discharge_cms": 84.0,
                "water_temp_c": 11.0,
                "eddy_density": 2.4,
            },
        ]
        snap = self.service.fit_snapshot(base_reaches)
        single = self.service.normalize_reach(base_reaches[0], snap)
        outlier = {
            "reach_id": "0088",
            "drop_m_per_km": 180.0,
            "flow_velocity_mps": 22.0,
            "discharge_cms": 2200.0,
            "water_temp_c": 1.0,
            "eddy_density": 0.1,
        }
        batched = self.service.normalize_batch([base_reaches[0], outlier], snap)
        self.assertEqual(single.z_scores, batched[0].z_scores)
        self.assertAlmostEqual(single.l2_z_norm, batched[0].l2_z_norm, places=12)


if __name__ == "__main__":
    unittest.main()
