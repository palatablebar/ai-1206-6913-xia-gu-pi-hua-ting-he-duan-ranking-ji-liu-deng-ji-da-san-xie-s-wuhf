"""Unit tests for flow_safety_ranker module."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal, getcontext

from kayak_river_rank.flow_safety_ranker import (
    BatchRankRequestItem,
    FlowSafetyRankerService,
    PolicyRankWeights,
    compute_helmholtz_free_energy,
    shifted_logsumexp,
    shifted_softmax,
)


def _decimal_logsumexp_reference(logits: list[float], temperature: float) -> tuple[Decimal, list[Decimal]]:
    ctx = getcontext()
    ctx.prec = 80
    temp = Decimal(str(temperature))
    scaled = [Decimal(str(val)) / temp for val in logits]
    exps = [s.exp() for s in scaled]
    total = sum(exps)
    return total.ln(), [e / total for e in exps]


class TestFlowSafetyRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FlowSafetyRankerService()
        self.weights = PolicyRankWeights(
            config_hash="hash_v1",
            cache_epoch=1,
            temperature=1.25,
            ood_energy_threshold=-1.45,
            max_zscore_norm=6.5,
        )

    def test_shifted_logsumexp_and_softmax_extreme_500_precision(self) -> None:
        for logits in ([500.0, 498.5, 492.0], [-500.0, -502.0, -510.0]):
            lse = shifted_logsumexp(logits, temperature=1.0)
            probs = shifted_softmax(logits, temperature=1.0)
            ref_lse, ref_probs = _decimal_logsumexp_reference(logits, 1.0)
            self.assertTrue(math.isfinite(lse))
            self.assertLess(abs(lse - float(ref_lse)), 1e-9)
            self.assertAlmostEqual(sum(probs), 1.0, places=12)
            for p, rp in zip(probs, ref_probs):
                self.assertLess(abs(p - float(rp)), 1e-9)

    def test_helmholtz_free_energy_rejects_ood_extreme_hydrology(self) -> None:
        normal_reach = {
            "reach_id": "0055",
            "canonical_grade": "Class III",
            "grade_level": 3,
            "discharge_cms": 66.0,
            "optimal_discharge_cms": 65.0,
            "line_clarity_score": 0.85,
            "rescue_access_score": 0.83,
        }
        normal_norm = {"l2_z_norm": 0.45}
        normal_score = self.service.score_single(
            normal_reach, normal_norm, paddler_skill_level=4, preferred_discharge_cms=65.0, weights=self.weights
        )
        self.assertFalse(normal_score.is_ood)
        self.assertEqual(normal_score.ood_reason, "IN_DISTRIBUTION")

        # Moderate z-norm (below max_zscore_norm=6.5) but depressed logits trigger free-energy OOD
        degraded_reach = {
            "reach_id": "0088",
            "canonical_grade": "Class V",
            "grade_level": 5,
            "discharge_cms": 195.0,
            "optimal_discharge_cms": 50.0,
            "line_clarity_score": 0.12,
            "rescue_access_score": 0.10,
        }
        degraded_norm = {"l2_z_norm": 5.2}
        ood_score = self.service.score_single(
            degraded_reach, degraded_norm, paddler_skill_level=3, preferred_discharge_cms=60.0, weights=self.weights
        )
        self.assertTrue(ood_score.is_ood)
        self.assertEqual(ood_score.ood_reason, "OOD_FREE_ENERGY_EXCEEDED")
        self.assertGreater(ood_score.free_energy, self.weights.ood_energy_threshold)

    def test_batch_invariance_with_masked_padding_slots(self) -> None:
        target_reach = {
            "reach_id": "0011",
            "canonical_grade": "Class III",
            "grade_level": 3,
            "discharge_cms": 58.0,
            "optimal_discharge_cms": 60.0,
            "line_clarity_score": 0.86,
            "rescue_access_score": 0.82,
        }
        target_norm = {"l2_z_norm": 0.72}
        single = self.service.score_single(
            target_reach, target_norm, paddler_skill_level=4, preferred_discharge_cms=62.0, weights=self.weights
        )

        # Fresh service instance to bypass cache and prove mathematical batch invariance
        batch_service = FlowSafetyRankerService()
        pad_reach = {
            "reach_id": "PAD-999",
            "canonical_grade": "Class V",
            "grade_level": 5,
            "discharge_cms": 99999.0,
            "optimal_discharge_cms": 10.0,
        }
        pad_norm = {"l2_z_norm": 999.0}
        other_reach = {
            "reach_id": "0024",
            "canonical_grade": "Class IV",
            "grade_level": 4,
            "discharge_cms": 84.0,
            "optimal_discharge_cms": 80.0,
            "line_clarity_score": 0.78,
            "rescue_access_score": 0.71,
        }
        outcome = batch_service.score_batch(
            [
                BatchRankRequestItem(pad_reach, pad_norm, 4, 62.0, valid_mask=False),
                BatchRankRequestItem(target_reach, target_norm, 4, 62.0, valid_mask=True),
                BatchRankRequestItem(other_reach, {"l2_z_norm": 1.1}, 4, 62.0, valid_mask=True),
                BatchRankRequestItem(pad_reach, pad_norm, 4, 62.0, valid_mask=False),
            ],
            self.weights,
        )
        self.assertEqual(outcome.masked_padding_count, 2)
        batched_target = outcome.scores[1]
        self.assertLess(abs(single.safety_score - batched_target.safety_score), 1e-12)
        self.assertLess(abs(single.free_energy - batched_target.free_energy), 1e-12)
        self.assertEqual(single.raw_logits, batched_target.raw_logits)

    def test_cache_hit_and_policy_invalidation_clear(self) -> None:
        reach = {"reach_id": "0037", "canonical_grade": "Class II", "grade_level": 2, "discharge_cms": 42.0}
        first = self.service.score_single(reach, {"l2_z_norm": 0.5}, 3, 45.0, self.weights)
        second = self.service.score_single(reach, {"l2_z_norm": 0.5}, 3, 45.0, self.weights)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(self.service.cache_state().entry_count, 1)

        cleared = self.service.invalidate_policy_cache("hash_v2", 2)
        self.assertEqual(cleared, 1)
        state = self.service.cache_state()
        self.assertEqual(state.entry_count, 0)
        self.assertEqual(state.active_policy_hash, "hash_v2")
        self.assertEqual(state.active_cache_epoch, 2)

    def test_free_energy_decreases_with_higher_logits(self) -> None:
        low_e = compute_helmholtz_free_energy([3.0, 2.0, 1.0], temperature=1.0)
        high_e = compute_helmholtz_free_energy([-2.0, -3.0, -4.0], temperature=1.0)
        self.assertLess(low_e, high_e)

    def test_invalid_logits_or_temperature_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            shifted_logsumexp([], temperature=1.0)
        with self.assertRaises(ValueError):
            shifted_softmax([1.0, 2.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
