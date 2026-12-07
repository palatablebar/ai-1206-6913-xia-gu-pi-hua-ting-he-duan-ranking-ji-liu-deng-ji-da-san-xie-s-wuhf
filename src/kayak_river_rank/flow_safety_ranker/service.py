"""Flow safety ranker with shifted LogSumExp, Helmholtz OOD gating, and batch invariance."""

from __future__ import annotations

import math
import threading
from typing import Any, Iterable, Sequence

from .contracts import (
    BatchRankRequestItem,
    FlowSafetyScore,
    PolicyRankWeights,
    RankBatchOutcome,
    RankCacheState,
)


def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute log(sum(exp(x / T))) stably via max-shift without overflow or underflow."""
    if not logits:
        raise ValueError("logits must not be empty")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    scaled = [float(x) / temperature for x in logits]
    anchor = max(scaled)
    if not math.isfinite(anchor):
        raise ValueError("logits contain non-finite values")
    exp_sum = sum(math.exp(val - anchor) for val in scaled)
    return anchor + math.log(exp_sum)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    if not logits:
        raise ValueError("logits must not be empty")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    scaled = [float(x) / temperature for x in logits]
    anchor = max(scaled)
    exps = [math.exp(val - anchor) for val in scaled]
    denom = sum(exps)
    return tuple(val / denom for val in exps)


def compute_helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy E(x) = -T * LogSumExp(logits / T)."""
    lse = shifted_logsumexp(logits, temperature=temperature)
    return -temperature * lse


class FlowSafetyRankerService:
    """Scores canyon reaches independently per item with policy-hash cache invalidation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cache: dict[tuple[Any, ...], FlowSafetyScore] = {}
        self._active_policy_hash: str = ""
        self._active_cache_epoch: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._invalidations: int = 0
        self._invalidation_log: list[str] = []

    def invalidate_policy_cache(self, new_policy_hash: str, new_epoch: int) -> int:
        """Flush cached scores whenever river_policy_vault changes policy hash or epoch."""
        with self._lock:
            cleared = len(self._cache)
            self._cache.clear()
            self._active_policy_hash = str(new_policy_hash)
            self._active_cache_epoch = int(new_epoch)
            self._invalidations += 1
            self._invalidation_log.append(f"epoch={new_epoch}:hash={new_policy_hash[:12]}:cleared={cleared}")
            return cleared

    def cache_state(self) -> RankCacheState:
        with self._lock:
            return RankCacheState(
                active_policy_hash=self._active_policy_hash,
                active_cache_epoch=self._active_cache_epoch,
                entry_count=len(self._cache),
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
                history=tuple(self._invalidation_log[-10:]),
            )

    @staticmethod
    def _field(obj: Any, name: str, default: Any = 0.0) -> Any:
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def _build_reach_logits(
        self,
        reach: Any,
        normalized: Any,
        paddler_skill_level: int,
        preferred_discharge_cms: float,
        weights: PolicyRankWeights,
    ) -> tuple[float, float, float, float]:
        """Compute deterministic per-reach logits from frozen normalized features."""
        discharge = float(self._field(reach, "discharge_cms", 60.0))
        opt_discharge = max(1.0, float(self._field(reach, "optimal_discharge_cms", discharge)))
        clarity = float(self._field(reach, "line_clarity_score", 0.75))
        rescue = float(self._field(reach, "rescue_access_score", 0.75))
        grade_level = int(self._field(reach, "grade_level", 3))
        l2_z = float(self._field(normalized, "l2_z_norm", 0.0))

        rel_flow_err = abs(discharge - opt_discharge) / opt_discharge
        pref_err = abs(discharge - max(1.0, float(preferred_discharge_cms))) / max(
            1.0, float(preferred_discharge_cms)
        )
        hydro_fit = max(-10.0, 2.2 - 2.0 * rel_flow_err - 0.8 * pref_err)
        skill_gap = paddler_skill_level - grade_level
        skill_match = 1.6 if skill_gap >= 0 else max(-8.0, 1.6 + 3.0 * skill_gap)

        z_penalty = max(0.0, l2_z - 2.4) * weights.hazard_penalty
        prime_logit = (
            weights.hydrology_fit * hydro_fit
            + weights.skill_alignment * skill_match
            + weights.line_clarity * (2.0 * clarity - 0.5)
            + weights.rescue_access * (1.8 * rescue - 0.4)
            - z_penalty
        )
        steady_logit = (
            0.75 * weights.hydrology_fit * hydro_fit
            + 0.65 * weights.skill_alignment * skill_match
            + 0.9 * clarity
            - 0.75 * z_penalty
        )
        caution_logit = (
            0.3 * clarity
            + 0.4 * rescue
            - 0.6 * z_penalty
            - (1.2 if skill_gap < 0 else 0.0)
        )
        return (prime_logit, steady_logit, caution_logit)

    def score_single(
        self,
        reach: Any,
        normalized: Any,
        paddler_skill_level: int,
        preferred_discharge_cms: float,
        weights: PolicyRankWeights,
        valid_mask: bool = True,
    ) -> FlowSafetyScore:
        """Score one reach strictly from its own features (invariant to batch composition)."""
        reach_id = str(self._field(reach, "reach_id", "0000"))
        canonical_grade = str(self._field(reach, "canonical_grade", "Class III"))

        if not valid_mask:
            return FlowSafetyScore(
                reach_id=reach_id,
                canonical_grade=canonical_grade,
                raw_logits=(0.0, 0.0, 0.0),
                calibrated_probs=(0.0, 0.0, 0.0),
                safety_score=0.0,
                free_energy=0.0,
                is_ood=True,
                ood_reason="MASKED_PADDING_SLOT",
                valid_mask=False,
                policy_hash=weights.config_hash,
                cache_epoch=weights.cache_epoch,
                cache_hit=False,
            )

        l2_z = float(self._field(normalized, "l2_z_norm", 0.0))
        discharge = float(self._field(reach, "discharge_cms", 60.0))
        opt_discharge = float(self._field(reach, "optimal_discharge_cms", 60.0))
        cache_key = (
            weights.config_hash,
            weights.cache_epoch,
            reach_id,
            paddler_skill_level,
            round(preferred_discharge_cms, 6),
            round(discharge, 6),
            round(opt_discharge, 6),
            round(l2_z, 8),
        )

        with self._lock:
            if self._active_policy_hash and self._active_policy_hash != weights.config_hash:
                self._cache.clear()
                self._active_policy_hash = weights.config_hash
                self._active_cache_epoch = weights.cache_epoch
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._hits += 1
                return FlowSafetyScore(
                    reach_id=cached.reach_id,
                    canonical_grade=cached.canonical_grade,
                    raw_logits=cached.raw_logits,
                    calibrated_probs=cached.calibrated_probs,
                    safety_score=cached.safety_score,
                    free_energy=cached.free_energy,
                    is_ood=cached.is_ood,
                    ood_reason=cached.ood_reason,
                    valid_mask=True,
                    policy_hash=cached.policy_hash,
                    cache_epoch=cached.cache_epoch,
                    cache_hit=True,
                )
            self._misses += 1

        logits = self._build_reach_logits(
            reach, normalized, paddler_skill_level, preferred_discharge_cms, weights
        )
        probs = shifted_softmax(logits, temperature=weights.temperature)
        free_energy = compute_helmholtz_free_energy(logits, temperature=weights.temperature)

        is_ood = False
        ood_reason = "IN_DISTRIBUTION"
        if l2_z > weights.max_zscore_norm:
            is_ood = True
            ood_reason = "OOD_HYDROLOGY_Z_NORM_EXCEEDED"
        elif free_energy > weights.ood_energy_threshold:
            is_ood = True
            ood_reason = "OOD_FREE_ENERGY_EXCEEDED"

        # Composite scalar score combining prime/steady probability mass and negative energy
        safety_score = (0.72 * probs[0] + 0.28 * probs[1]) * 100.0 - max(0.0, free_energy + 4.0) * 2.5
        if is_ood:
            safety_score = min(safety_score, -1.0)

        result = FlowSafetyScore(
            reach_id=reach_id,
            canonical_grade=canonical_grade,
            raw_logits=logits,
            calibrated_probs=probs,
            safety_score=safety_score,
            free_energy=free_energy,
            is_ood=is_ood,
            ood_reason=ood_reason,
            valid_mask=True,
            policy_hash=weights.config_hash,
            cache_epoch=weights.cache_epoch,
            cache_hit=False,
        )

        with self._lock:
            if not self._active_policy_hash:
                self._active_policy_hash = weights.config_hash
                self._active_cache_epoch = weights.cache_epoch
            self._cache[cache_key] = result

        return result

    def score_batch(
        self,
        items: Iterable[BatchRankRequestItem],
        weights: PolicyRankWeights,
    ) -> RankBatchOutcome:
        """Score a batch with padding-mask isolation and OOD filtering."""
        all_scores: list[FlowSafetyScore] = []
        safe_scores: list[FlowSafetyScore] = []
        ood_ids: list[str] = []
        padding_count = 0

        for item in items:
            if not item.valid_mask:
                padding_count += 1
                all_scores.append(
                    self.score_single(
                        item.reach,
                        item.normalized,
                        item.paddler_skill_level,
                        item.preferred_discharge_cms,
                        weights,
                        valid_mask=False,
                    )
                )
                continue

            scored = self.score_single(
                item.reach,
                item.normalized,
                item.paddler_skill_level,
                item.preferred_discharge_cms,
                weights,
                valid_mask=True,
            )
            all_scores.append(scored)
            if scored.is_ood:
                ood_ids.append(scored.reach_id)
            else:
                safe_scores.append(scored)

        safe_sorted = sorted(safe_scores, key=lambda s: (-s.safety_score, s.reach_id))
        return RankBatchOutcome(
            policy_hash=weights.config_hash,
            cache_epoch=weights.cache_epoch,
            scores=tuple(all_scores),
            safe_scores=tuple(safe_sorted),
            ood_rejected_ids=tuple(ood_ids),
            masked_padding_count=padding_count,
        )
