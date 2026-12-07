"""Data contracts for flow safety ranking, OOD free-energy gating, and cache state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PolicyRankWeights:
    """Ranking weights and OOD thresholds bound to a policy config_hash."""

    config_hash: str
    cache_epoch: int
    temperature: float = 1.25
    ood_energy_threshold: float = -1.45
    max_zscore_norm: float = 6.5
    hydrology_fit: float = 1.4
    skill_alignment: float = 1.8
    line_clarity: float = 0.9
    rescue_access: float = 0.7
    hazard_penalty: float = 1.6

    @classmethod
    def from_policy_payload(
        cls,
        payload: dict[str, Any],
        config_hash: str,
        cache_epoch: int,
    ) -> "PolicyRankWeights":
        lw = payload.get("logit_weights") or {}
        return cls(
            config_hash=config_hash,
            cache_epoch=int(cache_epoch),
            temperature=max(0.05, float(payload.get("temperature", 1.25))),
            ood_energy_threshold=float(payload.get("ood_energy_threshold", -1.45)),
            max_zscore_norm=float(payload.get("max_zscore_norm", 6.5)),
            hydrology_fit=float(lw.get("hydrology_fit", 1.4)),
            skill_alignment=float(lw.get("skill_alignment", 1.8)),
            line_clarity=float(lw.get("line_clarity", 0.9)),
            rescue_access=float(lw.get("rescue_access", 0.7)),
            hazard_penalty=float(lw.get("hazard_penalty", 1.6)),
        )


@dataclass(frozen=True)
class BatchRankRequestItem:
    """Single slot in a masked scoring batch (valid_mask=False denotes padding)."""

    reach: Any
    normalized: Any
    paddler_skill_level: int
    preferred_discharge_cms: float
    valid_mask: bool = True


@dataclass(frozen=True)
class FlowSafetyScore:
    """Calibrated per-reach safety ranking score and Helmholtz OOD assessment."""

    reach_id: str
    canonical_grade: str
    raw_logits: tuple[float, ...]
    calibrated_probs: tuple[float, ...]
    safety_score: float
    free_energy: float
    is_ood: bool
    ood_reason: str
    valid_mask: bool
    policy_hash: str
    cache_epoch: int
    cache_hit: bool = False


@dataclass(frozen=True)
class RankBatchOutcome:
    """Batch scoring output separating safe ranked candidates from OOD rejections."""

    policy_hash: str
    cache_epoch: int
    scores: tuple[FlowSafetyScore, ...]
    safe_scores: tuple[FlowSafetyScore, ...]
    ood_rejected_ids: tuple[str, ...]
    masked_padding_count: int


@dataclass(frozen=True)
class RankCacheState:
    """Observable cache diagnostics for policy invalidation verification."""

    active_policy_hash: str
    active_cache_epoch: int
    entry_count: int
    hits: int
    misses: int
    invalidations: int
    history: tuple[str, ...] = field(default_factory=tuple)
