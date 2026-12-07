"""Data contracts for spillway danger half-open windows and navigable hydrology reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class SpillwayWindowSpec:
    """Normalized UTC half-open spillway release window [start_utc, end_utc)."""

    window_id: str
    start_utc: datetime
    end_utc: datetime
    peak_discharge_cms: float
    reach_effective_start_utc: datetime
    reach_effective_end_utc: datetime


@dataclass(frozen=True)
class WindowRerankDecision:
    """Per-reach spillway clearance and hydrology time-decay reranking outcome."""

    reach_id: str
    river_name: str
    canonical_grade: str
    grade_level: int
    base_safety_score: float
    decay_factor: float
    reranked_score: float
    allowed: bool
    exclusion_reason: str
    gauge_age_hours: float | None
    conflicting_window_ids: tuple[str, ...] = field(default_factory=tuple)
    policy_hash: str = ""
    cache_epoch: int = 0
    cache_hit: bool = False


@dataclass(frozen=True)
class SpillwayRerankOutcome:
    """Aggregate reranking output separating safe navigable reaches from excluded ones."""

    launch_utc: str
    policy_hash: str
    cache_epoch: int
    decisions: tuple[WindowRerankDecision, ...]
    navigable_decisions: tuple[WindowRerankDecision, ...]
    excluded_ids: tuple[str, ...]


@dataclass(frozen=True)
class SpillwayCacheState:
    """Cache diagnostic snapshot for spillway window reranker."""

    active_policy_hash: str
    active_cache_epoch: int
    entry_count: int
    hits: int
    misses: int
    invalidations: int
    history: tuple[str, ...] = field(default_factory=tuple)
