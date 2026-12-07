"""Data contracts for Decimal difficulty quota allocation and sliding-window grade mixing."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class RankedGradeCandidate:
    """Candidate reach entering diversity mixing after scoring or time-window reranking."""

    reach_id: str
    river_name: str
    canonical_grade: str
    grade_level: int
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuotaAllocationPlan:
    """Exact Decimal largest-remainder quota plan with conservation verification."""

    total_requested: int
    total_allocated: int
    effective_capacity: int
    quotas: dict[str, int]
    remainders: dict[str, Decimal]
    supply_by_grade: dict[str, int]
    conserved: bool


@dataclass(frozen=True)
class SelectedMixedReach:
    """Single slot in the diversity-mixed rapid ranking output."""

    rank: int
    reach_id: str
    river_name: str
    canonical_grade: str
    grade_level: int
    score: float
    selection_reason: str
    consecutive_streak_at_pick: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DiversityMixResult:
    """Final grade-diversified reach list with quota and streak diagnostics."""

    quota_plan: QuotaAllocationPlan
    selected: tuple[SelectedMixedReach, ...]
    actual_counts: dict[str, int]
    max_consecutive_streak: int
    window_violations: int
