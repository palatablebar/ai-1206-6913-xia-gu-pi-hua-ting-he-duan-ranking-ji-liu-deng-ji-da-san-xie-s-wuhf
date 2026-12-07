"""Data contracts for ranking NDCG@K, diversity entropy, and empty-safe slice evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvalSliceInput:
    """Single offline evaluation slice for canyon reach ranking and safety gates."""

    slice_id: str
    ranked_ids: tuple[str, ...]
    ranked_grades: tuple[str, ...]
    relevance_by_id: dict[str, float]
    hazardous_ids: tuple[str, ...] = field(default_factory=tuple)
    ood_ids: tuple[str, ...] = field(default_factory=tuple)
    rejected_ood_ids: tuple[str, ...] = field(default_factory=tuple)
    k: int = 5


@dataclass(frozen=True)
class EvalSliceMetrics:
    """Computed quality, diversity, and safety metrics for one evaluation slice."""

    slice_id: str
    status_code: str
    ndcg_at_k: float
    mrr_at_k: float
    diversity_entropy: float
    normalized_entropy: float
    max_consecutive_streak: int
    hazard_leak_count: int
    hazard_leak_rate: float
    ood_recall: float
    ood_precision: float
    k: int


@dataclass(frozen=True)
class EvalBatchReport:
    """Aggregated evaluation summary across multiple query/hydrology slices."""

    total_slices: int
    scorable_ndcg_slices: int
    mean_ndcg_at_k: float
    mean_mrr_at_k: float
    mean_normalized_entropy: float
    total_hazard_leaks: int
    status_counts: dict[str, int]
    slice_results: tuple[EvalSliceMetrics, ...]
