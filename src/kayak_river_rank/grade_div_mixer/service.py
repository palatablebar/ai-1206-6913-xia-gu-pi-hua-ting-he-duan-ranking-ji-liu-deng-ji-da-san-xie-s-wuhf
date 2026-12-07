"""Decimal largest-remainder rapid quota allocator and sliding-window anti-streak mixer."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR, getcontext
from typing import Iterable, Mapping

from .contracts import (
    DiversityMixResult,
    QuotaAllocationPlan,
    RankedGradeCandidate,
    SelectedMixedReach,
)

DEFAULT_GRADE_PRIORITY: tuple[str, ...] = ("Class III", "Class IV", "Class II", "Class V")


def allocate_grade_quotas_decimal(
    total_slots: int,
    grade_weights: Mapping[str, str | float | Decimal],
    supply_by_grade: Mapping[str, int],
    min_floors: Mapping[str, int] | None = None,
) -> QuotaAllocationPlan:
    """Allocate integer slot quotas per rapid grade via Decimal largest-remainder method."""
    ctx = getcontext()
    if ctx.prec < 28:
        ctx.prec = 28

    requested = max(0, int(total_slots))
    floors = min_floors or {}
    grades = sorted(
        set(supply_by_grade.keys()) | set(grade_weights.keys()),
        key=lambda g: DEFAULT_GRADE_PRIORITY.index(g) if g in DEFAULT_GRADE_PRIORITY else 99,
    )
    clean_supply = {g: max(0, int(supply_by_grade.get(g, 0))) for g in grades}
    effective_cap = min(requested, sum(clean_supply.values()))

    if effective_cap == 0 or not grades:
        return QuotaAllocationPlan(
            total_requested=requested,
            total_allocated=0,
            effective_capacity=0,
            quotas={g: 0 for g in grades},
            remainders={g: Decimal("0") for g in grades},
            supply_by_grade=clean_supply,
            conserved=True,
        )

    dec_weights: dict[str, Decimal] = {}
    for g in grades:
        raw_w = grade_weights.get(g, "0")
        w = Decimal(str(raw_w))
        if w < Decimal("0"):
            w = Decimal("0")
        if clean_supply[g] == 0:
            w = Decimal("0")
        dec_weights[g] = w

    weight_sum = sum(dec_weights.values(), Decimal("0"))
    if weight_sum <= Decimal("0"):
        for g in grades:
            if clean_supply[g] > 0:
                dec_weights[g] = Decimal(clean_supply[g])
        weight_sum = sum(dec_weights.values(), Decimal("0"))

    # Initialize with constrained minimum floors
    quotas: dict[str, int] = {}
    remain_cap = effective_cap
    for g in grades:
        floor_req = max(0, int(floors.get(g, 0)))
        allowed = min(floor_req, clean_supply[g], remain_cap)
        quotas[g] = allowed
        remain_cap -= allowed

    remainders: dict[str, Decimal] = {g: Decimal("0") for g in grades}

    if remain_cap > 0:
        # Iteratively distribute remaining slots while respecting per-grade supply caps
        active_grades = [g for g in grades if quotas[g] < clean_supply[g]]
        while remain_cap > 0 and active_grades:
            active_weight = sum((dec_weights[g] for g in active_grades), Decimal("0"))
            if active_weight <= Decimal("0"):
                active_weight = Decimal(len(active_grades))
                eff_weights = {g: Decimal("1") for g in active_grades}
            else:
                eff_weights = {g: dec_weights[g] for g in active_grades}

            round_adds: dict[str, int] = {}
            round_rems: dict[str, Decimal] = {}
            for g in active_grades:
                headroom = clean_supply[g] - quotas[g]
                exact = (Decimal(remain_cap) * eff_weights[g]) / active_weight
                whole = int(exact.to_integral_value(rounding=ROUND_FLOOR))
                capped_whole = min(whole, headroom)
                round_adds[g] = capped_whole
                round_rems[g] = exact - Decimal(whole) if whole < headroom else Decimal("-1")

            assigned = sum(round_adds.values())
            for g, add_val in round_adds.items():
                quotas[g] += add_val
            remain_cap -= assigned

            for g, rem in round_rems.items():
                if rem >= Decimal("0"):
                    remainders[g] = rem

            if remain_cap > 0:
                # Largest remainder pass with deterministic tie-break
                eligible = [g for g in active_grades if quotas[g] < clean_supply[g]]
                eligible.sort(
                    key=lambda g: (
                        -remainders.get(g, Decimal("0")),
                        -dec_weights.get(g, Decimal("0")),
                        DEFAULT_GRADE_PRIORITY.index(g) if g in DEFAULT_GRADE_PRIORITY else 99,
                        g,
                    )
                )
                progressed = False
                for g in eligible:
                    if remain_cap == 0:
                        break
                    if quotas[g] < clean_supply[g]:
                        quotas[g] += 1
                        remain_cap -= 1
                        progressed = True
                if not progressed:
                    break
            active_grades = [g for g in grades if quotas[g] < clean_supply[g]]

    total_allocated = sum(quotas.values())
    if total_allocated != effective_cap:
        raise AssertionError(
            f"quota conservation violated: allocated={total_allocated} expected={effective_cap}"
        )

    return QuotaAllocationPlan(
        total_requested=requested,
        total_allocated=total_allocated,
        effective_capacity=effective_cap,
        quotas=quotas,
        remainders=remainders,
        supply_by_grade=clean_supply,
        conserved=True,
    )


class GradeDiversityMixerService:
    """Prevents consecutive rapid-grade streaks while honoring Decimal quota conservation."""

    def __init__(
        self,
        window_size: int = 3,
        max_consecutive_same_grade: int = 1,
        max_per_window: int = 2,
    ) -> None:
        self.window_size = max(2, int(window_size))
        self.max_consecutive = max(1, int(max_consecutive_same_grade))
        self.max_per_window = max(1, int(max_per_window))

    @staticmethod
    def _trailing_streak(picked_grades: list[str], candidate_grade: str) -> int:
        streak = 0
        for g in reversed(picked_grades):
            if g == candidate_grade:
                streak += 1
            else:
                break
        return streak

    def _violates_window(self, picked_grades: list[str], candidate_grade: str) -> bool:
        if self._trailing_streak(picked_grades, candidate_grade) >= self.max_consecutive:
            return True
        if len(picked_grades) >= 1:
            recent = picked_grades[-(self.window_size - 1) :] if self.window_size > 1 else []
            if recent.count(candidate_grade) >= self.max_per_window:
                return True
        return False

    def mix(
        self,
        candidates: Iterable[RankedGradeCandidate],
        top_k: int,
        grade_weights: Mapping[str, str | float | Decimal],
        min_floors: Mapping[str, int] | None = None,
    ) -> DiversityMixResult:
        """Select top_k reaches satisfying quota conservation and sliding-window diversity."""
        ordered_pool = sorted(
            candidates,
            key=lambda c: (-c.score, c.reach_id),
        )
        supply_by_grade: dict[str, int] = {}
        for cand in ordered_pool:
            supply_by_grade[cand.canonical_grade] = supply_by_grade.get(cand.canonical_grade, 0) + 1

        plan = allocate_grade_quotas_decimal(
            total_slots=top_k,
            grade_weights=grade_weights,
            supply_by_grade=supply_by_grade,
            min_floors=min_floors,
        )

        remaining_quota = dict(plan.quotas)
        remaining_pool = list(ordered_pool)
        selected: list[SelectedMixedReach] = []
        picked_grades: list[str] = []
        actual_counts: dict[str, int] = {}
        window_violations = 0

        while len(selected) < plan.effective_capacity and remaining_pool:
            chosen_idx: int | None = None
            reason = "DIVERSE_QUOTA_PICK"

            # Tier 1: has remaining quota AND satisfies sliding window + streak constraint
            for idx, cand in enumerate(remaining_pool):
                if remaining_quota.get(cand.canonical_grade, 0) <= 0:
                    continue
                if not self._violates_window(picked_grades, cand.canonical_grade):
                    chosen_idx = idx
                    break

            # Tier 2: has remaining quota, relax sliding window when strict non-streak unavailable
            if chosen_idx is None:
                for idx, cand in enumerate(remaining_pool):
                    if remaining_quota.get(cand.canonical_grade, 0) > 0:
                        chosen_idx = idx
                        reason = "STREAK_RELAXED"
                        window_violations += 1
                        break

            # Tier 3: fallback spillover if quotas were exhausted early
            if chosen_idx is None:
                chosen_idx = 0
                reason = "QUOTA_SPILLOVER"
                if self._violates_window(picked_grades, remaining_pool[0].canonical_grade):
                    window_violations += 1

            picked = remaining_pool.pop(chosen_idx)
            streak_before = self._trailing_streak(picked_grades, picked.canonical_grade)
            streak_at_pick = streak_before + 1
            picked_grades.append(picked.canonical_grade)
            if remaining_quota.get(picked.canonical_grade, 0) > 0:
                remaining_quota[picked.canonical_grade] -= 1
            actual_counts[picked.canonical_grade] = actual_counts.get(picked.canonical_grade, 0) + 1

            selected.append(
                SelectedMixedReach(
                    rank=len(selected) + 1,
                    reach_id=picked.reach_id,
                    river_name=picked.river_name,
                    canonical_grade=picked.canonical_grade,
                    grade_level=picked.grade_level,
                    score=picked.score,
                    selection_reason=reason,
                    consecutive_streak_at_pick=streak_at_pick,
                    metadata=dict(picked.metadata),
                )
            )

        max_streak = max((item.consecutive_streak_at_pick for item in selected), default=0)
        return DiversityMixResult(
            quota_plan=plan,
            selected=tuple(selected),
            actual_counts=actual_counts,
            max_consecutive_streak=max_streak,
            window_violations=window_violations,
        )
