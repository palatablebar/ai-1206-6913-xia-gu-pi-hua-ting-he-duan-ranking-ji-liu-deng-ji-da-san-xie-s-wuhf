"""Evaluation service for NDCG@K, rapid-grade diversity entropy, and empty-set safe probes."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from .contracts import EvalBatchReport, EvalSliceInput, EvalSliceMetrics


def compute_dcg(gains: Sequence[float]) -> float:
    """Compute base-2 discounted cumulative gain over ranked positions."""
    total = 0.0
    for idx, gain in enumerate(gains):
        if gain > 0.0:
            total += gain / math.log2(idx + 2.0)
    return total


def compute_shannon_entropy(labels: Sequence[str]) -> tuple[float, float]:
    """Return (raw_shannon_entropy, normalized_entropy_in_[0,1]) with empty/single-class guards."""
    if not labels:
        return 0.0, 0.0
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    total = len(labels)
    num_classes = len(counts)
    if num_classes <= 1 or total <= 1:
        return 0.0, 0.0
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0.0:
            entropy -= p * math.log2(p)
    max_entropy = math.log2(num_classes)
    normalized = entropy / max_entropy if max_entropy > 0.0 else 0.0
    return entropy, min(1.0, max(0.0, normalized))


def compute_max_streak(labels: Sequence[str]) -> int:
    """Compute maximum consecutive identical rapid-grade run length."""
    if not labels:
        return 0
    best = 1
    current = 1
    for idx in range(1, len(labels)):
        if labels[idx] == labels[idx - 1]:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


class RapidRankEvalService:
    """Executes safe offline ranking and safety metrics without division-by-zero failures."""

    @staticmethod
    def _classify_status(has_preds: bool, has_positive_gt: bool) -> str:
        if not has_preds and not has_positive_gt:
            return "EMPTY_BOTH"
        if not has_preds:
            return "EMPTY_PREDICTIONS"
        if not has_positive_gt:
            return "NO_RELEVANT_GT"
        return "EVAL_OK"

    @staticmethod
    def _safe_ood_metrics(
        ood_truth: set[str], rejected_ood: set[str]
    ) -> tuple[float, float]:
        if not ood_truth and not rejected_ood:
            return 1.0, 1.0
        tp = len(ood_truth & rejected_ood)
        recall = (tp / len(ood_truth)) if ood_truth else 1.0
        precision = (tp / len(rejected_ood)) if rejected_ood else (0.0 if ood_truth else 1.0)
        return recall, precision

    def evaluate_slice(self, slice_input: EvalSliceInput) -> EvalSliceMetrics:
        """Compute NDCG@K, MRR@K, diversity entropy, and safety leakage for one slice."""
        k = max(1, int(slice_input.k))
        top_ids = list(slice_input.ranked_ids[:k])
        top_grades = list(slice_input.ranked_grades[: len(top_ids)])
        positive_gt = {
            rid: float(rel)
            for rid, rel in slice_input.relevance_by_id.items()
            if float(rel) > 0.0
        }

        has_preds = len(top_ids) > 0
        has_positive_gt = len(positive_gt) > 0
        status_code = self._classify_status(has_preds, has_positive_gt)

        if has_preds and has_positive_gt:
            gains = [positive_gt.get(rid, 0.0) for rid in top_ids]
            ideal_gains = sorted(positive_gt.values(), reverse=True)[:k]
            dcg = compute_dcg(gains)
            idcg = compute_dcg(ideal_gains)
            ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

            mrr = 0.0
            for idx, rid in enumerate(top_ids):
                if positive_gt.get(rid, 0.0) > 0.0:
                    mrr = 1.0 / float(idx + 1)
                    break
        else:
            ndcg = 0.0
            mrr = 0.0

        raw_ent, norm_ent = compute_shannon_entropy(top_grades)
        max_streak = compute_max_streak(top_grades)

        hazard_set = set(slice_input.hazardous_ids)
        leaked = [rid for rid in top_ids if rid in hazard_set]
        hazard_leak_count = len(leaked)
        hazard_leak_rate = (hazard_leak_count / len(top_ids)) if top_ids else 0.0

        ood_recall, ood_precision = self._safe_ood_metrics(
            set(slice_input.ood_ids),
            set(slice_input.rejected_ood_ids),
        )

        return EvalSliceMetrics(
            slice_id=slice_input.slice_id,
            status_code=status_code,
            ndcg_at_k=ndcg,
            mrr_at_k=mrr,
            diversity_entropy=raw_ent,
            normalized_entropy=norm_ent,
            max_consecutive_streak=max_streak,
            hazard_leak_count=hazard_leak_count,
            hazard_leak_rate=hazard_leak_rate,
            ood_recall=ood_recall,
            ood_precision=ood_precision,
            k=k,
        )

    def evaluate_raw_slice(self, raw_slice: Mapping[str, object]) -> EvalSliceMetrics:
        """Parse a dictionary-based evaluation slice and compute metrics safely."""
        rel_raw = raw_slice.get("relevance_by_id") or {}
        rel_map = (
            {str(k): float(v) for k, v in rel_raw.items()}
            if isinstance(rel_raw, Mapping)
            else {}
        )
        spec = EvalSliceInput(
            slice_id=str(raw_slice.get("slice_id") or "SLICE-ANON"),
            ranked_ids=tuple(str(x) for x in (raw_slice.get("ranked_ids") or [])),
            ranked_grades=tuple(str(x) for x in (raw_slice.get("ranked_grades") or [])),
            relevance_by_id=rel_map,
            hazardous_ids=tuple(str(x) for x in (raw_slice.get("hazardous_ids") or [])),
            ood_ids=tuple(str(x) for x in (raw_slice.get("ood_ids") or [])),
            rejected_ood_ids=tuple(str(x) for x in (raw_slice.get("rejected_ood_ids") or [])),
            k=int(raw_slice.get("k") or 5),
        )
        return self.evaluate_slice(spec)

    def evaluate_slices(self, slices: Iterable[EvalSliceInput | Mapping[str, object]]) -> EvalBatchReport:
        """Evaluate multiple slices and summarize metrics without zero-division errors."""
        results: list[EvalSliceMetrics] = []
        status_counts: dict[str, int] = {}
        for item in slices:
            metric = (
                item
                if isinstance(item, EvalSliceInput)
                else self.evaluate_raw_slice(item)
            )
            if isinstance(item, EvalSliceInput):
                metric = self.evaluate_slice(item)
            results.append(metric)
            status_counts[metric.status_code] = status_counts.get(metric.status_code, 0) + 1

        scorable = [r for r in results if r.status_code == "EVAL_OK"]
        if scorable:
            mean_ndcg = sum(r.ndcg_at_k for r in scorable) / len(scorable)
            mean_mrr = sum(r.mrr_at_k for r in scorable) / len(scorable)
            mean_ent = sum(r.normalized_entropy for r in scorable) / len(scorable)
        else:
            mean_ndcg = 0.0
            mean_mrr = 0.0
            mean_ent = 0.0

        total_leaks = sum(r.hazard_leak_count for r in results)
        return EvalBatchReport(
            total_slices=len(results),
            scorable_ndcg_slices=len(scorable),
            mean_ndcg_at_k=mean_ndcg,
            mean_mrr_at_k=mean_mrr,
            mean_normalized_entropy=mean_ent,
            total_hazard_leaks=total_leaks,
            status_counts=status_counts,
            slice_results=tuple(results),
        )
