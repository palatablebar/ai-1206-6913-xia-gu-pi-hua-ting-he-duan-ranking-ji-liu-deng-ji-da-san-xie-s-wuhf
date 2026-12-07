"""End-to-end orchestration pipeline connecting all eight river ranking modules."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from kayak_river_rank.flow_safety_ranker import (
    BatchRankRequestItem,
    FlowSafetyRankerService,
    PolicyRankWeights,
)
from kayak_river_rank.grade_div_mixer import (
    GradeDiversityMixerService,
    RankedGradeCandidate,
)
from kayak_river_rank.kayak_rank_journal import KayakRankJournalService
from kayak_river_rank.paddler_ctx_prep import PaddlerContextPrepService
from kayak_river_rank.rapid_rank_eval import RapidRankEvalService
from kayak_river_rank.rapid_welford_norm import RapidWelfordNormService
from kayak_river_rank.river_policy_vault import RiverPolicyVaultService
from kayak_river_rank.spillway_win_rerank import SpillwayWindowRerankService
from kayak_river_rank.wal_db import RiverRankWalDB


def resolve_project_root() -> Path:
    """Resolve project root relative to package source tree."""
    return Path(__file__).resolve().parents[2]


class CanyonKayakRankPipeline:
    """Facade wiring all eight river ranking modules with shared SQLite WAL state."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        reaches_path: str | Path | None = None,
    ) -> None:
        root = resolve_project_root()
        resolved_db = Path(
            db_path or os.environ.get("KAYAK_DB_PATH") or (root / "tmp" / "kayak_river_rank.sqlite3")
        )
        resolved_policy = Path(
            policy_path
            or os.environ.get("KAYAK_POLICY_PATH")
            or (root / "configs" / "river_rank_policy.json")
        )
        resolved_reaches = Path(
            reaches_path
            or os.environ.get("KAYAK_REACHES_PATH")
            or (root / "configs" / "canyon_reaches.json")
        )

        self.policy_path = resolved_policy
        self.reaches_path = resolved_reaches
        self.db = RiverRankWalDB(resolved_db)

        self.prep_service = PaddlerContextPrepService(allow_step_up=0)
        self.norm_service = RapidWelfordNormService()
        self.ranker_service = FlowSafetyRankerService()
        self.reranker_service = SpillwayWindowRerankService(db=self.db)
        self.mixer_service = GradeDiversityMixerService()
        self.journal_service = KayakRankJournalService(self.db)
        self.policy_vault = RiverPolicyVaultService(
            db=self.db,
            ranker=self.ranker_service,
            reranker=self.reranker_service,
            journal=self.journal_service,
        )
        self.eval_service = RapidRankEvalService()

        initial_policy = self._load_json_file(resolved_policy)
        self.policy_vault.seed_policy(initial_policy, operator="bootstrap")

    @staticmethod
    def _load_json_file(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def load_default_reaches(self) -> list[dict[str, Any]]:
        data = self._load_json_file(self.reaches_path)
        return list(data.get("reaches") or [])

    def ingest_spillway_advisory(self, raw_advisory: Mapping[str, Any]) -> dict[str, Any]:
        """Apply a versioned upstream spillway advisory and invalidate stale rerank results."""
        result = self.reranker_service.ingest_advisory(raw_advisory)
        return asdict(result)

    def active_spillway_advisories(self) -> list[dict[str, Any]]:
        return [asdict(advisory) for advisory in self.reranker_service.active_advisories()]

    def dispatch_ranking(
        self,
        raw_request: Mapping[str, Any],
        raw_reaches: list[dict[str, Any]] | None = None,
        trip_duration_minutes: int = 0,
        apply_travel_lag: bool = True,
        record_journal: bool = True,
    ) -> dict[str, Any]:
        """Run full prep -> Welford norm -> safety rank -> spillway filter -> diversity mix -> journal."""
        reaches_input = raw_reaches if raw_reaches is not None else self.load_default_reaches()
        edition = self.policy_vault.get_active_policy()
        payload = edition.payload

        prep_result = self.prep_service.prepare_batch(dict(raw_request), reaches_input)
        req = prep_result.request

        if not req.is_valid:
            if record_journal:
                self.journal_service.record_decision(
                    request_id=req.request_id,
                    paddler_id=req.paddler_id,
                    policy_version=edition.version,
                    config_hash=edition.config_hash,
                    selected_ids=[],
                    excluded_ids=[],
                    ood_rejected=[],
                    metrics={"status": "INVALID_REQUEST", "reason": req.rejection_reason},
                )
            return {
                "status": "INVALID_REQUEST",
                "reason": req.rejection_reason,
                "request": asdict(req),
                "policy_version": edition.version,
                "config_hash": edition.config_hash,
                "cache_epoch": edition.cache_epoch,
                "selected": [],
            }

        baseline_raw = payload.get("baseline_feature_stats") or {}
        if baseline_raw:
            snapshot = self.norm_service.load_snapshot(baseline_raw)
        else:
            snapshot = self.norm_service.fit_snapshot(prep_result.compatible_candidates)

        norm_by_id = {
            c.reach_id: self.norm_service.normalize_reach(c, snapshot)
            for c in prep_result.compatible_candidates
        }

        weights = PolicyRankWeights.from_policy_payload(
            payload, config_hash=edition.config_hash, cache_epoch=edition.cache_epoch
        )
        batch_items = [
            BatchRankRequestItem(
                reach=c,
                normalized=norm_by_id[c.reach_id],
                paddler_skill_level=req.skill_level,
                preferred_discharge_cms=req.preferred_discharge_cms,
                valid_mask=True,
            )
            for c in prep_result.compatible_candidates
        ]
        rank_outcome = self.ranker_service.score_batch(batch_items, weights)

        safe_by_id = {s.reach_id: s for s in rank_outcome.safe_scores}
        compatible_by_id = {c.reach_id: c for c in prep_result.compatible_candidates}
        rerank_inputs = [
            (compatible_by_id[rid], score_obj.safety_score)
            for rid, score_obj in safe_by_id.items()
        ]
        rerank_outcome = self.reranker_service.rerank_candidates(
            candidates=rerank_inputs,
            launch_time=req.launch_time_raw,
            policy_payload=payload,
            policy_hash=edition.config_hash,
            cache_epoch=edition.cache_epoch,
            trip_duration_minutes=trip_duration_minutes,
            apply_travel_lag=apply_travel_lag,
        )

        mixer = GradeDiversityMixerService(
            window_size=int(payload.get("sliding_window_size", 3)),
            max_consecutive_same_grade=int(payload.get("max_consecutive_same_grade", 1)),
            max_per_window=int(payload.get("max_per_window", 2)),
        )
        mix_inputs = [
            RankedGradeCandidate(
                reach_id=dec.reach_id,
                river_name=dec.river_name,
                canonical_grade=dec.canonical_grade,
                grade_level=dec.grade_level,
                score=dec.reranked_score,
                metadata={
                    "decay_factor": round(dec.decay_factor, 6),
                    "gauge_age_hours": dec.gauge_age_hours,
                    "free_energy": round(safe_by_id[dec.reach_id].free_energy, 6),
                },
            )
            for dec in rerank_outcome.navigable_decisions
        ]
        mix_result = mixer.mix(
            candidates=mix_inputs,
            top_k=req.top_k,
            grade_weights=payload.get("grade_weights") or {},
            min_floors=payload.get("grade_min_floors") or {},
        )

        selected_ids = [item.reach_id for item in mix_result.selected]
        excluded_ids = list(prep_result.rejected_for_skill) + list(rerank_outcome.excluded_ids)
        ood_rejected = list(rank_outcome.ood_rejected_ids)

        journal_entry = None
        if record_journal:
            rec = self.journal_service.record_decision(
                request_id=req.request_id,
                paddler_id=req.paddler_id,
                policy_version=edition.version,
                config_hash=edition.config_hash,
                selected_ids=selected_ids,
                excluded_ids=excluded_ids,
                ood_rejected=ood_rejected,
                metrics={
                    "max_consecutive_streak": mix_result.max_consecutive_streak,
                    "quota_conserved": mix_result.quota_plan.conserved,
                    "sentinel_replacements": prep_result.total_sentinel_replacements,
                },
            )
            journal_entry = {
                "seq_id": rec.seq_id,
                "entry_hash": rec.entry_hash,
                "prev_hash": rec.prev_hash,
            }

        return {
            "status": "OK",
            "request_id": req.request_id,
            "paddler_id": req.paddler_id,
            "paddler_skill_grade": req.canonical_skill_grade,
            "policy_version": edition.version,
            "config_hash": edition.config_hash,
            "cache_epoch": edition.cache_epoch,
            "sentinel_replacements": prep_result.total_sentinel_replacements,
            "rejected_for_skill": list(prep_result.rejected_for_skill),
            "ood_rejected_ids": ood_rejected,
            "spillway_excluded_ids": list(rerank_outcome.excluded_ids),
            "quota_plan": {
                "total_requested": mix_result.quota_plan.total_requested,
                "total_allocated": mix_result.quota_plan.total_allocated,
                "effective_capacity": mix_result.quota_plan.effective_capacity,
                "quotas": mix_result.quota_plan.quotas,
                "conserved": mix_result.quota_plan.conserved,
            },
            "max_consecutive_streak": mix_result.max_consecutive_streak,
            "window_violations": mix_result.window_violations,
            "selected": [asdict(item) for item in mix_result.selected],
            "journal_entry": journal_entry,
        }

    def health_summary(self) -> dict[str, Any]:
        edition = self.policy_vault.get_active_policy()
        return {
            "status": "ok",
            "service": "kayak_river_rank",
            "policy_version": edition.version,
            "config_hash": edition.config_hash,
            "cache_epoch": edition.cache_epoch,
            "caches": {
                "flow_safety_ranker": asdict(self.ranker_service.cache_state()),
                "spillway_win_rerank": asdict(self.reranker_service.cache_state()),
                "kayak_rank_journal": asdict(self.journal_service.cache_state()),
            },
        }
