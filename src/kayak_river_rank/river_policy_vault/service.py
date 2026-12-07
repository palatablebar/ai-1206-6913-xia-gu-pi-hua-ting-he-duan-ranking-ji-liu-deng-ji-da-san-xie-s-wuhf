"""Policy vault managing rapid quotas, spillway weights, optimistic locking, and invalidation broadcast."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

from kayak_river_rank.flow_safety_ranker.service import FlowSafetyRankerService
from kayak_river_rank.kayak_rank_journal.service import KayakRankJournalService
from kayak_river_rank.spillway_win_rerank.service import SpillwayWindowRerankService
from kayak_river_rank.wal_db import RiverRankWalDB

from .contracts import (
    BROADCAST_TARGETS,
    InvalidationBroadcastReceipt,
    PolicyEdition,
    PolicyTransitionResult,
)


class PolicyValidationError(ValueError):
    """Raised when a proposed river ranking policy payload fails domain validation."""


def validate_policy_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize policy configuration fields before committing."""
    cleaned = dict(payload)
    temperature = float(cleaned.get("temperature", 1.25))
    if temperature <= 0.05 or temperature > 50.0:
        raise PolicyValidationError("temperature must lie within (0.05, 50.0]")
    cleaned["temperature"] = temperature

    window_size = int(cleaned.get("sliding_window_size", 3))
    if window_size < 2 or window_size > 10:
        raise PolicyValidationError("sliding_window_size must lie within [2, 10]")
    cleaned["sliding_window_size"] = window_size

    max_consec = int(cleaned.get("max_consecutive_same_grade", 1))
    if max_consec < 1 or max_consec > 5:
        raise PolicyValidationError("max_consecutive_same_grade must lie within [1, 5]")
    cleaned["max_consecutive_same_grade"] = max_consec

    buffer_mins = int(cleaned.get("spillway_safety_buffer_minutes", 15))
    if buffer_mins < 0 or buffer_mins > 240:
        raise PolicyValidationError("spillway_safety_buffer_minutes must lie within [0, 240]")
    cleaned["spillway_safety_buffer_minutes"] = buffer_mins

    for key, low, high in (
        ("spillway_buffer_min_minutes", 0.0, 240.0),
        ("spillway_buffer_max_minutes", 0.0, 480.0),
        ("spillway_strong_peak_cms", 1.0, 100000.0),
        ("spillway_peak_buffer_coef", 0.0, 240.0),
        ("spillway_gauge_age_buffer_coef", 0.0, 60.0),
        ("spillway_rising_limb_buffer_coef", 0.0, 240.0),
    ):
        if key in cleaned:
            val = float(cleaned[key])
            if val < low or val > high:
                raise PolicyValidationError(f"{key} must lie within [{low}, {high}]")
            cleaned[key] = val

    max_age = float(cleaned.get("max_gauge_age_hours", 18.0))
    if max_age <= 0.0 or max_age > 168.0:
        raise PolicyValidationError("max_gauge_age_hours must lie within (0, 168]")
    cleaned["max_gauge_age_hours"] = max_age

    half_life = float(cleaned.get("gauge_half_life_hours", 6.0))
    if half_life < 0.5 or half_life > 72.0:
        raise PolicyValidationError("gauge_half_life_hours must lie within [0.5, 72.0]")
    cleaned["gauge_half_life_hours"] = half_life

    raw_weights = cleaned.get("grade_weights") or {}
    if not isinstance(raw_weights, Mapping) or not raw_weights:
        raise PolicyValidationError("grade_weights must be a non-empty mapping")
    normalized_weights: dict[str, str] = {}
    total_w = Decimal("0")
    for grade, val in raw_weights.items():
        try:
            dec = Decimal(str(val))
        except (InvalidOperation, ValueError) as exc:
            raise PolicyValidationError(f"invalid weight for {grade}: {val}") from exc
        if dec < Decimal("0"):
            raise PolicyValidationError(f"negative grade weight not allowed for {grade}")
        normalized_weights[str(grade)] = str(dec)
        total_w += dec
    if total_w <= Decimal("0"):
        raise PolicyValidationError("grade_weights total must be positive")
    cleaned["grade_weights"] = normalized_weights

    return cleaned


class RiverPolicyVaultService:
    """Coordinates policy versioning, rollback, and downstream cache invalidation broadcast."""

    def __init__(
        self,
        db: RiverRankWalDB,
        ranker: FlowSafetyRankerService,
        reranker: SpillwayWindowRerankService,
        journal: KayakRankJournalService,
    ) -> None:
        self.db = db
        self._ranker = ranker
        self._reranker = reranker
        self._journal = journal

    @staticmethod
    def _to_edition(raw: dict[str, Any]) -> PolicyEdition:
        return PolicyEdition(
            version=int(raw["version"]),
            policy_id=str(raw["policy_id"]),
            config_hash=str(raw["config_hash"]),
            payload=dict(raw["payload"]),
            operator=str(raw["operator"]),
            change_note=str(raw["change_note"]),
            source_version=raw["source_version"],
            created_at=str(raw["created_at"]),
            cache_epoch=int(raw["cache_epoch"]),
        )

    def _broadcast_invalidation(
        self, new_hash: str, new_epoch: int
    ) -> tuple[InvalidationBroadcastReceipt, ...]:
        cleared_ranker = self._ranker.invalidate_policy_cache(new_hash, new_epoch)
        cleared_reranker = self._reranker.invalidate_policy_cache(new_hash, new_epoch)
        cleared_journal = self._journal.invalidate_policy_cache(new_hash, new_epoch)
        return (
            InvalidationBroadcastReceipt(
                target_module="flow_safety_ranker",
                new_policy_hash=new_hash,
                new_cache_epoch=new_epoch,
                cleared_entries=cleared_ranker,
            ),
            InvalidationBroadcastReceipt(
                target_module="spillway_win_rerank",
                new_policy_hash=new_hash,
                new_cache_epoch=new_epoch,
                cleared_entries=cleared_reranker,
            ),
            InvalidationBroadcastReceipt(
                target_module="kayak_rank_journal",
                new_policy_hash=new_hash,
                new_cache_epoch=new_epoch,
                cleared_entries=cleared_journal,
            ),
        )

    def seed_policy(self, initial_payload: Mapping[str, Any], operator: str = "bootstrap") -> PolicyEdition:
        """Seed initial policy if none active and synchronize downstream cache epoch."""
        validated = validate_policy_payload(initial_payload)
        raw = self.db.seed_policy_if_empty(validated, operator=operator)
        edition = self._to_edition(raw)
        self._broadcast_invalidation(edition.config_hash, edition.cache_epoch)
        return edition

    def get_active_policy(self) -> PolicyEdition:
        return self._to_edition(self.db.get_active_policy())

    def list_history(self) -> list[dict[str, Any]]:
        return self.db.list_policy_history()

    def list_invalidation_events(self) -> list[dict[str, Any]]:
        return self.db.list_invalidation_events()

    def publish_policy(
        self,
        expected_version: int,
        updates: Mapping[str, Any],
        operator: str = "hydro-ops",
        change_note: str = "policy update",
    ) -> PolicyTransitionResult:
        """Apply partial updates atop current policy using BEGIN IMMEDIATE optimistic lock."""
        current = self.get_active_policy()
        merged = dict(current.payload)
        for key, value in updates.items():
            if key in {"grade_weights", "grade_min_floors", "logit_weights"} and isinstance(
                value, Mapping
            ):
                nested = dict(merged.get(key) or {})
                nested.update(value)
                merged[key] = nested
            else:
                merged[key] = value

        validated = validate_policy_payload(merged)
        raw = self.db.publish_policy_optimistic(
            expected_version=int(expected_version),
            new_payload=validated,
            operator=operator,
            change_note=change_note,
            targets=BROADCAST_TARGETS,
        )
        edition = self._to_edition(raw)
        receipts = self._broadcast_invalidation(edition.config_hash, edition.cache_epoch)
        return PolicyTransitionResult(
            edition=edition,
            receipts=receipts,
            events_recorded=len(receipts),
        )

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        operator: str = "hydro-ops",
        change_note: str = "policy rollback",
    ) -> PolicyTransitionResult:
        """Roll back to a prior edition via monotonic version bump and cache broadcast."""
        raw = self.db.rollback_policy_optimistic(
            expected_version=int(expected_version),
            target_version=int(target_version),
            operator=operator,
            change_note=change_note,
            targets=BROADCAST_TARGETS,
        )
        edition = self._to_edition(raw)
        receipts = self._broadcast_invalidation(edition.config_hash, edition.cache_epoch)
        return PolicyTransitionResult(
            edition=edition,
            receipts=receipts,
            events_recorded=len(receipts),
        )
