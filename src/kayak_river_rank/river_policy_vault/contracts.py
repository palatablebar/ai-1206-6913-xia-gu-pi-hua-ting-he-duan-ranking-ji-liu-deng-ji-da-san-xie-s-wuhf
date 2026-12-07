"""Data contracts for river ranking policy editions and cache invalidation receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

BROADCAST_TARGETS: tuple[str, ...] = (
    "flow_safety_ranker",
    "spillway_win_rerank",
    "kayak_rank_journal",
)


@dataclass(frozen=True)
class PolicyEdition:
    """Immutable snapshot of a river ranking policy version."""

    version: int
    policy_id: str
    config_hash: str
    payload: dict[str, Any]
    operator: str
    change_note: str
    source_version: int | None
    created_at: str
    cache_epoch: int


@dataclass(frozen=True)
class InvalidationBroadcastReceipt:
    """Confirmation of cache invalidation delivered to one downstream module."""

    target_module: str
    new_policy_hash: str
    new_cache_epoch: int
    cleared_entries: int


@dataclass(frozen=True)
class PolicyTransitionResult:
    """Outcome of an optimistic policy publish or rollback operation."""

    edition: PolicyEdition
    receipts: tuple[InvalidationBroadcastReceipt, ...] = field(default_factory=tuple)
    events_recorded: int = 0
