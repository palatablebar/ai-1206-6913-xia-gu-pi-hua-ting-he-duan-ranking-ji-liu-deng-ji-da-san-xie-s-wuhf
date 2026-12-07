"""Data contracts for ranking decision journal records, hash-chain verification, and atomic export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class JournalRecord:
    """Immutable hash-chained ranking decision record."""

    seq_id: int
    request_id: str
    paddler_id: str
    policy_version: int
    config_hash: str
    selected_ids: tuple[str, ...]
    excluded_ids: tuple[str, ...]
    ood_rejected: tuple[str, ...]
    metrics: dict[str, Any]
    prev_hash: str
    entry_hash: str
    created_at: str


@dataclass(frozen=True)
class JournalChainVerification:
    """Result of verifying the SHA-256 hash chain over all stored journal entries."""

    valid: bool
    total_entries: int
    broken_at_seq_id: int | None = None
    failure_reason: str | None = None


@dataclass(frozen=True)
class JournalExportResult:
    """Result metadata of an atomic os.replace JSON export."""

    output_path: str
    entry_count: int
    policy_hash: str
    cache_epoch: int
    chain_valid: bool
    bytes_written: int


@dataclass(frozen=True)
class JournalCacheState:
    """Cache diagnostic state for journal summary cache invalidation."""

    active_policy_hash: str
    active_cache_epoch: int
    entry_count: int
    hits: int
    misses: int
    invalidations: int
    history: tuple[str, ...] = field(default_factory=tuple)
