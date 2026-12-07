"""Hash-chained ranking audit ledger and atomic os.replace JSON exporter."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from kayak_river_rank.wal_db import RiverRankWalDB, compute_canonical_hash

from .contracts import (
    JournalCacheState,
    JournalChainVerification,
    JournalExportResult,
    JournalRecord,
)


class KayakRankJournalService:
    """Records ranking decisions with SHA-256 chain integrity and policy-keyed summary cache."""

    def __init__(self, db: RiverRankWalDB) -> None:
        self.db = db
        self._lock = threading.RLock()
        self._summary_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._active_policy_hash: str = ""
        self._active_cache_epoch: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._invalidations: int = 0
        self._invalidation_log: list[str] = []

    def invalidate_policy_cache(self, new_policy_hash: str, new_epoch: int) -> int:
        """Invalidate cached journal summaries on policy version or rollback broadcast."""
        with self._lock:
            cleared = len(self._summary_cache)
            self._summary_cache.clear()
            self._active_policy_hash = str(new_policy_hash)
            self._active_cache_epoch = int(new_epoch)
            self._invalidations += 1
            self._invalidation_log.append(f"epoch={new_epoch}:hash={new_policy_hash[:12]}:cleared={cleared}")
            return cleared

    def cache_state(self) -> JournalCacheState:
        with self._lock:
            return JournalCacheState(
                active_policy_hash=self._active_policy_hash,
                active_cache_epoch=self._active_cache_epoch,
                entry_count=len(self._summary_cache),
                hits=self._hits,
                misses=self._misses,
                invalidations=self._invalidations,
                history=tuple(self._invalidation_log[-10:]),
            )

    def record_decision(
        self,
        request_id: str,
        paddler_id: str,
        policy_version: int,
        config_hash: str,
        selected_ids: list[str],
        excluded_ids: list[str],
        ood_rejected: list[str],
        metrics: dict[str, Any],
    ) -> JournalRecord:
        """Persist one ranking decision and invalidate stale cached summaries."""
        raw = self.db.append_journal_entry(
            request_id=request_id,
            paddler_id=paddler_id,
            policy_version=policy_version,
            config_hash=config_hash,
            selected_ids=list(selected_ids),
            excluded_ids=list(excluded_ids),
            ood_rejected=list(ood_rejected),
            metrics=dict(metrics),
        )
        with self._lock:
            self._summary_cache.clear()
        return JournalRecord(
            seq_id=raw["seq_id"],
            request_id=raw["request_id"],
            paddler_id=raw["paddler_id"],
            policy_version=raw["policy_version"],
            config_hash=raw["config_hash"],
            selected_ids=tuple(raw["selected_ids"]),
            excluded_ids=tuple(raw["excluded_ids"]),
            ood_rejected=tuple(raw["ood_rejected"]),
            metrics=raw["metrics"],
            prev_hash=raw["prev_hash"],
            entry_hash=raw["entry_hash"],
            created_at=raw["created_at"],
        )

    def list_records(self) -> tuple[JournalRecord, ...]:
        rows = self.db.fetch_journal_entries()
        return tuple(
            JournalRecord(
                seq_id=r["seq_id"],
                request_id=r["request_id"],
                paddler_id=r["paddler_id"],
                policy_version=r["policy_version"],
                config_hash=r["config_hash"],
                selected_ids=tuple(r["selected_ids"]),
                excluded_ids=tuple(r["excluded_ids"]),
                ood_rejected=tuple(r["ood_rejected"]),
                metrics=r["metrics"],
                prev_hash=r["prev_hash"],
                entry_hash=r["entry_hash"],
                created_at=r["created_at"],
            )
            for r in rows
        )

    def verify_chain(self) -> JournalChainVerification:
        """Recompute every SHA-256 entry hash and validate prev_hash linkage."""
        rows = self.db.fetch_journal_entries()
        expected_prev = "GENESIS"
        for row in rows:
            if row["prev_hash"] != expected_prev:
                return JournalChainVerification(
                    valid=False,
                    total_entries=len(rows),
                    broken_at_seq_id=row["seq_id"],
                    failure_reason="PREV_HASH_MISMATCH",
                )
            body = {
                "request_id": row["request_id"],
                "paddler_id": row["paddler_id"],
                "policy_version": int(row["policy_version"]),
                "config_hash": row["config_hash"],
                "selected_ids": row["selected_ids"],
                "excluded_ids": row["excluded_ids"],
                "ood_rejected": row["ood_rejected"],
                "metrics": row["metrics"],
                "prev_hash": row["prev_hash"],
                "created_at": row["created_at"],
            }
            recomputed = compute_canonical_hash(body)
            if recomputed != row["entry_hash"]:
                return JournalChainVerification(
                    valid=False,
                    total_entries=len(rows),
                    broken_at_seq_id=row["seq_id"],
                    failure_reason="ENTRY_HASH_TAMPERED",
                )
            expected_prev = row["entry_hash"]
        return JournalChainVerification(valid=True, total_entries=len(rows))

    def get_summary(self, policy_hash: str, cache_epoch: int) -> dict[str, Any]:
        """Compute or return cached journal summary keyed by (policy_hash, cache_epoch)."""
        key = (str(policy_hash), int(cache_epoch))
        with self._lock:
            if self._active_policy_hash and self._active_policy_hash != policy_hash:
                self._summary_cache.clear()
                self._active_policy_hash = policy_hash
                self._active_cache_epoch = int(cache_epoch)
            cached = self._summary_cache.get(key)
            if cached is not None:
                self._hits += 1
                return dict(cached)
            self._misses += 1

        records = self.list_records()
        total_selected = sum(len(r.selected_ids) for r in records)
        total_excluded = sum(len(r.excluded_ids) for r in records)
        total_ood = sum(len(r.ood_rejected) for r in records)
        summary = {
            "policy_hash": policy_hash,
            "cache_epoch": int(cache_epoch),
            "total_decisions": len(records),
            "total_selected": total_selected,
            "total_excluded": total_excluded,
            "total_ood_rejected": total_ood,
            "latest_hash": records[-1].entry_hash if records else "GENESIS",
        }
        with self._lock:
            if not self._active_policy_hash:
                self._active_policy_hash = policy_hash
                self._active_cache_epoch = int(cache_epoch)
            self._summary_cache[key] = dict(summary)
        return summary

    def export_atomic_json(
        self,
        output_path: str | Path,
        policy_hash: str,
        cache_epoch: int,
    ) -> JournalExportResult:
        """Atomically export hash-chained journal records to JSON via temp file + fsync + os.replace."""
        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        records = self.list_records()
        verification = self.verify_chain()
        summary = self.get_summary(policy_hash=policy_hash, cache_epoch=cache_epoch)

        payload = {
            "summary": summary,
            "chain_verification": {
                "valid": verification.valid,
                "total_entries": verification.total_entries,
                "broken_at_seq_id": verification.broken_at_seq_id,
                "failure_reason": verification.failure_reason,
            },
            "entries": [
                {
                    "seq_id": r.seq_id,
                    "request_id": r.request_id,
                    "paddler_id": r.paddler_id,
                    "policy_version": r.policy_version,
                    "config_hash": r.config_hash,
                    "selected_ids": list(r.selected_ids),
                    "excluded_ids": list(r.excluded_ids),
                    "ood_rejected": list(r.ood_rejected),
                    "metrics": r.metrics,
                    "prev_hash": r.prev_hash,
                    "entry_hash": r.entry_hash,
                    "created_at": r.created_at,
                }
                for r in records
            ],
        }
        encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(
            prefix=".journal_export_", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return JournalExportResult(
            output_path=str(target),
            entry_count=len(records),
            policy_hash=policy_hash,
            cache_epoch=int(cache_epoch),
            chain_valid=verification.valid,
            bytes_written=len(encoded),
        )
