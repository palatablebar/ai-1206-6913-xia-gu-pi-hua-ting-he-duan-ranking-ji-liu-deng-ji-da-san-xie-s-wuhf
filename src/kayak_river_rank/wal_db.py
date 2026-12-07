"""SQLite WAL storage layer with optimistic policy versioning and hash-chained audit journal."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class StalePolicyVersionError(RuntimeError):
    """Raised when a policy update or rollback collides with a newer active version."""


class PolicyNotFoundError(KeyError):
    """Raised when a requested policy version does not exist in storage."""


def compute_canonical_hash(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest over sorted JSON payload."""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class RiverRankWalDB:
    """Thread-safe SQLite WAL database manager for policy editions and ranking journals."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def immediate_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire an exclusive SQLite write lock via BEGIN IMMEDIATE."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.immediate_tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_editions (
                    version INTEGER PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    change_note TEXT NOT NULL,
                    source_version INTEGER,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_invalidation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    cache_epoch INTEGER NOT NULL,
                    target_module TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rank_journal_entries (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    paddler_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    selected_ids_json TEXT NOT NULL,
                    excluded_ids_json TEXT NOT NULL,
                    ood_rejected_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_meta (
                    meta_key TEXT PRIMARY KEY,
                    meta_value TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spillway_advisories (
                    dam_id TEXT PRIMARY KEY,
                    advisory_sequence INTEGER NOT NULL,
                    issued_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    windows_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            row = conn.execute(
                "SELECT meta_value FROM runtime_meta WHERE meta_key = 'cache_epoch';"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO runtime_meta (meta_key, meta_value) VALUES ('cache_epoch', '1');"
                )
            row = conn.execute(
                "SELECT meta_value FROM runtime_meta WHERE meta_key = 'spillway_advisory_epoch';"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO runtime_meta (meta_key, meta_value) "
                    "VALUES ('spillway_advisory_epoch', '0');"
                )

    def get_cache_epoch(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT meta_value FROM runtime_meta WHERE meta_key = 'cache_epoch';"
                ).fetchone()
                return int(row["meta_value"]) if row else 1
            finally:
                conn.close()

    def seed_policy_if_empty(self, payload: dict[str, Any], operator: str = "bootstrap") -> dict[str, Any]:
        with self.immediate_tx() as conn:
            existing = conn.execute(
                "SELECT version, policy_id, config_hash, payload_json, operator, change_note, source_version, created_at "
                "FROM policy_editions WHERE is_active = 1 LIMIT 1;"
            ).fetchone()
            if existing is not None:
                return self._row_to_policy(existing, self._read_epoch_in_tx(conn))
            version = int(payload.get("version", 1))
            policy_id = str(payload.get("policy_id", "canyon-kayak-default-v1"))
            clean_payload = dict(payload)
            clean_payload["version"] = version
            config_hash = compute_canonical_hash(clean_payload)
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO policy_editions
                (version, policy_id, config_hash, payload_json, operator, change_note, source_version, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, 1);
                """,
                (
                    version,
                    policy_id,
                    config_hash,
                    json.dumps(clean_payload, sort_keys=True, ensure_ascii=False),
                    operator,
                    "initial policy seed",
                    now,
                ),
            )
            epoch = self._read_epoch_in_tx(conn)
            return {
                "version": version,
                "policy_id": policy_id,
                "config_hash": config_hash,
                "payload": clean_payload,
                "operator": operator,
                "change_note": "initial policy seed",
                "source_version": None,
                "created_at": now,
                "cache_epoch": epoch,
            }

    def _read_epoch_in_tx(self, conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT meta_value FROM runtime_meta WHERE meta_key = 'cache_epoch';"
        ).fetchone()
        return int(row["meta_value"]) if row else 1

    def _bump_epoch_in_tx(self, conn: sqlite3.Connection) -> int:
        next_epoch = self._read_epoch_in_tx(conn) + 1
        conn.execute(
            "INSERT OR REPLACE INTO runtime_meta (meta_key, meta_value) VALUES ('cache_epoch', ?);",
            (str(next_epoch),),
        )
        return next_epoch

    @staticmethod
    def _row_to_policy(row: sqlite3.Row, cache_epoch: int) -> dict[str, Any]:
        return {
            "version": int(row["version"]),
            "policy_id": str(row["policy_id"]),
            "config_hash": str(row["config_hash"]),
            "payload": json.loads(row["payload_json"]),
            "operator": str(row["operator"]),
            "change_note": str(row["change_note"]),
            "source_version": int(row["source_version"]) if row["source_version"] is not None else None,
            "created_at": str(row["created_at"]),
            "cache_epoch": cache_epoch,
        }

    def get_active_policy(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT version, policy_id, config_hash, payload_json, operator, change_note, source_version, created_at "
                    "FROM policy_editions WHERE is_active = 1 LIMIT 1;"
                ).fetchone()
                if row is None:
                    raise PolicyNotFoundError("no active policy edition stored")
                epoch = self._read_epoch_in_tx(conn)
                return self._row_to_policy(row, epoch)
            finally:
                conn.close()

    def list_policy_history(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT version, policy_id, config_hash, payload_json, operator, change_note, source_version, created_at, is_active "
                    "FROM policy_editions ORDER BY version ASC;"
                ).fetchall()
                epoch = self._read_epoch_in_tx(conn)
                history = []
                for row in rows:
                    item = self._row_to_policy(row, epoch)
                    item["is_active"] = bool(row["is_active"])
                    history.append(item)
                return history
            finally:
                conn.close()

    def publish_policy_optimistic(
        self,
        expected_version: int,
        new_payload: dict[str, Any],
        operator: str,
        change_note: str,
        targets: tuple[str, ...],
    ) -> dict[str, Any]:
        with self.immediate_tx() as conn:
            active = conn.execute(
                "SELECT version, policy_id FROM policy_editions WHERE is_active = 1 LIMIT 1;"
            ).fetchone()
            if active is None:
                raise PolicyNotFoundError("no active policy found for optimistic publish")
            current_version = int(active["version"])
            if current_version != int(expected_version):
                raise StalePolicyVersionError(
                    f"expected version {expected_version}, active version is {current_version}"
                )
            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_v FROM policy_editions;").fetchone()
            next_version = int(max_row["max_v"]) + 1
            merged = dict(new_payload)
            merged["version"] = next_version
            policy_id = str(merged.get("policy_id", active["policy_id"]))
            merged["policy_id"] = policy_id
            config_hash = compute_canonical_hash(merged)
            now = utc_now_iso()
            conn.execute("UPDATE policy_editions SET is_active = 0 WHERE is_active = 1;")
            conn.execute(
                """
                INSERT INTO policy_editions
                (version, policy_id, config_hash, payload_json, operator, change_note, source_version, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, 1);
                """,
                (
                    next_version,
                    policy_id,
                    config_hash,
                    json.dumps(merged, sort_keys=True, ensure_ascii=False),
                    operator,
                    change_note,
                    now,
                ),
            )
            epoch = self._bump_epoch_in_tx(conn)
            for mod_name in targets:
                conn.execute(
                    """
                    INSERT INTO policy_invalidation_events
                    (version, config_hash, cache_epoch, target_module, recorded_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (next_version, config_hash, epoch, mod_name, now),
                )
            return {
                "version": next_version,
                "policy_id": policy_id,
                "config_hash": config_hash,
                "payload": merged,
                "operator": operator,
                "change_note": change_note,
                "source_version": None,
                "created_at": now,
                "cache_epoch": epoch,
            }

    def rollback_policy_optimistic(
        self,
        expected_version: int,
        target_version: int,
        operator: str,
        change_note: str,
        targets: tuple[str, ...],
    ) -> dict[str, Any]:
        with self.immediate_tx() as conn:
            active = conn.execute(
                "SELECT version FROM policy_editions WHERE is_active = 1 LIMIT 1;"
            ).fetchone()
            if active is None:
                raise PolicyNotFoundError("no active policy found for rollback")
            current_version = int(active["version"])
            if current_version != int(expected_version):
                raise StalePolicyVersionError(
                    f"expected version {expected_version}, active version is {current_version}"
                )
            target = conn.execute(
                "SELECT version, policy_id, payload_json FROM policy_editions WHERE version = ?;",
                (int(target_version),),
            ).fetchone()
            if target is None:
                raise PolicyNotFoundError(f"target version {target_version} does not exist")
            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_v FROM policy_editions;").fetchone()
            next_version = int(max_row["max_v"]) + 1
            restored = json.loads(target["payload_json"])
            restored["version"] = next_version
            policy_id = str(target["policy_id"])
            config_hash = compute_canonical_hash(restored)
            now = utc_now_iso()
            conn.execute("UPDATE policy_editions SET is_active = 0 WHERE is_active = 1;")
            conn.execute(
                """
                INSERT INTO policy_editions
                (version, policy_id, config_hash, payload_json, operator, change_note, source_version, created_at, is_active)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1);
                """,
                (
                    next_version,
                    policy_id,
                    config_hash,
                    json.dumps(restored, sort_keys=True, ensure_ascii=False),
                    operator,
                    change_note,
                    int(target_version),
                    now,
                ),
            )
            epoch = self._bump_epoch_in_tx(conn)
            for mod_name in targets:
                conn.execute(
                    """
                    INSERT INTO policy_invalidation_events
                    (version, config_hash, cache_epoch, target_module, recorded_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (next_version, config_hash, epoch, mod_name, now),
                )
            return {
                "version": next_version,
                "policy_id": policy_id,
                "config_hash": config_hash,
                "payload": restored,
                "operator": operator,
                "change_note": change_note,
                "source_version": int(target_version),
                "created_at": now,
                "cache_epoch": epoch,
            }

    def list_invalidation_events(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT event_id, version, config_hash, cache_epoch, target_module, recorded_at "
                    "FROM policy_invalidation_events ORDER BY event_id ASC;"
                ).fetchall()
                return [dict(row) for row in rows]
            finally:
                conn.close()

    # ----------------------------------------------------- spillway advisories

    def get_spillway_advisory(self, dam_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT dam_id, advisory_sequence, issued_at, source, windows_json "
                    "FROM spillway_advisories WHERE dam_id = ?;",
                    (str(dam_id),),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "dam_id": str(row["dam_id"]),
                    "advisory_sequence": int(row["advisory_sequence"]),
                    "issued_at": str(row["issued_at"]),
                    "source": str(row["source"]),
                    "windows": json.loads(row["windows_json"]),
                }
            finally:
                conn.close()

    def list_spillway_advisories(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT dam_id, advisory_sequence, issued_at, source, windows_json "
                    "FROM spillway_advisories ORDER BY dam_id ASC;"
                ).fetchall()
                return [
                    {
                        "dam_id": str(row["dam_id"]),
                        "advisory_sequence": int(row["advisory_sequence"]),
                        "issued_at": str(row["issued_at"]),
                        "source": str(row["source"]),
                        "windows": json.loads(row["windows_json"]),
                    }
                    for row in rows
                ]
            finally:
                conn.close()

    def get_spillway_advisory_epoch(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT meta_value FROM runtime_meta WHERE meta_key = 'spillway_advisory_epoch';"
                ).fetchone()
                return int(row["meta_value"]) if row else 0
            finally:
                conn.close()

    def upsert_spillway_advisory(
        self,
        dam_id: str,
        advisory_sequence: int,
        issued_at: str,
        source: str,
        windows: list[dict[str, Any]],
        allow_same_sequence: bool,
    ) -> dict[str, Any]:
        """Persist a dam advisory under BEGIN IMMEDIATE, enforcing monotonic sequence order.

        Raises ``StalePolicyVersionError`` when an out-of-order or duplicate (without
        explicit override) advisory attempts to supersede the stored edition. The
        advisory epoch is bumped only on an actual accepted write.
        """
        with self.immediate_tx() as conn:
            row = conn.execute(
                "SELECT advisory_sequence FROM spillway_advisories WHERE dam_id = ?;",
                (str(dam_id),),
            ).fetchone()
            current_seq = int(row["advisory_sequence"]) if row is not None else None
            if current_seq is not None:
                if advisory_sequence < current_seq:
                    raise StalePolicyVersionError(
                        f"out-of-order advisory for dam {dam_id}: seq {advisory_sequence} "
                        f"< active {current_seq}"
                    )
                if advisory_sequence == current_seq and not allow_same_sequence:
                    raise StalePolicyVersionError(
                        f"duplicate advisory sequence {advisory_sequence} for dam {dam_id}"
                    )
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO spillway_advisories
                (dam_id, advisory_sequence, issued_at, source, windows_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dam_id) DO UPDATE SET
                    advisory_sequence = excluded.advisory_sequence,
                    issued_at = excluded.issued_at,
                    source = excluded.source,
                    windows_json = excluded.windows_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    str(dam_id),
                    int(advisory_sequence),
                    str(issued_at),
                    str(source),
                    json.dumps(windows, ensure_ascii=False, sort_keys=True),
                    now,
                ),
            )
            epoch_row = conn.execute(
                "SELECT meta_value FROM runtime_meta WHERE meta_key = 'spillway_advisory_epoch';"
            ).fetchone()
            next_epoch = (int(epoch_row["meta_value"]) if epoch_row else 0) + 1
            conn.execute(
                "INSERT OR REPLACE INTO runtime_meta (meta_key, meta_value) "
                "VALUES ('spillway_advisory_epoch', ?);",
                (str(next_epoch),),
            )
            return {
                "dam_id": str(dam_id),
                "advisory_sequence": int(advisory_sequence),
                "advisory_epoch": next_epoch,
                "window_count": len(windows),
            }

    def append_journal_entry(
        self,
        request_id: str,
        paddler_id: str,
        policy_version: int,
        config_hash: str,
        selected_ids: list[str],
        excluded_ids: list[str],
        ood_rejected: list[str],
        metrics: dict[str, Any],
    ) -> dict[str, Any]:
        with self.immediate_tx() as conn:
            last = conn.execute(
                "SELECT entry_hash FROM rank_journal_entries ORDER BY seq_id DESC LIMIT 1;"
            ).fetchone()
            prev_hash = str(last["entry_hash"]) if last else "GENESIS"
            created_at = utc_now_iso()
            body = {
                "request_id": request_id,
                "paddler_id": paddler_id,
                "policy_version": int(policy_version),
                "config_hash": config_hash,
                "selected_ids": selected_ids,
                "excluded_ids": excluded_ids,
                "ood_rejected": ood_rejected,
                "metrics": metrics,
                "prev_hash": prev_hash,
                "created_at": created_at,
            }
            entry_hash = compute_canonical_hash(body)
            cursor = conn.execute(
                """
                INSERT INTO rank_journal_entries
                (request_id, paddler_id, policy_version, config_hash, selected_ids_json,
                 excluded_ids_json, ood_rejected_json, metrics_json, prev_hash, entry_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    request_id,
                    paddler_id,
                    int(policy_version),
                    config_hash,
                    json.dumps(selected_ids, ensure_ascii=False),
                    json.dumps(excluded_ids, ensure_ascii=False),
                    json.dumps(ood_rejected, ensure_ascii=False),
                    json.dumps(metrics, sort_keys=True, ensure_ascii=False),
                    prev_hash,
                    entry_hash,
                    created_at,
                ),
            )
            return {
                "seq_id": int(cursor.lastrowid),
                "request_id": request_id,
                "paddler_id": paddler_id,
                "policy_version": int(policy_version),
                "config_hash": config_hash,
                "selected_ids": selected_ids,
                "excluded_ids": excluded_ids,
                "ood_rejected": ood_rejected,
                "metrics": metrics,
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
                "created_at": created_at,
            }

    def fetch_journal_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT seq_id, request_id, paddler_id, policy_version, config_hash, "
                    "selected_ids_json, excluded_ids_json, ood_rejected_json, metrics_json, "
                    "prev_hash, entry_hash, created_at "
                    "FROM rank_journal_entries ORDER BY seq_id ASC;"
                ).fetchall()
                entries = []
                for row in rows:
                    entries.append(
                        {
                            "seq_id": int(row["seq_id"]),
                            "request_id": str(row["request_id"]),
                            "paddler_id": str(row["paddler_id"]),
                            "policy_version": int(row["policy_version"]),
                            "config_hash": str(row["config_hash"]),
                            "selected_ids": json.loads(row["selected_ids_json"]),
                            "excluded_ids": json.loads(row["excluded_ids_json"]),
                            "ood_rejected": json.loads(row["ood_rejected_json"]),
                            "metrics": json.loads(row["metrics_json"]),
                            "prev_hash": str(row["prev_hash"]),
                            "entry_hash": str(row["entry_hash"]),
                            "created_at": str(row["created_at"]),
                        }
                    )
                return entries
            finally:
                conn.close()
