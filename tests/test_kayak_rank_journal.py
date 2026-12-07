"""Unit tests for kayak_rank_journal module."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from kayak_river_rank.kayak_rank_journal import KayakRankJournalService
from kayak_river_rank.wal_db import RiverRankWalDB


class TestKayakRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "journal.sqlite3"
        self.db = RiverRankWalDB(self.db_path)
        self.journal = KayakRankJournalService(self.db)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_hash_chain_links_consecutive_entries(self) -> None:
        r1 = self.journal.record_decision(
            request_id="REQ-1",
            paddler_id="00101",
            policy_version=1,
            config_hash="hash_a",
            selected_ids=["0011", "0024"],
            excluded_ids=["0042"],
            ood_rejected=[],
            metrics={"quota_conserved": True},
        )
        r2 = self.journal.record_decision(
            request_id="REQ-2",
            paddler_id="00102",
            policy_version=1,
            config_hash="hash_a",
            selected_ids=["0055"],
            excluded_ids=[],
            ood_rejected=["0088"],
            metrics={"quota_conserved": True},
        )
        self.assertEqual(r1.prev_hash, "GENESIS")
        self.assertEqual(r2.prev_hash, r1.entry_hash)
        ver = self.journal.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.total_entries, 2)

    def test_tampered_entry_detected_by_verify_chain(self) -> None:
        self.journal.record_decision(
            request_id="REQ-1",
            paddler_id="00101",
            policy_version=1,
            config_hash="hash_a",
            selected_ids=["0011"],
            excluded_ids=[],
            ood_rejected=[],
            metrics={},
        )
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("UPDATE rank_journal_entries SET paddler_id = '99999' WHERE seq_id = 1;")
        conn.commit()
        conn.close()

        ver = self.journal.verify_chain()
        self.assertFalse(ver.valid)
        self.assertEqual(ver.broken_at_seq_id, 1)
        self.assertEqual(ver.failure_reason, "ENTRY_HASH_TAMPERED")

    def test_atomic_os_replace_json_export_succeeds_without_leftover_tmp(self) -> None:
        self.journal.record_decision(
            request_id="REQ-EXP",
            paddler_id="00201",
            policy_version=2,
            config_hash="hash_b",
            selected_ids=["0037", "0055"],
            excluded_ids=["0011"],
            ood_rejected=["0088"],
            metrics={"max_consecutive_streak": 1},
        )
        out_file = Path(self._tmp.name) / "nested" / "export.json"
        res = self.journal.export_atomic_json(out_file, policy_hash="hash_b", cache_epoch=2)
        self.assertTrue(out_file.is_file())
        self.assertEqual(res.entry_count, 1)
        self.assertTrue(res.chain_valid)
        self.assertGreater(res.bytes_written, 0)

        leftovers = list(out_file.parent.glob(".journal_export_*.tmp"))
        self.assertEqual(leftovers, [])
        parsed = json.loads(out_file.read_text("utf-8"))
        self.assertEqual(parsed["summary"]["total_decisions"], 1)
        self.assertEqual(parsed["entries"][0]["paddler_id"], "00201")

    def test_summary_cache_hit_and_invalidation_clear(self) -> None:
        self.journal.record_decision("REQ-1", "001", 1, "h1", ["0011"], [], [], {})
        self.journal.get_summary("h1", 1)
        self.journal.get_summary("h1", 1)
        self.assertEqual(self.journal.cache_state().hits, 1)
        self.assertEqual(self.journal.cache_state().misses, 1)

        cleared = self.journal.invalidate_policy_cache("h2", 2)
        self.assertEqual(cleared, 1)
        self.assertEqual(self.journal.cache_state().entry_count, 0)
        self.assertEqual(self.journal.cache_state().active_policy_hash, "h2")

    def test_record_decision_clears_stale_summary_cache(self) -> None:
        s1 = self.journal.get_summary("h1", 1)
        self.assertEqual(s1["total_decisions"], 0)
        self.journal.record_decision("REQ-NEW", "009", 1, "h1", ["0011"], [], [], {})
        s2 = self.journal.get_summary("h1", 1)
        self.assertEqual(s2["total_decisions"], 1)

    def test_empty_journal_chain_is_valid(self) -> None:
        ver = self.journal.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.total_entries, 0)


if __name__ == "__main__":
    unittest.main()
