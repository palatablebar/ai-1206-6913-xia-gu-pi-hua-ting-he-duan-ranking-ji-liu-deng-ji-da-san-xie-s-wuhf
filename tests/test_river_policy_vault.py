"""Unit tests for river_policy_vault module."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kayak_river_rank.flow_safety_ranker import FlowSafetyRankerService, PolicyRankWeights
from kayak_river_rank.kayak_rank_journal import KayakRankJournalService
from kayak_river_rank.river_policy_vault import RiverPolicyVaultService
from kayak_river_rank.river_policy_vault.service import PolicyValidationError
from kayak_river_rank.spillway_win_rerank import SpillwayWindowRerankService
from kayak_river_rank.wal_db import RiverRankWalDB, StalePolicyVersionError


def _default_policy() -> dict:
    return {
        "policy_id": "canyon-kayak-default-v1",
        "version": 1,
        "temperature": 1.25,
        "ood_energy_threshold": -1.45,
        "sliding_window_size": 3,
        "max_consecutive_same_grade": 1,
        "max_gauge_age_hours": 18.0,
        "gauge_half_life_hours": 6.0,
        "spillway_safety_buffer_minutes": 15,
        "grade_weights": {
            "Class II": "0.20",
            "Class III": "0.35",
            "Class IV": "0.30",
            "Class V": "0.15",
        },
    }


class TestRiverPolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = RiverRankWalDB(Path(self._tmp.name) / "vault_test.sqlite3")
        self.ranker = FlowSafetyRankerService()
        self.reranker = SpillwayWindowRerankService()
        self.journal = KayakRankJournalService(self.db)
        self.vault = RiverPolicyVaultService(
            db=self.db,
            ranker=self.ranker,
            reranker=self.reranker,
            journal=self.journal,
        )
        self.initial = self.vault.seed_policy(_default_policy())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_stale_version_rejected_under_begin_immediate_lock(self) -> None:
        pub = self.vault.publish_policy(
            expected_version=1,
            updates={"temperature": 1.5},
            operator="lead-ops",
            change_note="adjust temperature",
        )
        self.assertEqual(pub.edition.version, 2)
        with self.assertRaises(StalePolicyVersionError):
            self.vault.publish_policy(
                expected_version=1,
                updates={"temperature": 2.0},
                operator="stale-ops",
                change_note="must conflict",
            )
        self.assertEqual(self.vault.get_active_policy().version, 2)

    def test_publish_broadcasts_config_hash_invalidation_to_three_modules(self) -> None:
        w1 = PolicyRankWeights.from_policy_payload(
            self.initial.payload, self.initial.config_hash, self.initial.cache_epoch
        )
        self.ranker.score_single(
            {"reach_id": "0011", "canonical_grade": "Class III", "grade_level": 3, "discharge_cms": 58.0},
            {"l2_z_norm": 0.4},
            4,
            60.0,
            w1,
        )
        self.reranker.evaluate_reach(
            {
                "reach_id": "0011",
                "canonical_grade": "Class III",
                "grade_level": 3,
                "gauge_observed_at": "2026-12-06T05:30:00Z",
                "spillway_windows": [],
            },
            75.0,
            "2026-12-06T06:00:00Z",
            self.initial.payload,
            self.initial.config_hash,
            self.initial.cache_epoch,
        )
        self.journal.get_summary(self.initial.config_hash, self.initial.cache_epoch)

        self.assertEqual(self.ranker.cache_state().entry_count, 1)
        self.assertEqual(self.reranker.cache_state().entry_count, 1)
        self.assertEqual(self.journal.cache_state().entry_count, 1)

        res = self.vault.publish_policy(
            expected_version=1,
            updates={"spillway_safety_buffer_minutes": 25},
            operator="ops",
            change_note="extend spillway buffer",
        )
        self.assertEqual(len(res.receipts), 3)
        self.assertEqual(self.ranker.cache_state().entry_count, 0)
        self.assertEqual(self.reranker.cache_state().entry_count, 0)
        self.assertEqual(self.journal.cache_state().entry_count, 0)
        self.assertEqual(self.ranker.cache_state().active_policy_hash, res.edition.config_hash)
        self.assertEqual(self.reranker.cache_state().active_policy_hash, res.edition.config_hash)
        self.assertEqual(self.journal.cache_state().active_policy_hash, res.edition.config_hash)

    def test_rollback_restores_payload_with_monotonic_version_and_broadcast(self) -> None:
        v2 = self.vault.publish_policy(
            expected_version=1,
            updates={"grade_weights": {"Class III": "0.50", "Class IV": "0.20"}},
            operator="ops",
            change_note="shift to Class III",
        )
        rb = self.vault.rollback_policy(
            expected_version=v2.edition.version,
            target_version=1,
            operator="ops",
            change_note="revert to v1 quotas",
        )
        self.assertEqual(rb.edition.version, 3)
        self.assertEqual(rb.edition.source_version, 1)
        self.assertEqual(rb.edition.payload["grade_weights"], _default_policy()["grade_weights"])
        self.assertGreater(rb.edition.cache_epoch, v2.edition.cache_epoch)

    def test_invalid_policy_updates_rejected_before_commit(self) -> None:
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(
                expected_version=1,
                updates={"grade_weights": {"Class II": "-0.1", "Class III": "0.0"}},
            )
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(
                expected_version=1,
                updates={"temperature": 0.0},
            )
        self.assertEqual(self.vault.get_active_policy().version, 1)

    def test_invalidation_events_persisted_in_wal_db(self) -> None:
        self.vault.publish_policy(expected_version=1, updates={"max_gauge_age_hours": 12.0})
        events = self.vault.list_invalidation_events()
        self.assertEqual(len(events), 3)
        self.assertEqual(
            {ev["target_module"] for ev in events},
            {"flow_safety_ranker", "spillway_win_rerank", "kayak_rank_journal"},
        )

    def test_policy_history_tracks_all_editions_chronologically(self) -> None:
        self.vault.publish_policy(expected_version=1, updates={"temperature": 1.4})
        self.vault.publish_policy(expected_version=2, updates={"temperature": 1.6})
        history = self.vault.list_history()
        self.assertEqual([item["version"] for item in history], [1, 2, 3])
        self.assertFalse(history[0]["is_active"])
        self.assertFalse(history[1]["is_active"])
        self.assertTrue(history[2]["is_active"])


if __name__ == "__main__":
    unittest.main()
