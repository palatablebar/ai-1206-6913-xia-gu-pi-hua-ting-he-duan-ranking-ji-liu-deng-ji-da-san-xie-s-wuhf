"""Persistence tests for durable, monotonic spillway advisory ingestion via SQLite WAL."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kayak_river_rank.spillway_win_rerank import (
    SpillwayWindowRerankService,
    StaleSpillwayAdvisoryError,
)
from kayak_river_rank.wal_db import RiverRankWalDB


def _advisory(sequence: int, dam_id: str = "DAM-YL-04") -> dict:
    return {
        "dam_id": dam_id,
        "advisory_sequence": sequence,
        "issued_at": "2026-12-06T03:00:00Z",
        "source": "yalong-hydro-bureau",
        "windows": [
            {
                "window_id": f"ADV-{sequence}",
                "release_start": "2026-12-06T09:00:00Z",
                "release_end": "2026-12-06T10:00:00Z",
                "peak_discharge_cms": 520.0,
            }
        ],
    }


class TestSpillwayAdvisoryPersistence(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "advisory.sqlite3"
        self.db = RiverRankWalDB(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_new_service_hydrates_advisories_and_resumes_epoch(self) -> None:
        first = SpillwayWindowRerankService(db=self.db)
        first.ingest_advisory(_advisory(3))
        self.assertEqual(first.advisory_epoch, 1)

        # A brand-new service instance over the same DB must restore the advisory.
        second = SpillwayWindowRerankService(db=RiverRankWalDB(self.db_path))
        restored = second.get_advisory("DAM-YL-04")
        self.assertIsNotNone(restored)
        self.assertEqual(restored.advisory_sequence, 3)
        self.assertEqual(restored.windows[0].window_id, "ADV-3")
        self.assertEqual(second.advisory_epoch, 1)

    def test_stale_advisory_rejected_in_a_separate_process_instance(self) -> None:
        writer = SpillwayWindowRerankService(db=self.db)
        writer.ingest_advisory(_advisory(5))

        other_process = SpillwayWindowRerankService(db=RiverRankWalDB(self.db_path))
        with self.assertRaises(StaleSpillwayAdvisoryError):
            other_process.ingest_advisory(_advisory(4))
        # The stale attempt must not have mutated durable state.
        self.assertEqual(self.db.get_spillway_advisory("DAM-YL-04")["advisory_sequence"], 5)
        self.assertEqual(self.db.get_spillway_advisory_epoch(), 1)

    def test_accepted_write_bumps_durable_epoch_and_clears_cache(self) -> None:
        service = SpillwayWindowRerankService(db=self.db)
        reach = {
            "reach_id": "0042",
            "spillway_dam_id": "DAM-YL-04",
            "gauge_observed_at": "2026-12-06T05:15:00Z",
            "spillway_windows": [],
        }
        service.evaluate_reach(
            reach, 90.0, "2026-12-06T06:00:00Z", {"max_gauge_age_hours": 18.0}, "h1", 1
        )
        self.assertEqual(service.cache_state().entry_count, 1)
        result = service.ingest_advisory(_advisory(2))
        self.assertTrue(result.accepted)
        self.assertEqual(result.advisory_epoch, 1)
        self.assertEqual(result.cleared_cache_entries, 1)
        self.assertEqual(service.cache_state().entry_count, 0)

        # Newer sequence accepted and durable epoch advances again.
        result = service.ingest_advisory(_advisory(7))
        self.assertEqual(result.advisory_sequence, 7)
        self.assertEqual(result.advisory_epoch, 2)
        self.assertEqual(self.db.get_spillway_advisory_epoch(), 2)

    def test_in_memory_mode_still_enforces_monotonic_ordering(self) -> None:
        service = SpillwayWindowRerankService()  # no DB attached
        service.ingest_advisory(_advisory(2))
        with self.assertRaises(StaleSpillwayAdvisoryError):
            service.ingest_advisory(_advisory(1))
        self.assertEqual(service.get_advisory("DAM-YL-04").advisory_sequence, 2)


if __name__ == "__main__":
    unittest.main()
