"""End-to-end integration tests across pipeline, HTTP API, CLI, and dirty sample datasets."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from kayak_river_rank.cli import main as cli_main
from kayak_river_rank.http_server import create_server
from kayak_river_rank.rank_pipeline import CanyonKayakRankPipeline, resolve_project_root


class TestEndToEndKayakRiverRank(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.root = resolve_project_root()
        self.pipeline = CanyonKayakRankPipeline(
            db_path=self.tmp_dir / "e2e.sqlite3",
            policy_path=self.root / "configs" / "river_rank_policy.json",
            reaches_path=self.root / "configs" / "canyon_reaches.json",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_nominal_dispatch_excludes_spillway_and_prevents_grade_streak(self) -> None:
        # 2026-12-06T14:30:00+08:00 is 06:30:00Z; reach 0011 has release [13:30+08:00, 15:30+08:00) + 20m lag
        result = self.pipeline.dispatch_ranking(
            {
                "request_id": "E2E-001",
                "paddler_id": "00401",
                "skill_grade": "Class IV",
                "launch_time": "2026-12-06T14:30:00+08:00",
                "top_k": 5,
                "preferred_discharge_cms": 65.0,
            }
        )
        self.assertEqual(result["status"], "OK")
        self.assertIn("0011", result["spillway_excluded_ids"])
        self.assertIn("0042", result["rejected_for_skill"])
        self.assertTrue(result["quota_plan"]["conserved"])
        self.assertEqual(result["max_consecutive_streak"], 1)
        selected_ids = [item["reach_id"] for item in result["selected"]]
        self.assertNotIn("0011", selected_ids)
        self.assertNotIn("0042", selected_ids)

    def test_dirty_sample_data_sanitizes_sentinels_and_rejects_ood_surge(self) -> None:
        dirty_reaches = json.loads(
            (self.root / "sample_data" / "canyon_reaches_dirty.json").read_text("utf-8")
        )["reaches"]
        dirty_reqs = json.loads(
            (self.root / "sample_data" / "paddler_requests_dirty.json").read_text("utf-8")
        )["requests"]

        res0 = self.pipeline.dispatch_ranking(dirty_reqs[0], raw_reaches=dirty_reaches)
        self.assertEqual(res0["status"], "OK")
        self.assertGreater(res0["sentinel_replacements"], 0)
        self.assertIn("0088", res0["ood_rejected_ids"])
        self.assertIn("0079", res0["spillway_excluded_ids"])  # stale gauge from 2026-12-04
        selected_ids = [item["reach_id"] for item in res0["selected"]]
        self.assertNotIn("0088", selected_ids)

        res2 = self.pipeline.dispatch_ranking(dirty_reqs[2], raw_reaches=dirty_reaches)
        self.assertEqual(res2["status"], "INVALID_REQUEST")
        self.assertEqual(res2["reason"], "INVALID_SKILL_GRADE")

    def test_policy_publish_rollback_invalidates_all_caches_and_writes_hash_chain(self) -> None:
        self.pipeline.dispatch_ranking(
            {
                "request_id": "E2E-CACHE-1",
                "paddler_id": "00501",
                "skill_grade": "Class IV",
                "launch_time": "2026-12-06T06:00:00Z",
                "top_k": 4,
            }
        )
        self.assertGreater(self.pipeline.ranker_service.cache_state().entry_count, 0)
        self.assertGreater(self.pipeline.reranker_service.cache_state().entry_count, 0)

        pub = self.pipeline.policy_vault.publish_policy(
            expected_version=1,
            updates={"grade_weights": {"Class II": "0.10", "Class III": "0.50", "Class IV": "0.30", "Class V": "0.10"}},
            operator="e2e-ops",
            change_note="reweight Class III",
        )
        self.assertEqual(self.pipeline.ranker_service.cache_state().entry_count, 0)
        self.assertEqual(self.pipeline.reranker_service.cache_state().entry_count, 0)
        self.assertEqual(self.pipeline.journal_service.cache_state().entry_count, 0)
        self.assertEqual(
            self.pipeline.ranker_service.cache_state().active_policy_hash, pub.edition.config_hash
        )

        rb = self.pipeline.policy_vault.rollback_policy(
            expected_version=pub.edition.version,
            target_version=1,
            operator="e2e-ops",
            change_note="restore v1",
        )
        self.assertEqual(rb.edition.version, 3)

        export_path = self.tmp_dir / "e2e_journal.json"
        exp = self.pipeline.journal_service.export_atomic_json(
            export_path, rb.edition.config_hash, rb.edition.cache_epoch
        )
        self.assertTrue(exp.chain_valid)
        self.assertTrue(export_path.is_file())

    def test_http_server_routes_dispatch_and_optimistic_conflict(self) -> None:
        server = create_server(host="127.0.0.1", port=0, pipeline=self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["policy_version"], 1)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                routes = json.loads(resp.read().decode("utf-8"))["routes"]
                self.assertGreaterEqual(len(routes), 10)

            dispatch_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/rank/dispatch",
                data=json.dumps(
                    {
                        "request": {
                            "request_id": "HTTP-001",
                            "paddler_id": "00311",
                            "skill_grade": "Class IV",
                            "launch_time": "2026-12-06T06:00:00Z",
                            "top_k": 4,
                        }
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(dispatch_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                dispatched = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(dispatched["status"], "OK")

            stale_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/policy/publish",
                data=json.dumps({"expected_version": 999, "updates": {"temperature": 1.8}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(stale_req, timeout=3)
            self.assertEqual(ctx.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()

    def test_spillway_advisory_ingest_invalidates_and_rejects_stale_sequence(self) -> None:
        server = create_server(host="127.0.0.1", port=0, pipeline=self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            advisory = {
                "dam_id": "DAM-NU-01",
                "advisory_sequence": 2,
                "issued_at": "2026-12-06T03:00:00Z",
                "source": "nujiang-hydro-bureau",
                "windows": [
                    {
                        "window_id": "ADV-E2E-2",
                        "release_start": "2026-12-06T10:00:00Z",
                        "release_end": "2026-12-06T12:00:00Z",
                        "peak_discharge_cms": 610.0,
                    }
                ],
            }

            def post(path: str, body: dict):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    return exc.code, json.loads(exc.read().decode("utf-8"))

            status, body = post("/api/spillway/advisory", advisory)
            self.assertEqual(status, 200)
            self.assertTrue(body["accepted"])

            # Out-of-order older advisory must be refused with 409 and not overwrite.
            status, body = post("/api/spillway/advisory", {**advisory, "advisory_sequence": 1})
            self.assertEqual(status, 409)
            self.assertEqual(body["error"], "stale_spillway_advisory")

            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/spillway/advisories", timeout=3
            ) as resp:
                listing = json.loads(resp.read().decode("utf-8"))
            dams = {item["dam_id"]: item["advisory_sequence"] for item in listing["advisories"]}
            self.assertEqual(dams.get("DAM-NU-01"), 2)
            self.assertEqual(listing["cache_state"]["stale_advisory_rejections"], 1)

            # A rerank on a reach bound to that dam now resolves the advisory window.
            reach = {
                "reach_id": "0011",
                "canonical_grade": "Class III",
                "grade_level": 3,
                "gauge_observed_at": "2026-12-06T05:30:00Z",
                "spillway_dam_id": "DAM-NU-01",
                "travel_lag_minutes": 0,
                "spillway_windows": [],
            }
            status, body = post(
                "/api/rerank/spillway",
                {
                    "candidates": [{"reach": reach, "score": 80.0}],
                    "launch_time": "2026-12-06T11:00:00Z",
                },
            )
            self.assertEqual(status, 200)
            decision = body["decisions"][0]
            self.assertFalse(decision["allowed"])
            self.assertEqual(decision["tightest_window_id"], "ADV-E2E-2")
            self.assertEqual(decision["advisory_sequence"], 2)
            self.assertLess(decision["safety_margin_minutes"], 0.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_demo_and_degraded_commands_succeed(self) -> None:
        self.assertEqual(cli_main(["demo"]), 0)
        self.assertEqual(cli_main(["degraded"]), 0)

    def test_eval_edge_slices_file_runs_cleanly_with_zero_leaks(self) -> None:
        raw_slices = json.loads(
            (self.root / "sample_data" / "eval_slices_edge.json").read_text("utf-8")
        )["slices"]
        report = self.pipeline.eval_service.evaluate_slices(raw_slices)
        self.assertEqual(report.total_slices, 4)
        self.assertEqual(report.scorable_ndcg_slices, 1)
        self.assertEqual(report.total_hazard_leaks, 0)
        self.assertAlmostEqual(report.mean_ndcg_at_k, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
