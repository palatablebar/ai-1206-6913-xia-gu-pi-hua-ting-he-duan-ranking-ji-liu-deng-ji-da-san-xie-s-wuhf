"""Command-line interface for canyon kayak reach ranking, policy management, and evaluation."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from kayak_river_rank.http_server import create_server
from kayak_river_rank.rank_pipeline import CanyonKayakRankPipeline, resolve_project_root
from kayak_river_rank.wal_db import StalePolicyVersionError


def _run_demo(args: argparse.Namespace) -> int:
    root = resolve_project_root()
    with tempfile.TemporaryDirectory(prefix="kayak_demo_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        pipeline = CanyonKayakRankPipeline(
            db_path=tmp_path / "demo.sqlite3",
            policy_path=args.policy or (root / "configs" / "river_rank_policy.json"),
            reaches_path=args.reaches or (root / "configs" / "canyon_reaches.json"),
        )
        req = {
            "request_id": "DEMO-REQ-001",
            "paddler_id": "00108",
            "skill_grade": "Class IV",
            "launch_time": "2026-12-06T06:30:00Z",
            "top_k": 5,
            "preferred_discharge_cms": 68.0,
        }
        first = pipeline.dispatch_ranking(req)
        pub = pipeline.policy_vault.publish_policy(
            expected_version=1,
            updates={"grade_weights": {"Class III": "0.40", "Class IV": "0.35"}},
            operator="demo-dispatcher",
            change_note="prioritize mid-high canyon grades",
        )
        second = pipeline.dispatch_ranking(
            {**req, "request_id": "DEMO-REQ-002"}
        )
        rollback = pipeline.policy_vault.rollback_policy(
            expected_version=pub.edition.version,
            target_version=1,
            operator="demo-dispatcher",
            change_note="restore baseline quota weights",
        )
        export_res = pipeline.journal_service.export_atomic_json(
            output_path=tmp_path / "demo_journal.json",
            policy_hash=rollback.edition.config_hash,
            cache_epoch=rollback.edition.cache_epoch,
        )
        eval_data = json.loads((root / "sample_data" / "eval_slices_edge.json").read_text("utf-8"))
        eval_report = pipeline.eval_service.evaluate_slices(eval_data["slices"])
        output = {
            "mode": "demo",
            "initial_dispatch": first,
            "published_version": pub.edition.version,
            "post_publish_dispatch": second,
            "rolled_back_version": rollback.edition.version,
            "journal_export": asdict(export_res),
            "eval_summary": {
                "total_slices": eval_report.total_slices,
                "mean_ndcg_at_k": round(eval_report.mean_ndcg_at_k, 6),
                "total_hazard_leaks": eval_report.total_hazard_leaks,
                "status_counts": eval_report.status_counts,
            },
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def _run_degraded(args: argparse.Namespace) -> int:
    root = resolve_project_root()
    with tempfile.TemporaryDirectory(prefix="kayak_degraded_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        pipeline = CanyonKayakRankPipeline(
            db_path=tmp_path / "degraded.sqlite3",
            policy_path=args.policy or (root / "configs" / "river_rank_policy.json"),
            reaches_path=root / "sample_data" / "canyon_reaches_dirty.json",
        )
        dirty_reaches = pipeline.load_default_reaches()
        dirty_reqs = json.loads(
            (root / "sample_data" / "paddler_requests_dirty.json").read_text("utf-8")
        )["requests"]

        dispatches: list[dict[str, Any]] = []
        for req in dirty_reqs:
            dispatches.append(pipeline.dispatch_ranking(req, raw_reaches=dirty_reaches))

        # Demonstrate zero-variance Welford guard
        const_snapshot = pipeline.norm_service.fit_snapshot(
            [
                {
                    "reach_id": "0901",
                    "drop_m_per_km": 15.0,
                    "flow_velocity_mps": 3.0,
                    "discharge_cms": 50.0,
                    "water_temp_c": 12.0,
                    "eddy_density": 3.0,
                },
                {
                    "reach_id": "0902",
                    "drop_m_per_km": 15.0,
                    "flow_velocity_mps": 3.0,
                    "discharge_cms": 50.0,
                    "water_temp_c": 12.0,
                    "eddy_density": 3.0,
                },
            ]
        )
        const_norm = pipeline.norm_service.normalize_reach(
            {
                "reach_id": "0901",
                "drop_m_per_km": 15.0,
                "flow_velocity_mps": 3.0,
                "discharge_cms": 50.0,
                "water_temp_c": 12.0,
                "eddy_density": 3.0,
            },
            const_snapshot,
        )

        # Demonstrate optimistic lock rejection on stale policy version
        pipeline.policy_vault.publish_policy(
            expected_version=1,
            updates={"temperature": 1.5},
            operator="degraded-test",
            change_note="bump temperature",
        )
        stale_conflict = False
        try:
            pipeline.policy_vault.publish_policy(
                expected_version=1,
                updates={"temperature": 2.0},
                operator="stale-client",
                change_note="should collide",
            )
        except StalePolicyVersionError:
            stale_conflict = True

        eval_data = json.loads((root / "sample_data" / "eval_slices_edge.json").read_text("utf-8"))
        eval_report = pipeline.eval_service.evaluate_slices(eval_data["slices"])

        output = {
            "mode": "degraded",
            "dispatches": dispatches,
            "zero_variance_guard": asdict(const_norm),
            "stale_version_conflict_rejected": stale_conflict,
            "eval_edge_status_counts": eval_report.status_counts,
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def _run_rank(args: argparse.Namespace) -> int:
    pipeline = CanyonKayakRankPipeline(
        db_path=args.db, policy_path=args.policy, reaches_path=args.reaches
    )
    req_data = json.loads(Path(args.request_file).read_text("utf-8"))
    if "requests" in req_data and isinstance(req_data["requests"], list):
        results = [pipeline.dispatch_ranking(item) for item in req_data["requests"]]
        print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    else:
        res = pipeline.dispatch_ranking(req_data)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _run_eval(args: argparse.Namespace) -> int:
    pipeline = CanyonKayakRankPipeline(db_path=args.db, policy_path=args.policy)
    raw = json.loads(Path(args.slices_file).read_text("utf-8"))
    slices = raw["slices"] if isinstance(raw, dict) and "slices" in raw else raw
    report = pipeline.eval_service.evaluate_slices(slices)
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    return 0


def _run_export(args: argparse.Namespace) -> int:
    pipeline = CanyonKayakRankPipeline(db_path=args.db, policy_path=args.policy)
    edition = pipeline.policy_vault.get_active_policy()
    result = pipeline.journal_service.export_atomic_json(
        output_path=args.output,
        policy_hash=edition.config_hash,
        cache_epoch=edition.cache_epoch,
    )
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return 0


def _run_advisory(args: argparse.Namespace) -> int:
    pipeline = CanyonKayakRankPipeline(db_path=args.db, policy_path=args.policy, reaches_path=args.reaches)
    payload = json.loads(Path(args.advisory_file).read_text("utf-8"))
    advisories = payload.get("advisories") if isinstance(payload, dict) and "advisories" in payload else None
    results = []
    try:
        for item in (advisories if isinstance(advisories, list) else [payload]):
            results.append(pipeline.ingest_spillway_advisory(item))
    except Exception as exc:  # stale sequence / malformed advisory
        print(json.dumps({"accepted": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    pipeline = CanyonKayakRankPipeline(
        db_path=args.db, policy_path=args.policy, reaches_path=args.reaches
    )
    server = create_server(host=args.host, port=args.port, pipeline=pipeline)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kayak-river-rank",
        description="Canyon whitewater kayak reach ranking and spillway window reranking CLI",
    )
    parser.add_argument("--db", default=os.environ.get("KAYAK_DB_PATH"))
    parser.add_argument("--policy", default=os.environ.get("KAYAK_POLICY_PATH"))
    parser.add_argument("--reaches", default=os.environ.get("KAYAK_REACHES_PATH"))

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run nominal ranking, policy versioning, and export showcase")
    sub.add_parser("degraded", help="Run dirty-data, OOD, zero-variance, and stale-lock showcase")

    p_serve = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    p_serve.add_argument("--host", default=os.environ.get("KAYAK_HOST", "0.0.0.0"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("KAYAK_PORT", "8000")))

    p_rank = sub.add_parser("rank", help="Rank canyon reaches for a request JSON file")
    p_rank.add_argument("request_file")

    p_eval = sub.add_parser("eval", help="Evaluate ranking slices JSON file")
    p_eval.add_argument("slices_file")

    p_export = sub.add_parser("export", help="Atomically export hash-chained journal JSON")
    p_export.add_argument("output")

    p_advisory = sub.add_parser("advisory", help="Ingest versioned upstream dam spillway advisory JSON")
    p_advisory.add_argument("advisory_file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _run_demo(args)
    if args.command == "degraded":
        return _run_degraded(args)
    if args.command == "serve":
        return _run_serve(args)
    if args.command == "rank":
        return _run_rank(args)
    if args.command == "eval":
        return _run_eval(args)
    if args.command == "export":
        return _run_export(args)
    if args.command == "advisory":
        return _run_advisory(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
