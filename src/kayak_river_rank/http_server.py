"""Standard-library ThreadingHTTPServer JSON API for canyon river kayak ranking."""

from __future__ import annotations

import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from kayak_river_rank.flow_safety_ranker import BatchRankRequestItem, PolicyRankWeights
from kayak_river_rank.grade_div_mixer import GradeDiversityMixerService, RankedGradeCandidate
from kayak_river_rank.rank_pipeline import CanyonKayakRankPipeline
from kayak_river_rank.river_policy_vault.service import PolicyValidationError
from kayak_river_rank.spillway_win_rerank import StaleSpillwayAdvisoryError
from kayak_river_rank.wal_db import PolicyNotFoundError, StalePolicyVersionError

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Liveness and cache epoch diagnostics"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP JSON routes"},
    {"method": "GET", "path": "/api/policy", "description": "Active policy edition and history"},
    {"method": "POST", "path": "/api/policy/publish", "description": "Optimistic policy publish"},
    {"method": "POST", "path": "/api/policy/rollback", "description": "Optimistic policy rollback"},
    {"method": "POST", "path": "/api/prep/clean", "description": "Clean paddler request and reaches"},
    {"method": "POST", "path": "/api/norm/welford", "description": "Single-pass Welford normalization"},
    {"method": "POST", "path": "/api/rank/safety", "description": "Flow safety & Helmholtz OOD scoring"},
    {"method": "POST", "path": "/api/rerank/spillway", "description": "Spillway half-open window rerank"},
    {"method": "POST", "path": "/api/spillway/advisory", "description": "Ingest versioned upstream dam spillway advisory"},
    {"method": "GET", "path": "/api/spillway/advisories", "description": "List active dam spillway advisories"},
    {"method": "POST", "path": "/api/mix/diversity", "description": "Decimal quota & rapid diversity mix"},
    {"method": "POST", "path": "/api/rank/dispatch", "description": "Full end-to-end canyon reach dispatch"},
    {"method": "POST", "path": "/api/journal/export", "description": "Atomic JSON export of decision journal"},
    {"method": "POST", "path": "/api/eval/run", "description": "Offline NDCG@K and safety slice eval"},
)


class KayakRankHttpHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler backed by CanyonKayakRankPipeline."""

    pipeline: CanyonKayakRankPipeline

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, self.pipeline.health_summary())
            elif path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_MANIFEST)})
            elif path == "/api/policy":
                edition = self.pipeline.policy_vault.get_active_policy()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "active": asdict(edition),
                        "history": self.pipeline.policy_vault.list_history(),
                        "invalidation_events": self.pipeline.policy_vault.list_invalidation_events(),
                    },
                )
            elif path == "/api/spillway/advisories":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "advisories": self.pipeline.active_spillway_advisories(),
                        "cache_state": asdict(self.pipeline.reranker_service.cache_state()),
                    },
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
            if path == "/api/policy/publish":
                res = self.pipeline.policy_vault.publish_policy(
                    expected_version=int(body["expected_version"]),
                    updates=dict(body.get("updates") or {}),
                    operator=str(body.get("operator") or "api-user"),
                    change_note=str(body.get("change_note") or "api publish"),
                )
                self._send_json(HTTPStatus.OK, asdict(res))
            elif path == "/api/policy/rollback":
                res = self.pipeline.policy_vault.rollback_policy(
                    expected_version=int(body["expected_version"]),
                    target_version=int(body["target_version"]),
                    operator=str(body.get("operator") or "api-user"),
                    change_note=str(body.get("change_note") or "api rollback"),
                )
                self._send_json(HTTPStatus.OK, asdict(res))
            elif path == "/api/prep/clean":
                prep = self.pipeline.prep_service.prepare_batch(
                    dict(body.get("request") or {}),
                    list(body.get("reaches") or []),
                )
                self._send_json(HTTPStatus.OK, asdict(prep))
            elif path == "/api/norm/welford":
                reaches = list(body.get("reaches") or [])
                snapshot = self.pipeline.norm_service.fit_snapshot(reaches)
                normalized = self.pipeline.norm_service.normalize_batch(reaches, snapshot)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "snapshot": snapshot.to_dict(),
                        "normalized": [asdict(n) for n in normalized],
                    },
                )
            elif path == "/api/rank/safety":
                edition = self.pipeline.policy_vault.get_active_policy()
                prep = self.pipeline.prep_service.prepare_batch(
                    dict(body.get("request") or {}),
                    list(body.get("reaches") or self.pipeline.load_default_reaches()),
                )
                snap = self.pipeline.norm_service.load_snapshot(
                    edition.payload.get("baseline_feature_stats") or {}
                )
                weights = PolicyRankWeights.from_policy_payload(
                    edition.payload, edition.config_hash, edition.cache_epoch
                )
                items = [
                    BatchRankRequestItem(
                        reach=c,
                        normalized=self.pipeline.norm_service.normalize_reach(c, snap),
                        paddler_skill_level=prep.request.skill_level,
                        preferred_discharge_cms=prep.request.preferred_discharge_cms,
                        valid_mask=True,
                    )
                    for c in prep.compatible_candidates
                ]
                out = self.pipeline.ranker_service.score_batch(items, weights)
                self._send_json(HTTPStatus.OK, asdict(out))
            elif path == "/api/rerank/spillway":
                edition = self.pipeline.policy_vault.get_active_policy()
                cands = [
                    (item["reach"], float(item.get("score", 50.0)))
                    for item in (body.get("candidates") or [])
                ]
                out = self.pipeline.reranker_service.rerank_candidates(
                    candidates=cands,
                    launch_time=str(body.get("launch_time") or ""),
                    policy_payload=edition.payload,
                    policy_hash=edition.config_hash,
                    cache_epoch=edition.cache_epoch,
                    trip_duration_minutes=int(body.get("trip_duration_minutes") or 0),
                )
                self._send_json(HTTPStatus.OK, asdict(out))
            elif path == "/api/spillway/advisory":
                result = self.pipeline.ingest_spillway_advisory(body)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/mix/diversity":
                edition = self.pipeline.policy_vault.get_active_policy()
                cands = [
                    RankedGradeCandidate(
                        reach_id=str(c["reach_id"]),
                        river_name=str(c.get("river_name", c["reach_id"])),
                        canonical_grade=str(c["canonical_grade"]),
                        grade_level=int(c.get("grade_level", 3)),
                        score=float(c["score"]),
                    )
                    for c in (body.get("candidates") or [])
                ]
                mixer = GradeDiversityMixerService(
                    window_size=int(edition.payload.get("sliding_window_size", 3)),
                    max_consecutive_same_grade=int(
                        edition.payload.get("max_consecutive_same_grade", 1)
                    ),
                )
                out = mixer.mix(
                    candidates=cands,
                    top_k=int(body.get("top_k") or 5),
                    grade_weights=body.get("grade_weights")
                    or edition.payload.get("grade_weights")
                    or {},
                    min_floors=body.get("grade_min_floors")
                    or edition.payload.get("grade_min_floors")
                    or {},
                )
                self._send_json(HTTPStatus.OK, asdict(out))
            elif path == "/api/rank/dispatch":
                out = self.pipeline.dispatch_ranking(
                    raw_request=dict(body.get("request") or {}),
                    raw_reaches=body.get("reaches"),
                    trip_duration_minutes=int(body.get("trip_duration_minutes") or 0),
                    apply_travel_lag=bool(body.get("apply_travel_lag", True)),
                    record_journal=bool(body.get("record_journal", True)),
                )
                self._send_json(HTTPStatus.OK, out)
            elif path == "/api/journal/export":
                edition = self.pipeline.policy_vault.get_active_policy()
                out_path = str(body.get("output_path") or "/tmp/kayak_journal_export.json")
                res = self.pipeline.journal_service.export_atomic_json(
                    output_path=out_path,
                    policy_hash=edition.config_hash,
                    cache_epoch=edition.cache_epoch,
                )
                self._send_json(HTTPStatus.OK, asdict(res))
            elif path == "/api/eval/run":
                report = self.pipeline.eval_service.evaluate_slices(body.get("slices") or [])
                self._send_json(HTTPStatus.OK, asdict(report))
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path})
        except StalePolicyVersionError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "stale_policy_version", "detail": str(exc)})
        except StaleSpillwayAdvisoryError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "stale_spillway_advisory", "detail": str(exc)})
        except PolicyNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "policy_not_found", "detail": str(exc)})
        except (PolicyValidationError, KeyError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    pipeline: CanyonKayakRankPipeline | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the canyon ranking pipeline."""
    active_pipeline = pipeline or CanyonKayakRankPipeline()

    class BoundHandler(KayakRankHttpHandler):
        pass

    BoundHandler.pipeline = active_pipeline
    return ThreadingHTTPServer((host, port), BoundHandler)
