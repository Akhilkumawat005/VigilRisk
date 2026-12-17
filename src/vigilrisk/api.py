"""Hardened FastAPI server exposing VigilRisk pipeline, triage, and static workbench UI."""

from __future__ import annotations

import gc
import logging
import re
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from vigilrisk.briefing import RiskBriefOutput, generate_risk_brief
from vigilrisk.config import PROJECT_ROOT, Settings, get_settings
from vigilrisk.datasets import DatasetProfile, ScenarioName, parse_uploaded_records
from vigilrisk.pipeline import execute_pipeline, export_run_markdown
from vigilrisk.storage import OperationalStore

logger = logging.getLogger(__name__)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


class ExecutePipelineRequest(BaseModel):
    """Validated parameters for triggering a new benchmark pipeline run."""

    profile: DatasetProfile = "ops_telemetry"
    scenario: ScenarioName = "drift_and_burst"
    n_rows: int = Field(default=3600, ge=120, le=100_000)
    target_alpha: float = Field(default=0.10, ge=0.02, le=0.35)
    seed: int = Field(default=42, ge=0, le=999_999)


class DispositionRequest(BaseModel):
    """Validated analyst feedback submission for closed-loop calibration."""

    disposition_label: Literal["confirmed_anomaly", "false_positive", "benign_drift"]
    note: str = Field(default="", max_length=500)


class _RateLimiter:
    """Simple per-IP sliding-window limiter for compute-heavy endpoints."""

    def __init__(self, max_calls: int = 40, window_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        bucket = self._hits[client_key]
        while bucket and (now - bucket[0]) > self.window_seconds:
            bucket.popleft()
        if len(bucket) >= self.max_calls:
            return False
        bucket.append(now)
        return True


def _ensure_seed_runs(store: OperationalStore, settings: Settings) -> None:
    if store.list_runs(limit=1):
        return
    seed_rows = settings.vigilrisk_seed_rows
    execute_pipeline(
        store=store,
        settings=settings,
        profile="ops_telemetry",
        scenario="drift_and_burst",
        n_rows=seed_rows,
        target_alpha=0.10,
        seed=42,
    )
    gc.collect()
    execute_pipeline(
        store=store,
        settings=settings,
        profile="credit_risk",
        scenario="regime_shock",
        n_rows=max(1200, int(seed_rows * 0.85)),
        target_alpha=0.10,
        seed=7,
    )
    gc.collect()


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """FastAPI application factory."""
    settings = custom_settings or get_settings()
    if settings.vigilrisk_env.lower() == "production" and (
        settings.vigilrisk_entity_hash_salt.get_secret_value()
        in {"vigilrisk-local-dev-salt-change-in-prod", "change-me-in-production-env", ""}
    ):
        logger.warning(
            "VIGILRISK_ENTITY_HASH_SALT is using a default placeholder in production; "
            "set a unique random secret in .env."
        )
    store = OperationalStore(settings.sqlite_path)
    limiter = _RateLimiter(max_calls=45, window_seconds=60.0)

    _ensure_seed_runs(store, settings)

    app = FastAPI(
        title="VigilRisk API",
        version="0.1.0",
        description="Drift-aware quantitative risk analytics and operational anomaly pipeline.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def security_headers_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'"
        )
        return response

    def _enforce_rate_limit(request: Request) -> None:
        client_host = request.client.host if request.client else "unknown"
        if settings.vigilrisk_trust_proxy:
            forwarded = request.headers.get("x-forwarded-for", "").strip()
            if forwarded:
                # Take the first client hop forwarded by the edge proxy
                client_host = forwarded.split(",")[0].strip()[:64] or client_host
        if not limiter.allow(client_host):
            raise HTTPException(status_code=429, detail="Rate limit exceeded; retry shortly.")

    @app.get("/api/health")
    def health_check() -> dict[str, Any]:
        runs = store.list_runs(limit=1)
        return {
            "status": "ok",
            "environment": settings.vigilrisk_env,
            "gemini_configured": bool(
                settings.gemini_api_key and settings.gemini_api_key.get_secret_value().strip()
            ),
            "latest_run_id": runs[0]["run_id"] if runs else None,
        }

    @app.get("/api/profiles")
    def list_profiles() -> dict[str, Any]:
        return {
            "profiles": [
                {
                    "id": "ops_telemetry",
                    "label": "Operational Infrastructure & SLA Telemetry",
                    "description": (
                        "Multivariate server/API metrics (CPU, memory, I/O wait, queue depth, "
                        "p99 latency, error rate) with diurnal seasonality and fault bursts."
                    ),
                    "scenarios": ["drift_and_burst", "flash_saturation", "clean_baseline"],
                },
                {
                    "id": "credit_risk",
                    "label": "Quantitative Credit & Exposure Loss (PD × LGD × EAD)",
                    "description": (
                        "Borrower leverage, DTI, revolving utilization, and EAD tapes with "
                        "macro regime shift and heavy-tailed loss severity intervals."
                    ),
                    "scenarios": ["regime_shock", "drift_and_burst", "clean_baseline"],
                },
            ]
        }

    @app.get("/api/runs")
    def get_runs(limit: int = 20) -> dict[str, Any]:
        bounded = max(1, min(limit, 100))
        return {"runs": store.list_runs(limit=bounded)}

    @app.get("/api/runs/{run_id}")
    def get_run_detail(run_id: str) -> dict[str, Any]:
        if not _SAFE_ID_RE.fullmatch(run_id):
            raise HTTPException(status_code=400, detail="Invalid run_id format")
        payload = store.get_run(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return payload

    @app.post("/api/runs/execute")
    def run_pipeline_endpoint(request: Request, body: ExecutePipelineRequest) -> dict[str, Any]:
        _enforce_rate_limit(request)
        try:
            return execute_pipeline(
                store=store,
                settings=settings,
                profile=body.profile,
                scenario=body.scenario,
                n_rows=body.n_rows,
                target_alpha=body.target_alpha,
                seed=body.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/runs/upload")
    async def upload_and_run(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        profile: Annotated[DatasetProfile, Form()] = "ops_telemetry",
        target_alpha: Annotated[float, Form()] = 0.10,
    ) -> dict[str, Any]:
        _enforce_rate_limit(request)
        if not (0.02 <= target_alpha <= 0.35):
            raise HTTPException(
                status_code=400, detail="target_alpha must be between 0.02 and 0.35"
            )

        raw_name = Path(file.filename or "upload.csv").name
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)[:64] or "upload.csv"
        raw = await file.read(settings.vigilrisk_max_upload_bytes + 1)
        if len(raw) > settings.vigilrisk_max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds limit of {settings.vigilrisk_max_upload_bytes} bytes",
            )
        if len(raw) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        try:
            records = parse_uploaded_records(
                raw, safe_name, max_rows=settings.vigilrisk_max_upload_rows
            )
            return execute_pipeline(
                store=store,
                settings=settings,
                profile=profile,
                scenario="drift_and_burst",
                target_alpha=target_alpha,
                records_override=records,
                source_name=f"upload:{safe_name}",
            )
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/alerts/{alert_id}/disposition")
    def submit_disposition(alert_id: str, body: DispositionRequest) -> dict[str, Any]:
        if not _SAFE_ID_RE.fullmatch(alert_id):
            raise HTTPException(status_code=400, detail="Invalid alert_id format")
        try:
            updated = store.record_disposition(
                alert_id=alert_id,
                disposition_label=body.disposition_label,
                note=body.note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        return updated

    @app.post("/api/runs/{run_id}/brief", response_model=RiskBriefOutput)
    def generate_brief_endpoint(request: Request, run_id: str) -> RiskBriefOutput:
        if not _SAFE_ID_RE.fullmatch(run_id):
            raise HTTPException(status_code=400, detail="Invalid run_id format")
        _enforce_rate_limit(request)
        payload = store.get_run(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return generate_risk_brief(payload, settings=settings)

    @app.get("/api/runs/{run_id}/report.md", response_class=PlainTextResponse)
    def download_markdown_report(run_id: str) -> PlainTextResponse:
        if not _SAFE_ID_RE.fullmatch(run_id):
            raise HTTPException(status_code=400, detail="Invalid run_id format")
        payload = store.get_run(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="Run not found")
        md = export_run_markdown(payload)
        return PlainTextResponse(
            content=md,
            headers={"Content-Disposition": f'attachment; filename="{run_id}-benchmark-report.md"'},
        )

    @app.exception_handler(Exception)
    async def fallback_error_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    frontend_dist = PROJECT_ROOT / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app
