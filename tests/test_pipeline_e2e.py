"""End-to-end FastAPI workflow, CSV upload, disposition persistence, and reporting tests."""

from __future__ import annotations

import csv
import io

from fastapi.testclient import TestClient

from vigilrisk.api import create_app
from vigilrisk.config import Settings
from vigilrisk.datasets import generate_benchmark_records


def test_full_api_lifecycle_and_disposition_persistence(tmp_path) -> None:
    settings = Settings(
        VIGILRISK_DATA_DIR=str(tmp_path),
        VIGILRISK_SQLITE_PATH=str(tmp_path / "ops.db"),
        VIGILRISK_DUCKDB_PATH=str(tmp_path / "analytics.duckdb"),
    )
    client = TestClient(create_app(settings))

    # 1. Seeded runs exist immediately
    runs_res = client.get("/api/runs")
    assert runs_res.status_code == 200
    runs = runs_res.json()["runs"]
    assert len(runs) >= 2

    # 2. Execute a custom scenario run
    exec_res = client.post(
        "/api/runs/execute",
        json={
            "profile": "ops_telemetry",
            "scenario": "flash_saturation",
            "n_rows": 1200,
            "target_alpha": 0.10,
            "seed": 19,
        },
    )
    assert exec_res.status_code == 200
    detail = exec_res.json()
    run_id = detail["run_id"]
    assert detail["quarantined_rows"] >= 4
    assert len(detail["alerts"]) > 0

    # 3. Record closed-loop analyst disposition with PII redaction check
    target_alert = next(
        (a for a in detail["alerts"] if not a["suppressed_by_policy"]), detail["alerts"][0]
    )
    disp_res = client.post(
        f"/api/alerts/{target_alert['alert_id']}/disposition",
        json={
            "disposition_label": "confirmed_anomaly",
            "note": "Verified saturation by SRE ops@example.com on 10.0.4.5",
        },
    )
    assert disp_res.status_code == 200
    disp_data = disp_res.json()
    assert disp_data["status"] == "confirmed_anomaly"
    assert "[REDACTED_EMAIL]" in disp_data["note_redacted"]
    assert "[REDACTED_IP]" in disp_data["note_redacted"]

    # 4. Deterministic brief generation (no GEMINI_API_KEY configured in test env)
    brief_res = client.post(f"/api/runs/{run_id}/brief")
    assert brief_res.status_code == 200
    assert brief_res.json()["provider"] == "deterministic_local"

    # 5. Markdown benchmark report export
    report_res = client.get(f"/api/runs/{run_id}/report.md")
    assert report_res.status_code == 200
    assert f"# VigilRisk Benchmark Report — `{run_id}`" in report_res.text

    # 6. CSV Upload through Schema Quarantine Gate
    upload_rows = generate_benchmark_records(
        "ops_telemetry", "clean_baseline", n_rows=200, seed=3, inject_corruptions=True
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(upload_rows[0].keys()))
    writer.writeheader()
    writer.writerows(upload_rows)

    up_res = client.post(
        "/api/runs/upload",
        data={"profile": "ops_telemetry", "target_alpha": "0.10"},
        files={"file": ("telemetry_batch.csv", buf.getvalue().encode("utf-8"), "text/csv")},
    )
    assert up_res.status_code == 200
    up_payload = up_res.json()
    assert up_payload["source_name"] == "upload:telemetry_batch.csv"
    assert up_payload["quarantined_rows"] >= 4
