"""Security, path-containment, PII redaction, and schema quarantine tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from vigilrisk.api import create_app
from vigilrisk.config import PROJECT_ROOT, Settings, resolve_contained_path
from vigilrisk.datasets import generate_benchmark_records
from vigilrisk.ingestion import validate_and_quarantine
from vigilrisk.privacy import pseudonymize_entity, redact_pii, sanitize_record_snippet


def test_path_traversal_blocked() -> None:
    with pytest.raises(ValueError, match="Path traversal blocked"):
        resolve_contained_path("../../etc/passwd", PROJECT_ROOT)


def test_pii_redaction_and_pseudonymization() -> None:
    raw = (
        "Alert for alice.ops@example.com from 192.168.10.42 "
        "using key AIzaSyD1234567890ABCDEF123456 at C:\\Users\\ExampleUser\\secret.txt"
    )
    scrubbed = redact_pii(raw)
    assert "alice.ops@example.com" not in scrubbed
    assert "192.168.10.42" not in scrubbed
    assert "AIzaSy" not in scrubbed
    assert "ExampleUser" not in scrubbed
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_IP]" in scrubbed
    assert "[REDACTED_TOKEN]" in scrubbed
    assert "[REDACTED_USER_DIR]" in scrubbed

    h1 = pseudonymize_entity("srv-core-01", "salt-a")
    h2 = pseudonymize_entity("srv-core-01", "salt-b")
    assert h1.startswith("ent_")
    assert h1 != h2
    assert "srv-core-01" not in h1


def test_schema_quarantine_isolates_corrupted_rows() -> None:
    records = generate_benchmark_records(
        profile="ops_telemetry",
        scenario="drift_and_burst",
        n_rows=200,
        seed=11,
        inject_corruptions=True,
    )
    # Add missing column and NaN cases explicitly
    records.append({"entity_id": "srv-x"})
    records.append({**records[0], "cpu_util": float("nan")})

    res = validate_and_quarantine(
        records=records,
        profile="ops_telemetry",
        source_name="test:unit",
        entity_salt="unit-salt",
        batch_id="bat-unit",
    )
    assert res.total_rows == len(records)
    assert res.quarantined_rows >= 6
    assert res.accepted_rows == res.total_rows - res.quarantined_rows
    joined_snippets = " ".join(e.raw_snippet_redacted for e in res.quarantine_entries)
    assert "alice.ops@corp.example" not in joined_snippets


def test_sanitize_record_snippet_masks_sensitive_keys() -> None:
    snippet = sanitize_record_snippet(
        {
            "entity_id": "acct-99",
            "email": "user@bank.com",
            "api_key": "secret123",
            "cpu_util": 55.2,
        },
        salt="s1",
    )
    assert "user@bank.com" not in snippet
    assert "secret123" not in snippet
    assert "acct-99" not in snippet


def test_api_security_headers_and_input_validation(tmp_path) -> None:
    settings = Settings(
        VIGILRISK_DATA_DIR=str(tmp_path),
        VIGILRISK_SQLITE_PATH=str(tmp_path / "ops.db"),
        VIGILRISK_DUCKDB_PATH=str(tmp_path / "analytics.duckdb"),
        VIGILRISK_MAX_UPLOAD_BYTES=2048,
    )
    client = TestClient(create_app(settings))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.headers.get("x-content-type-options") == "nosniff"
    assert health.headers.get("x-frame-options") == "DENY"
    assert "default-src 'self'" in health.headers.get("content-security-policy", "")

    oversized = client.post(
        "/api/runs/upload",
        data={"profile": "ops_telemetry", "target_alpha": "0.10"},
        files={"file": ("big.csv", b"a" * 4096, "text/csv")},
    )
    assert oversized.status_code == 413

    bad_ext = client.post(
        "/api/runs/upload",
        data={"profile": "ops_telemetry", "target_alpha": "0.10"},
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    bad_id = client.get("/api/runs/bad$id")
    assert bad_id.status_code == 400

    bad_report = client.get("/api/runs/bad$id/report.md")
    assert bad_report.status_code == 400

    bad_alert = client.post(
        "/api/alerts/bad$alert/disposition",
        json={"disposition_label": "false_positive", "note": "test"},
    )
    assert bad_alert.status_code == 400


def test_render_cors_and_proxy_rate_limit_headers(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://vigilrisk-demo.onrender.com/")
    settings = Settings(
        VIGILRISK_DATA_DIR=str(tmp_path),
        VIGILRISK_SQLITE_PATH=str(tmp_path / "ops.db"),
        VIGILRISK_DUCKDB_PATH=str(tmp_path / "analytics.duckdb"),
        VIGILRISK_TRUST_PROXY=True,
        VIGILRISK_SEED_ROWS=400,
    )
    assert "https://vigilrisk-demo.onrender.com" in settings.cors_origin_list

    client = TestClient(create_app(settings))
    res = client.post(
        "/api/runs/execute",
        headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"},
        json={
            "profile": "ops_telemetry",
            "scenario": "clean_baseline",
            "n_rows": 400,
            "target_alpha": 0.10,
            "seed": 1,
        },
    )
    assert res.status_code == 200
