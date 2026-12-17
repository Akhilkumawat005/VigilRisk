"""CLI tests for batch benchmark execution, CSV ingestion, and security containment."""

from __future__ import annotations

import csv
from pathlib import Path

from typer.testing import CliRunner

from vigilrisk.cli import app
from vigilrisk.datasets import generate_benchmark_records

runner = CliRunner()


def test_cli_run_benchmark_json_and_report(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VIGILRISK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VIGILRISK_SQLITE_PATH", str(tmp_path / "cli_ops.db"))
    monkeypatch.setenv("VIGILRISK_DUCKDB_PATH", str(tmp_path / "cli_analytics.duckdb"))

    from vigilrisk.config import get_settings

    get_settings.cache_clear()
    try:
        res = runner.invoke(
            app,
            [
                "run-benchmark",
                "--profile",
                "ops_telemetry",
                "--scenario",
                "drift_and_burst",
                "--n-rows",
                "300",
                "--json-out",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "vigil_pr_auc" in res.output
    finally:
        get_settings.cache_clear()


def test_cli_ingest_file_and_traversal_block(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VIGILRISK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VIGILRISK_SQLITE_PATH", str(tmp_path / "cli_ops2.db"))
    monkeypatch.setenv("VIGILRISK_DUCKDB_PATH", str(tmp_path / "cli_analytics2.duckdb"))

    from vigilrisk.config import PROJECT_ROOT, get_settings

    get_settings.cache_clear()

    bad_res = runner.invoke(app, ["ingest-file", "../../outside_secret.csv"])
    assert bad_res.exit_code != 0

    scratch_csv = PROJECT_ROOT / "data" / "runtime" / "_cli_test_batch.csv"
    scratch_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_benchmark_records(
        "ops_telemetry", "clean_baseline", n_rows=180, seed=9, inject_corruptions=True
    )
    with scratch_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    try:
        ok_res = runner.invoke(
            app, ["ingest-file", "data/runtime/_cli_test_batch.csv", "--profile", "ops_telemetry"]
        )
        assert ok_res.exit_code == 0, ok_res.output
        assert "Quarantined=" in ok_res.output

        sample_res = runner.invoke(
            app,
            ["ingest-file", "examples/sample_ops_telemetry.csv", "--profile", "ops_telemetry"],
        )
        assert sample_res.exit_code == 0, sample_res.output
        assert "Accepted=196, Quarantined=4" in sample_res.output
    finally:
        scratch_csv.unlink(missing_ok=True)
        get_settings.cache_clear()
