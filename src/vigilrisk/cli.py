"""Command-line interface for batch Linux/CI execution and API serving."""

from __future__ import annotations

import json
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from vigilrisk.config import PROJECT_ROOT, get_settings, resolve_contained_path
from vigilrisk.datasets import DatasetProfile, ScenarioName, parse_uploaded_records
from vigilrisk.pipeline import execute_pipeline, export_run_markdown
from vigilrisk.storage import OperationalStore

app = typer.Typer(
    name="vigilrisk",
    help="VigilRisk CLI: drift-aware quantitative risk & anomaly pipeline.",
    no_args_is_help=True,
)
console = Console()


@app.command("run-benchmark")
def run_benchmark_cmd(
    profile: str = typer.Option(
        "ops_telemetry", help="Dataset profile: ops_telemetry | credit_risk"
    ),
    scenario: str = typer.Option(
        "drift_and_burst",
        help="Scenario: drift_and_burst | flash_saturation | clean_baseline | regime_shock",
    ),
    n_rows: int = typer.Option(3600, min=120, max=250_000, help="Number of events to generate"),
    alpha: float = typer.Option(0.10, min=0.01, max=0.40, help="Conformal miscoverage rate alpha"),
    seed: int = typer.Option(42, help="Deterministic PRNG seed"),
    report_out: str | None = typer.Option(
        None, help="Optional relative path under project root to write Markdown benchmark report"
    ),
    json_out: bool = typer.Option(False, help="Emit raw JSON summary to stdout"),
) -> None:
    """Execute the full VigilRisk pipeline and print head-to-head benchmarks."""
    if profile not in {"ops_telemetry", "credit_risk"}:
        raise typer.BadParameter("profile must be ops_telemetry or credit_risk")
    if scenario not in {"drift_and_burst", "flash_saturation", "clean_baseline", "regime_shock"}:
        raise typer.BadParameter("invalid scenario")

    settings = get_settings()
    store = OperationalStore(settings.sqlite_path)
    result = execute_pipeline(
        store=store,
        settings=settings,
        profile=profile,  # type: ignore[arg-type]
        scenario=scenario,  # type: ignore[arg-type]
        n_rows=n_rows,
        target_alpha=alpha,
        seed=seed,
    )

    if report_out:
        safe_path = resolve_contained_path(report_out, PROJECT_ROOT)
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        safe_path.write_text(export_run_markdown(result), encoding="utf-8")
        rel = safe_path.relative_to(PROJECT_ROOT)
        console.print(f"[green]Wrote benchmark report to[/green] {rel}")

    if json_out:
        console.print_json(json.dumps(result["summary"]))
        return

    table = Table(title=f"VigilRisk Benchmarks ({result['run_id']})")
    table.add_column("Model", style="bold")
    table.add_column("PR-AUC", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("Recall@5%FPR", justify="right")
    table.add_column("Alerts", justify="right")
    table.add_column("Noise Reduction", justify="right")
    for b in result["metrics"]["benchmarks"]:
        table.add_row(
            b["name"],
            f"{b['pr_auc']:.4f}",
            f"{b['brier_score']:.4f}",
            f"{b['ece_score']:.4f}",
            f"{b['recall_at_5pct_fpr']:.4f}",
            f"{b['actionable_alert_count']} / {b['raw_alert_count']}",
            f"{b['noise_reduction_pct']:.1f}%",
        )
    console.print(table)
    console.print(
        f"Quarantined={result['quarantined_rows']} | "
        f"Conformal Coverage={result['metrics']['conformal_coverage_severity']*100:.1f}% | "
        f"Leakage Gap={result['metrics']['leakage_inflation_delta']:+.4f}"
    )


@app.command("ingest-file")
def ingest_file_cmd(
    file_path: str = typer.Argument(
        ..., help="Relative CSV/JSONL/JSON file path inside project root"
    ),
    profile: str = typer.Option(
        "ops_telemetry", help="Dataset profile: ops_telemetry | credit_risk"
    ),
    alpha: float = typer.Option(
        0.10, min=0.01, max=0.40, help="Conformal miscoverage rate alpha"
    ),
) -> None:
    """Ingest a local CSV/JSONL file through the Schema Quarantine Gate and score it."""
    if profile not in {"ops_telemetry", "credit_risk"}:
        raise typer.BadParameter("profile must be ops_telemetry or credit_risk")
    settings = get_settings()
    safe_file = resolve_contained_path(file_path, PROJECT_ROOT)
    if not safe_file.is_file():
        raise typer.BadParameter(f"File not found: {file_path}")
    raw = safe_file.read_bytes()
    if len(raw) > settings.vigilrisk_max_upload_bytes:
        raise typer.BadParameter("File exceeds max upload byte limit")

    records = parse_uploaded_records(
        raw, safe_file.name, max_rows=settings.vigilrisk_max_upload_rows
    )
    store = OperationalStore(settings.sqlite_path)
    prof: DatasetProfile = profile  # type: ignore[assignment]
    scen: ScenarioName = "drift_and_burst"
    result = execute_pipeline(
        store=store,
        settings=settings,
        profile=prof,
        scenario=scen,
        target_alpha=alpha,
        records_override=records,
        source_name=f"cli:{Path(safe_file).name}",
    )
    console.print(
        f"[green]Run {result['run_id']} complete[/green] — "
        f"Accepted={result['accepted_rows']}, Quarantined={result['quarantined_rows']}, "
        f"PR-AUC={result['summary']['vigil_pr_auc']:.4f}"
    )


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Launch the VigilRisk FastAPI workbench server."""
    uvicorn.run("vigilrisk.api:create_app", factory=True, host=host, port=port, reload=False)
