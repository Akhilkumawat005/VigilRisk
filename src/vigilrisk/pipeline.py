"""End-to-end pipeline orchestrator and structured Markdown benchmark reporter."""

from __future__ import annotations

import uuid
from dataclasses import asdict
from typing import Any

from vigilrisk.config import Settings
from vigilrisk.datasets import DatasetProfile, ScenarioName, generate_benchmark_records
from vigilrisk.features import build_causal_sql_features
from vigilrisk.ingestion import validate_and_quarantine
from vigilrisk.modeling import run_risk_modeling_pipeline
from vigilrisk.storage import OperationalStore


def execute_pipeline(
    store: OperationalStore,
    settings: Settings,
    profile: DatasetProfile = "ops_telemetry",
    scenario: ScenarioName = "drift_and_burst",
    n_rows: int = 3600,
    target_alpha: float = 0.10,
    seed: int = 42,
    records_override: list[dict[str, Any]] | None = None,
    source_name: str | None = None,
) -> dict[str, Any]:
    """Run the complete VigilRisk collation, quarantine, SQL, ML, and persistence pipeline."""
    batch_id = f"bat-{uuid.uuid4().hex[:10]}"
    run_id = f"run-{uuid.uuid4().hex[:10]}"
    salt = settings.vigilrisk_entity_hash_salt.get_secret_value()

    raw_records = (
        records_override
        if records_override is not None
        else generate_benchmark_records(
            profile=profile,
            scenario=scenario,
            n_rows=n_rows,
            seed=seed,
            inject_corruptions=True,
        )
    )

    ingestion = validate_and_quarantine(
        records=raw_records,
        profile=profile,
        source_name=source_name or f"generator:{profile}:{scenario}",
        entity_salt=salt,
        batch_id=batch_id,
    )
    store.save_ingestion(ingestion)

    if ingestion.accepted_rows < 120:
        raise ValueError(
            f"Only {ingestion.accepted_rows} valid row(s) after quarantine; need >= 120."
        )

    feat_res = build_causal_sql_features(ingestion.accepted_df, profile=profile)
    ml_out = run_risk_modeling_pipeline(
        features_df=feat_res.features_df,
        feature_columns=feat_res.all_features,
        run_id=run_id,
        target_alpha=target_alpha,
        seed=seed,
        profile=profile,
    )

    metrics_payload: dict[str, Any] = {
        "sql_elapsed_ms": feat_res.sql_elapsed_ms,
        "model_elapsed_ms": ml_out.model_elapsed_ms,
        "base_features": list(feat_res.base_features),
        "engineered_features": list(feat_res.engineered_features),
        "conformal_coverage_prob": ml_out.conformal_coverage_prob,
        "conformal_coverage_severity": ml_out.conformal_coverage_severity,
        "conformal_severity_halfwidth": ml_out.conformal_severity_halfwidth,
        "conformal_prob_halfwidth": ml_out.conformal_prob_halfwidth,
        "leaked_kfold_pr_auc": ml_out.leaked_kfold_pr_auc,
        "temporal_cv_pr_auc": ml_out.temporal_cv_pr_auc,
        "leakage_inflation_delta": ml_out.leakage_inflation_delta,
        "benchmarks": [asdict(b) for b in ml_out.benchmarks],
        "pr_curves": ml_out.pr_curves,
        "calibration_curves": ml_out.calibration_curves,
        "timeline_points": ml_out.timeline_points,
    }
    drift_rows = [asdict(d) for d in ml_out.drift_metrics]

    store.save_run_bundle(
        run_id=run_id,
        batch_id=batch_id,
        dataset_profile=profile,
        scenario_name=scenario,
        target_alpha=target_alpha,
        train_rows=ml_out.train_rows,
        calib_rows=ml_out.calib_rows,
        test_rows=ml_out.test_rows,
        metrics=metrics_payload,
        summary=ml_out.summary,
        drift_rows=drift_rows,
        alert_rows=ml_out.alert_rows,
    )

    result = store.get_run(run_id)
    assert result is not None
    return result


def export_run_markdown(run_payload: dict[str, Any]) -> str:
    """Render a structured technical benchmark report in Markdown for an executed run."""
    m = run_payload["metrics"]
    lines = [
        f"# VigilRisk Benchmark Report — `{run_payload['run_id']}`",
        "",
        f"- **Profile:** `{run_payload['dataset_profile']}`",
        (
            f"- **Scenario / Source:** `{run_payload['scenario_name']}` "
            f"(`{run_payload['source_name']}`)"
        ),
        f"- **Executed At (UTC):** `{run_payload['created_at']}`",
        (
            f"- **Ingestion Health:** {run_payload['accepted_rows']} accepted / "
            f"{run_payload['total_rows']} total ({run_payload['quarantined_rows']} quarantined)"
        ),
        f"- **Chronological Splits:** Train={run_payload['train_rows']}, "
        f"Calibration={run_payload['calib_rows']}, Evaluation={run_payload['test_rows']}",
        (
            f"- **DuckDB SQL Feature Latency:** `{m['sql_elapsed_ms']} ms` | "
            f"**ML Pipeline Latency:** `{m['model_elapsed_ms']} ms`"
        ),
        "",
        "## 1. Head-to-Head Model & Baseline Benchmarks",
        "",
        (
            "| Model / Strategy | Role | PR-AUC | ROC-AUC | Brier | ECE | "
            "Recall@5%FPR | Actionable Alerts | Noise Reduction |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in m["benchmarks"]:
        lines.append(
            f"| {b['name']} | {b['role']} | {b['pr_auc']:.4f} | {b['roc_auc']:.4f} | "
            f"{b['brier_score']:.4f} | {b['ece_score']:.4f} | {b['recall_at_5pct_fpr']:.4f} | "
            f"{b['actionable_alert_count']} (raw {b['raw_alert_count']}) | "
            f"{b['noise_reduction_pct']:.1f}% |"
        )

    target_cov = (1.0 - run_payload["target_alpha"]) * 100
    lines.extend(
        [
            "",
            "## 2. Leakage Audit & Split Conformal Guarantees",
            "",
            f"- **Naive Shuffled KFold PR-AUC (Leaked):** `{m['leaked_kfold_pr_auc']:.4f}`",
            f"- **Purged TimeSeriesSplit PR-AUC:** `{m['temporal_cv_pr_auc']:.4f}`",
            f"- **Leakage Inflation Gap:** `{m['leakage_inflation_delta']:+.4f}`",
            f"- **Target Conformal Coverage (`1 - alpha`):** `{target_cov:.1f}%`",
            (
                "- **Empirical Classification Set Coverage:** "
                f"`{m['conformal_coverage_prob'] * 100:.2f}%`"
            ),
            (
                "- **Empirical Severity CQR Interval Coverage:** "
                f"`{m['conformal_coverage_severity'] * 100:.2f}%` "
                f"(median half-width `±{m['conformal_severity_halfwidth']}`)"
            ),
            "",
            "## 3. Top Feature Drift Diagnostics (Train vs. Evaluation Window)",
            "",
            (
                "| Feature | PSI | KS Stat | KS p-value | Norm. Wasserstein | "
                "Severity | Ref Mean -> Cur Mean |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for d in run_payload.get("drift", [])[:10]:
        lines.append(
            f"| `{d['feature_name']}` | {d['psi_score']:.4f} | {d['ks_stat']:.4f} | "
            f"{d['ks_pvalue']:.5f} | {d['wasserstein_dist']:.4f} | {d['drift_severity']} | "
            f"{d['ref_mean']:.3f} -> {d['cur_mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Schema Quarantine Audit",
            "",
            f"Quarantined **{run_payload['quarantined_rows']}** record(s) before SQL collation.",
            "",
        ]
    )
    for q in run_payload.get("quarantine", [])[:10]:
        lines.append(
            f"- Row `{q['row_index']}` (`{q['column_name']}` — `{q['violation_type']}`): "
            f"{q['detail']}"
        )

    return "\n".join(lines) + "\n"
