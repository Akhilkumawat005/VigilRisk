"""PII-redacted quantitative risk briefing via Gemini API or deterministic engine."""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from vigilrisk.config import Settings
from vigilrisk.privacy import redact_pii

logger = logging.getLogger(__name__)


class RiskBriefOutput(BaseModel):
    """Structured executive summary for a benchmarked VigilRisk run."""

    provider: str
    model: str
    headline: str
    calibration_verdict: str
    drift_diagnosis: str
    recommended_actions: list[str] = Field(min_length=1, max_length=5)
    privacy_notice: str


class _GeminiBriefSchema(BaseModel):
    headline: str
    calibration_verdict: str
    drift_diagnosis: str
    recommended_actions: list[str]


def _deterministic_brief(run_payload: dict[str, Any]) -> RiskBriefOutput:
    metrics = run_payload["metrics"]
    benchmarks = metrics["benchmarks"]
    vigil = benchmarks[-1]
    static_b = benchmarks[0]
    iforest_b = benchmarks[1]
    drift_rows = run_payload.get("drift", [])
    severe_feats = [d["feature_name"] for d in drift_rows if d["drift_severity"] == "severe"]
    mod_feats = [d["feature_name"] for d in drift_rows if d["drift_severity"] == "moderate"]

    brier_delta = round(iforest_b["brier_score"] - vigil["brier_score"], 4)
    ece_delta = round(iforest_b["ece_score"] - vigil["ece_score"], 4)
    leak_delta = metrics.get("leakage_inflation_delta", 0.0)
    quarantined = run_payload.get("quarantined_rows", 0)

    headline = (
        f"{run_payload['dataset_profile']} ({run_payload['scenario_name']}): "
        f"PR-AUC {vigil['pr_auc']:.3f}, {vigil['noise_reduction_pct']:.1f}% alert noise reduction, "
        f"{metrics['conformal_coverage_severity'] * 100:.1f}% conformal coverage."
    )
    calibration_verdict = (
        f"Calibrated probabilities shifted Brier by {brier_delta:+.4f} and ECE by "
        f"{ece_delta:+.4f} vs. uncalibrated IsolationForest, holding Recall@5%FPR at "
        f"{vigil['recall_at_5pct_fpr']:.3f} (vs. {static_b['recall_at_5pct_fpr']:.3f} static Z). "
        f"Temporal audit found a {leak_delta:+.4f} PR-AUC inflation gap under shuffled KFold."
    )
    if severe_feats:
        mod_note = f" and moderate shift on {', '.join(mod_feats[:3])}" if mod_feats else ""
        drift_diagnosis = (
            f"Severe covariate shift detected on {', '.join(severe_feats[:4])}{mod_note}. "
            f"Schema quarantine isolated {quarantined} malformed record(s) before SQL collation."
        )
    elif mod_feats:
        drift_diagnosis = (
            f"Moderate distribution shift on {', '.join(mod_feats[:4])}; "
            f"{quarantined} malformed record(s) quarantined safely."
        )
    else:
        drift_diagnosis = (
            f"Feature distributions remain stationary relative to the training baseline; "
            f"{quarantined} malformed record(s) quarantined safely."
        )

    open_cnt = len([a for a in run_payload.get("alerts", []) if not a["suppressed_by_policy"]])
    actions = [
        "Keep policy noise suppression active to filter transient jitter while keeping faults.",
        f"Review the {open_cnt} open actionable alert(s) ranked by calibrated risk and CQR bounds.",
    ]
    if severe_feats:
        actions.append(
            f"Schedule calibration-window refresh on {', '.join(severe_feats[:3])} "
            "after confirming analyst dispositions."
        )
    if quarantined > 0:
        actions.append(
            f"Audit {quarantined} upstream schema breach(es) in the Dead-Letter Inspector."
        )

    return RiskBriefOutput(
        provider="deterministic_local",
        model="vigilrisk-quant-engine",
        headline=headline,
        calibration_verdict=calibration_verdict,
        drift_diagnosis=drift_diagnosis,
        recommended_actions=actions[:4],
        privacy_notice="Computed locally over anonymized metrics; zero data transmitted.",
    )


def generate_risk_brief(run_payload: dict[str, Any], settings: Settings) -> RiskBriefOutput:
    """Generate a structured risk brief, using Gemini API only when configured and safe."""
    api_key = settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""
    if not api_key:
        return _deterministic_brief(run_payload)

    try:
        from google import genai
    except ImportError:
        logger.info("google-genai not installed; falling back to deterministic brief.")
        return _deterministic_brief(run_payload)

    metrics = run_payload["metrics"]
    sanitized_context = {
        "dataset_profile": run_payload["dataset_profile"],
        "scenario_name": run_payload["scenario_name"],
        "row_counts": {
            "total": run_payload["total_rows"],
            "accepted": run_payload["accepted_rows"],
            "quarantined": run_payload["quarantined_rows"],
            "train": run_payload["train_rows"],
            "calib": run_payload["calib_rows"],
            "test": run_payload["test_rows"],
        },
        "benchmarks": metrics["benchmarks"],
        "conformal": {
            "target_alpha": run_payload["target_alpha"],
            "prob_coverage": metrics["conformal_coverage_prob"],
            "severity_coverage": metrics["conformal_coverage_severity"],
        },
        "leakage_audit": {
            "leaked_kfold_pr_auc": metrics["leaked_kfold_pr_auc"],
            "temporal_cv_pr_auc": metrics["temporal_cv_pr_auc"],
            "leakage_inflation_delta": metrics["leakage_inflation_delta"],
        },
        "top_drifted_features": [
            {
                "feature": d["feature_name"],
                "psi": d["psi_score"],
                "wasserstein": d["wasserstein_dist"],
                "severity": d["drift_severity"],
            }
            for d in run_payload.get("drift", [])[:5]
        ],
    }

    prompt_text = redact_pii(
        "Analyze these PII-redacted quantitative risk pipeline benchmarks and return a concise "
        "engineering brief explaining calibration gains, leakage findings, covariate drift impact, "
        "and prioritized operator actions.\n\n"
        + json.dumps(sanitized_context, ensure_ascii=True)
    )

    try:
        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=settings.vigilrisk_gemini_model,
            input=prompt_text,
            store=False,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": _GeminiBriefSchema.model_json_schema(),
            },
        )
        raw_json = str(getattr(interaction, "output_text", "") or "")
        parsed = _GeminiBriefSchema.model_validate_json(raw_json)
        return RiskBriefOutput(
            provider="google_gemini",
            model=settings.vigilrisk_gemini_model,
            headline=redact_pii(parsed.headline),
            calibration_verdict=redact_pii(parsed.calibration_verdict),
            drift_diagnosis=redact_pii(parsed.drift_diagnosis),
            recommended_actions=[redact_pii(a) for a in parsed.recommended_actions[:4]],
            privacy_notice=(
                "Generated via Gemini Interactions API (store=False) "
                "using PII-redacted aggregate metrics only."
            ),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Gemini brief generation failed (%s); using deterministic fallback.",
            type(exc).__name__,
        )
        return _deterministic_brief(run_payload)
