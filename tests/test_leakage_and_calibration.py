"""Causal SQL feature isolation, conformal coverage, and calibration benchmark tests."""

from __future__ import annotations

import copy

import numpy as np

from vigilrisk.datasets import generate_benchmark_records
from vigilrisk.features import build_causal_sql_features
from vigilrisk.ingestion import validate_and_quarantine
from vigilrisk.modeling import run_risk_modeling_pipeline


def test_duckdb_features_are_strictly_causal() -> None:
    """Mutating future rows must never alter engineered features of earlier rows."""
    base_records = generate_benchmark_records(
        profile="ops_telemetry",
        scenario="drift_and_burst",
        n_rows=260,
        seed=5,
        inject_corruptions=False,
    )
    mutated_records = copy.deepcopy(base_records)
    for idx in range(180, len(mutated_records)):
        mutated_records[idx]["cpu_util"] = 99.5
        mutated_records[idx]["p99_latency_ms"] = 4500.0
        mutated_records[idx]["queue_depth"] = 900.0

    ing_a = validate_and_quarantine(base_records, "ops_telemetry", "test", "salt", "b1")
    ing_b = validate_and_quarantine(mutated_records, "ops_telemetry", "test", "salt", "b2")

    feat_a = build_causal_sql_features(ing_a.accepted_df, "ops_telemetry")
    feat_b = build_causal_sql_features(ing_b.accepted_df, "ops_telemetry")

    arr_a = feat_a.features_df.head(180).select(list(feat_a.all_features)).to_numpy()
    arr_b = feat_b.features_df.head(180).select(list(feat_b.all_features)).to_numpy()
    assert np.allclose(arr_a, arr_b, atol=1e-9)


def test_conformal_coverage_and_calibration_on_ops_and_credit() -> None:
    cases = [("ops_telemetry", "drift_and_burst"), ("credit_risk", "regime_shock")]
    for profile, scenario in cases:
        records = generate_benchmark_records(
            profile=profile,  # type: ignore[arg-type]
            scenario=scenario,  # type: ignore[arg-type]
            n_rows=1800,
            seed=42,
            inject_corruptions=True,
        )
        ing = validate_and_quarantine(records, profile, "test", "salt", f"bat-{profile}")  # type: ignore[arg-type]
        feat = build_causal_sql_features(ing.accepted_df, profile)  # type: ignore[arg-type]
        out = run_risk_modeling_pipeline(
            features_df=feat.features_df,
            feature_columns=feat.all_features,
            run_id=f"run-{profile}",
            target_alpha=0.10,
            seed=42,
            profile=profile,
        )

        # Split conformal coverage should remain close to target 90% even under shift
        assert out.conformal_coverage_prob >= 0.78
        assert out.conformal_coverage_severity >= 0.75

        static_b = out.benchmarks[0]
        iforest_b = out.benchmarks[1]
        vigil_b = out.benchmarks[-1]
        assert vigil_b.pr_auc >= static_b.pr_auc
        assert vigil_b.brier_score <= iforest_b.brier_score
        assert len(out.drift_metrics) == len(feat.all_features)
