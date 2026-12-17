"""DuckDB analytical SQL collation and zero-copy Polars Arrow feature engine."""

from __future__ import annotations

import time
from dataclasses import dataclass

import duckdb
import polars as pl

from vigilrisk.datasets import PROFILE_SPECS, DatasetProfile


@dataclass(frozen=True)
class FeatureBuildResult:
    """Materialized causal feature matrix and DuckDB execution telemetry."""

    features_df: pl.DataFrame
    base_features: tuple[str, ...]
    engineered_features: tuple[str, ...]
    all_features: tuple[str, ...]
    sql_elapsed_ms: float
    row_count: int


def build_causal_sql_features(
    accepted_df: pl.DataFrame,
    profile: DatasetProfile,
) -> FeatureBuildResult:
    """Compute strictly causal rolling SQL features in DuckDB and export via zero-copy Arrow.

    All window frames use `ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING` partitioned by
    `entity_hash` and ordered by `(event_epoch, event_step)` so zero future information
    can leak into earlier records.
    """
    if accepted_df.is_empty():
        raise ValueError("Cannot engineer features from an empty accepted dataset")

    spec = PROFILE_SPECS[profile]
    t0 = time.perf_counter()

    con = duckdb.connect(database=":memory:")
    engineered: tuple[str, ...]
    try:
        con.register("accepted_events", accepted_df.to_arrow())

        if profile == "ops_telemetry":
            query = """
                WITH ordered AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (ORDER BY event_epoch, event_step) - 1 AS chrono_idx
                    FROM accepted_events
                ),
                win AS (
                    SELECT
                        chrono_idx,
                        event_step,
                        entity_hash,
                        event_timestamp,
                        event_epoch,
                        cpu_util,
                        mem_pressure,
                        io_wait_ms,
                        net_drop_rate,
                        p99_latency_ms,
                        queue_depth,
                        error_rate,
                        is_anomaly,
                        severity_loss,
                        COALESCE(AVG(cpu_util) OVER w12, cpu_util) AS cpu_roll_mean,
                        COALESCE(STDDEV_SAMP(cpu_util) OVER w12, 3.0) AS cpu_roll_std,
                        COALESCE(AVG(p99_latency_ms) OVER w12, p99_latency_ms) AS lat_roll_mean,
                        COALESCE(STDDEV_SAMP(p99_latency_ms) OVER w12, 5.0) AS lat_roll_std,
                        COALESCE(AVG(queue_depth) OVER w12, queue_depth) AS queue_roll_mean,
                        COALESCE(LAG(p99_latency_ms, 1) OVER ord, p99_latency_ms) AS lat_lag1,
                        COALESCE(LAG(cpu_util, 1) OVER ord, cpu_util) AS cpu_lag1,
                        COALESCE(LAG(error_rate, 1) OVER ord, error_rate) AS err_lag1
                    FROM ordered
                    WINDOW
                        ord AS (PARTITION BY entity_hash ORDER BY event_epoch, event_step),
                        w12 AS (
                            PARTITION BY entity_hash
                            ORDER BY event_epoch, event_step
                            ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING
                        )
                )
                SELECT
                    chrono_idx,
                    event_step,
                    entity_hash,
                    event_timestamp,
                    event_epoch,
                    cpu_util,
                    mem_pressure,
                    io_wait_ms,
                    net_drop_rate,
                    p99_latency_ms,
                    queue_depth,
                    error_rate,
                    (cpu_util - cpu_roll_mean) / GREATEST(cpu_roll_std, 1.0) AS cpu_causal_z,
                    (p99_latency_ms - lat_roll_mean) / GREATEST(lat_roll_std, 2.0) AS lat_causal_z,
                    (queue_depth - queue_roll_mean) AS queue_causal_delta,
                    (p99_latency_ms - lat_lag1) AS lat_step_delta,
                    (cpu_util - cpu_lag1) AS cpu_step_delta,
                    (error_rate - err_lag1) AS err_step_delta,
                    LN(1.0 + queue_depth) * LN(1.0 + p99_latency_ms) AS congestion_index,
                    is_anomaly,
                    severity_loss
                FROM win
                ORDER BY chrono_idx ASC
            """
            engineered = (
                "cpu_causal_z",
                "lat_causal_z",
                "queue_causal_delta",
                "lat_step_delta",
                "cpu_step_delta",
                "err_step_delta",
                "congestion_index",
            )
        else:
            query = """
                WITH ordered AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (ORDER BY event_epoch, event_step) - 1 AS chrono_idx
                    FROM accepted_events
                ),
                win AS (
                    SELECT
                        chrono_idx,
                        event_step,
                        entity_hash,
                        event_timestamp,
                        event_epoch,
                        income_k,
                        loan_amount_k,
                        interest_rate,
                        dti_ratio,
                        revolving_util,
                        delinquency_24m,
                        ead_amount,
                        is_anomaly,
                        severity_loss,
                        COALESCE(AVG(dti_ratio) OVER w12, dti_ratio) AS dti_cohort_mean,
                        COALESCE(STDDEV_SAMP(dti_ratio) OVER w12, 4.0) AS dti_cohort_std,
                        COALESCE(AVG(revolving_util) OVER w12, revolving_util) AS util_cohort_mean,
                        COALESCE(LAG(interest_rate, 1) OVER ord, interest_rate) AS rate_lag1
                    FROM ordered
                    WINDOW
                        ord AS (PARTITION BY entity_hash ORDER BY event_epoch, event_step),
                        w12 AS (
                            PARTITION BY entity_hash
                            ORDER BY event_epoch, event_step
                            ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING
                        )
                )
                SELECT
                    chrono_idx,
                    event_step,
                    entity_hash,
                    event_timestamp,
                    event_epoch,
                    income_k,
                    loan_amount_k,
                    interest_rate,
                    dti_ratio,
                    revolving_util,
                    delinquency_24m,
                    ead_amount,
                    (loan_amount_k / GREATEST(income_k, 1.0)) AS loan_to_income,
                    (dti_ratio * revolving_util) / 100.0 AS leverage_stress_index,
                    (dti_ratio - dti_cohort_mean) / GREATEST(dti_cohort_std, 1.0) AS dti_cohort_z,
                    (revolving_util - util_cohort_mean) AS util_cohort_delta,
                    (interest_rate - rate_lag1) AS rate_step_delta,
                    is_anomaly,
                    severity_loss
                FROM win
                ORDER BY chrono_idx ASC
            """
            engineered = (
                "loan_to_income",
                "leverage_stress_index",
                "dti_cohort_z",
                "util_cohort_delta",
                "rate_step_delta",
            )

        features_df = pl.from_arrow(con.sql(query).to_arrow_table())
        assert isinstance(features_df, pl.DataFrame)
    finally:
        con.close()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return FeatureBuildResult(
        features_df=features_df,
        base_features=spec.feature_columns,
        engineered_features=engineered,
        all_features=spec.feature_columns + engineered,
        sql_elapsed_ms=elapsed_ms,
        row_count=features_df.height,
    )
