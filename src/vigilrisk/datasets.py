"""Reproducible dataset generators and external CSV/JSONL ingestion adapters."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np

DatasetProfile = Literal["ops_telemetry", "credit_risk"]
ScenarioName = Literal["drift_and_burst", "flash_saturation", "clean_baseline", "regime_shock"]


@dataclass(frozen=True)
class ProfileSchemaSpec:
    """Contract specification for an ingestion dataset profile."""

    profile: DatasetProfile
    numeric_bounds: dict[str, tuple[float, float]]
    required_columns: tuple[str, ...]
    label_column: str
    severity_column: str
    feature_columns: tuple[str, ...]


PROFILE_SPECS: dict[DatasetProfile, ProfileSchemaSpec] = {
    "ops_telemetry": ProfileSchemaSpec(
        profile="ops_telemetry",
        numeric_bounds={
            "cpu_util": (0.0, 100.0),
            "mem_pressure": (0.0, 100.0),
            "io_wait_ms": (0.0, 10_000.0),
            "net_drop_rate": (0.0, 1.0),
            "p99_latency_ms": (0.1, 60_000.0),
            "queue_depth": (0.0, 50_000.0),
            "error_rate": (0.0, 1.0),
            "severity_loss": (0.0, 1_000_000.0),
        },
        required_columns=(
            "entity_id",
            "event_timestamp",
            "cpu_util",
            "mem_pressure",
            "io_wait_ms",
            "net_drop_rate",
            "p99_latency_ms",
            "queue_depth",
            "error_rate",
            "is_anomaly",
            "severity_loss",
        ),
        label_column="is_anomaly",
        severity_column="severity_loss",
        feature_columns=(
            "cpu_util",
            "mem_pressure",
            "io_wait_ms",
            "net_drop_rate",
            "p99_latency_ms",
            "queue_depth",
            "error_rate",
        ),
    ),
    "credit_risk": ProfileSchemaSpec(
        profile="credit_risk",
        numeric_bounds={
            "income_k": (1.0, 10_000.0),
            "loan_amount_k": (0.1, 5_000.0),
            "interest_rate": (0.5, 60.0),
            "dti_ratio": (0.0, 150.0),
            "revolving_util": (0.0, 150.0),
            "delinquency_24m": (0.0, 50.0),
            "ead_amount": (10.0, 5_000_000.0),
            "severity_loss": (0.0, 5_000_000.0),
        },
        required_columns=(
            "entity_id",
            "event_timestamp",
            "income_k",
            "loan_amount_k",
            "interest_rate",
            "dti_ratio",
            "revolving_util",
            "delinquency_24m",
            "ead_amount",
            "is_anomaly",
            "severity_loss",
        ),
        label_column="is_anomaly",
        severity_column="severity_loss",
        feature_columns=(
            "income_k",
            "loan_amount_k",
            "interest_rate",
            "dti_ratio",
            "revolving_util",
            "delinquency_24m",
            "ead_amount",
        ),
    ),
}


def generate_benchmark_records(
    profile: DatasetProfile = "ops_telemetry",
    scenario: ScenarioName = "drift_and_burst",
    n_rows: int = 3600,
    seed: int = 42,
    inject_corruptions: bool = True,
) -> list[dict[str, Any]]:
    """Generate deterministic operational telemetry or credit-risk event streams.

    Includes diurnal seasonality, optional permanent covariate drift, localized
    fault bursts, and optional schema violations to exercise quarantine handling.
    """
    if n_rows < 120:
        raise ValueError("n_rows must be >= 120 for chronological train/calib/test splits")

    rng = np.random.default_rng(seed)
    start_ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    records: list[dict[str, Any]] = []

    drift_start = int(n_rows * 0.62)
    entities = (
        ["srv-core-01", "srv-core-02", "srv-edge-03", "srv-batch-04"]
        if profile == "ops_telemetry"
        else ["cohort-prime", "cohort-nearprime", "cohort-smb", "cohort-revolving"]
    )

    if profile == "ops_telemetry":
        for i in range(n_rows):
            entity = entities[i % len(entities)]
            ts = (start_ts + timedelta(minutes=5 * i)).isoformat()
            phase = 2.0 * np.pi * (i % 288) / 288.0
            diurnal = np.sin(phase)

            drift_offset = 0.0
            if scenario in {"drift_and_burst", "regime_shock"} and i >= drift_start:
                progress = min(1.0, (i - drift_start) / max(1, n_rows * 0.12))
                drift_offset = 16.0 * progress

            cpu = 36.0 + 10.0 * diurnal + drift_offset + rng.normal(0.0, 3.5)
            mem = 44.0 + 5.0 * diurnal + 0.55 * drift_offset + rng.normal(0.0, 2.8)
            io_wait = 14.0 + 4.0 * max(0.0, diurnal) + 0.4 * drift_offset + rng.gamma(2.0, 2.0)
            net_drop = 0.002 + abs(rng.normal(0.0, 0.0012))
            queue = 18.0 + 6.0 * max(0.0, diurnal) + 0.5 * drift_offset + rng.normal(0.0, 3.2)
            p99_lat = 28.0 + 0.45 * cpu + 0.8 * io_wait + 0.55 * queue + rng.normal(0.0, 4.0)
            err_rate = 0.004 + 0.00015 * max(0.0, queue - 25.0) + abs(rng.normal(0.0, 0.0015))

            # Benign isolated jitter spikes suppressed by persistence policy
            jitter_steps = {int(n_rows * 0.25), int(n_rows * 0.48), int(n_rows * 0.78)}
            if scenario != "clean_baseline" and i in jitter_steps:
                cpu += 32.0
                p99_lat += 55.0

            is_anom = 0
            # Multi-step fault windows spanning train, calibration, and test horizons
            fault_windows = (
                [
                    range(int(n_rows * 0.16), int(n_rows * 0.16) + 12),
                    range(int(n_rows * 0.36), int(n_rows * 0.36) + 14),
                    range(int(n_rows * 0.56), int(n_rows * 0.56) + 12),
                    range(int(n_rows * 0.74), int(n_rows * 0.74) + 16),
                    range(int(n_rows * 0.88), int(n_rows * 0.88) + 16),
                ]
                if scenario != "clean_baseline"
                else [
                    range(int(n_rows * 0.28), int(n_rows * 0.28) + 8),
                    range(int(n_rows * 0.57), int(n_rows * 0.57) + 8),
                    range(int(n_rows * 0.84), int(n_rows * 0.84) + 10),
                ]
            )

            if any(i in w for w in fault_windows):
                is_anom = 1
                burst_scale = 1.35 if scenario == "flash_saturation" else 1.0
                cpu += 28.0 * burst_scale
                mem += 22.0 * burst_scale
                io_wait += 45.0 * burst_scale
                net_drop += 0.045 * burst_scale
                queue += 95.0 * burst_scale
                p99_lat += 210.0 * burst_scale
                err_rate += 0.095 * burst_scale

            cpu = float(np.clip(cpu, 0.5, 99.8))
            mem = float(np.clip(mem, 1.0, 99.5))
            io_wait = float(max(0.1, io_wait))
            net_drop = float(np.clip(net_drop, 0.0, 0.99))
            queue = float(max(0.0, queue))
            p99_lat = float(max(1.0, p99_lat))
            err_rate = float(np.clip(err_rate, 0.0, 0.99))

            severity = float(
                max(
                    0.0,
                    (1200.0 * err_rate + 1.8 * max(0.0, p99_lat - 60.0) + 2.5 * queue)
                    if is_anom
                    else (18.0 * err_rate + 0.08 * p99_lat + rng.gamma(1.2, 2.0)),
                )
            )

            records.append(
                {
                    "entity_id": entity,
                    "event_timestamp": ts,
                    "cpu_util": round(cpu, 3),
                    "mem_pressure": round(mem, 3),
                    "io_wait_ms": round(io_wait, 3),
                    "net_drop_rate": round(net_drop, 5),
                    "p99_latency_ms": round(p99_lat, 3),
                    "queue_depth": round(queue, 3),
                    "error_rate": round(err_rate, 5),
                    "is_anomaly": is_anom,
                    "severity_loss": round(severity, 2),
                }
            )
    else:
        for i in range(n_rows):
            entity = entities[i % len(entities)]
            ts = (start_ts + timedelta(hours=i)).isoformat()
            macro_shift = 0.0
            if scenario in {"drift_and_burst", "regime_shock"} and i >= drift_start:
                macro_shift = 1.0 * min(1.0, (i - drift_start) / max(1, n_rows * 0.1))

            income_k = float(np.clip(rng.lognormal(4.25, 0.45) - 6.0 * macro_shift, 12.0, 800.0))
            loan_k = float(np.clip(rng.lognormal(2.95, 0.55) + 4.0 * macro_shift, 2.0, 250.0))
            dti = float(np.clip(16.0 + 11.0 * macro_shift + rng.normal(0.0, 6.5), 1.0, 85.0))
            rev_util = float(
                np.clip(32.0 + 16.0 * macro_shift + rng.normal(0.0, 14.0), 0.5, 115.0)
            )
            delinq = float(rng.poisson(0.25 + 0.35 * macro_shift))
            raw_rate = (
                7.5 + 0.14 * dti + 0.08 * rev_util + 1.8 * delinq + rng.normal(0.0, 1.2)
            )
            rate = float(np.clip(raw_rate, 3.0, 39.0))
            ead = float(
                round(loan_k * 1000.0 * np.clip(0.65 + 0.0025 * rev_util, 0.25, 1.15), 2)
            )

            logit = (
                -2.65
                + 0.065 * (dti - 19.0)
                + 0.040 * (rev_util - 38.0)
                + 0.75 * delinq
                + 0.095 * (rate - 11.5)
                + 1.15 * (loan_k / max(1.0, income_k))
                + 0.35 * macro_shift
            )
            prob = 1.0 / (1.0 + np.exp(-logit))
            is_def = int(rng.random() < prob)
            lgd = float(np.clip(0.42 + 0.002 * rev_util + rng.normal(0.0, 0.08), 0.08, 0.95))
            loss = float(round(ead * lgd, 2)) if is_def else float(round(rng.uniform(0.0, 45.0), 2))

            records.append(
                {
                    "entity_id": entity,
                    "event_timestamp": ts,
                    "income_k": round(income_k, 2),
                    "loan_amount_k": round(loan_k, 2),
                    "interest_rate": round(rate, 2),
                    "dti_ratio": round(dti, 2),
                    "revolving_util": round(rev_util, 2),
                    "delinquency_24m": delinq,
                    "ead_amount": ead,
                    "is_anomaly": is_def,
                    "severity_loss": loss,
                }
            )

    if inject_corruptions and len(records) > 100:
        # Inject realistic upstream schema mutations to prove quarantine resilience
        corrupt_positions = [
            int(n_rows * 0.08),
            int(n_rows * 0.31),
            int(n_rows * 0.54),
            int(n_rows * 0.79),
        ]
        first_feat = PROFILE_SPECS[profile].feature_columns[0]
        second_feat = PROFILE_SPECS[profile].feature_columns[1]
        records[corrupt_positions[0]][first_feat] = -999.0  # Bound violation
        records[corrupt_positions[1]][second_feat] = "NaN_CORRUPT"  # Type mutation
        records[corrupt_positions[2]]["event_timestamp"] = "INVALID_TS"  # Bad timestamp
        # Raw PII check + range breach
        records[corrupt_positions[3]]["entity_id"] = "alice.ops@corp.example"
        records[corrupt_positions[3]][first_feat] = 999_999.0

    return records


def parse_uploaded_records(raw_bytes: bytes, filename: str, max_rows: int) -> list[dict[str, Any]]:
    """Parse CSV or JSONL/JSON payloads safely with strict row bounds."""
    lower = filename.lower()
    text = raw_bytes.decode("utf-8", errors="strict")
    rows: list[dict[str, Any]] = []

    if lower.endswith(".jsonl") or lower.endswith(".ndjson"):
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} in JSONL is not a JSON object")
            rows.append(obj)
            if len(rows) > max_rows:
                raise ValueError(f"Row limit exceeded ({max_rows})")
        return rows

    if lower.endswith(".json"):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("JSON upload must be an array of objects")
        if len(parsed) > max_rows:
            raise ValueError(f"Row limit exceeded ({max_rows})")
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                raise ValueError(f"JSON item at index {idx} is not an object")
            rows.append(item)
        return rows

    if lower.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            raise ValueError("CSV upload has no header row")
        for row in reader:
            rows.append(dict(row))
            if len(rows) > max_rows:
                raise ValueError(f"Row limit exceeded ({max_rows})")
        return rows

    raise ValueError("Unsupported file format; expected .csv, .jsonl, or .json")
