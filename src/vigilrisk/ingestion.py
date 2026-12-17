"""Schema Quarantine Gate for incoming event batches."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import polars as pl

from vigilrisk.datasets import PROFILE_SPECS, DatasetProfile
from vigilrisk.privacy import pseudonymize_entity, sanitize_record_snippet


@dataclass(frozen=True)
class QuarantineEntry:
    """Audit record for a rejected row."""

    row_index: int
    column_name: str
    violation_type: str
    detail: str
    raw_snippet_redacted: str


@dataclass(frozen=True)
class IngestionResult:
    """Output of passing raw records through the Schema Quarantine Gate."""

    batch_id: str
    dataset_profile: DatasetProfile
    source_name: str
    schema_hash: str
    total_rows: int
    accepted_rows: int
    quarantined_rows: int
    accepted_df: pl.DataFrame
    quarantine_entries: list[QuarantineEntry]
    created_at: str


def _parse_iso_timestamp(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _parse_finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _parse_binary_label(value: Any) -> int | None:
    num = _parse_finite_float(value)
    if num is None:
        return None
    if num in (0.0, 1.0):
        return int(num)
    return None


def validate_and_quarantine(
    records: list[dict[str, Any]],
    profile: DatasetProfile,
    source_name: str,
    entity_salt: str,
    batch_id: str,
) -> IngestionResult:
    """Enforce schema contracts before SQL collation, isolating malformed rows safely."""
    spec = PROFILE_SPECS[profile]
    now_iso = datetime.now(timezone.utc).isoformat()
    schema_sig = f"{profile}:{','.join(spec.required_columns)}"
    schema_hash = hashlib.sha256(schema_sig.encode("utf-8")).hexdigest()[:16]

    accepted_rows: list[dict[str, Any]] = []
    quarantine_entries: list[QuarantineEntry] = []

    for idx, row in enumerate(records):
        missing = [col for col in spec.required_columns if col not in row]
        if missing:
            quarantine_entries.append(
                QuarantineEntry(
                    row_index=idx,
                    column_name=missing[0],
                    violation_type="MISSING_COLUMN",
                    detail=f"Missing required column(s): {', '.join(missing[:3])}",
                    raw_snippet_redacted=sanitize_record_snippet(row, entity_salt),
                )
            )
            continue

        entity_raw = str(row.get("entity_id", "")).strip()
        if not entity_raw:
            quarantine_entries.append(
                QuarantineEntry(
                    row_index=idx,
                    column_name="entity_id",
                    violation_type="EMPTY_IDENTIFIER",
                    detail="entity_id cannot be blank",
                    raw_snippet_redacted=sanitize_record_snippet(row, entity_salt),
                )
            )
            continue

        ts_epoch = _parse_iso_timestamp(row.get("event_timestamp"))
        if ts_epoch is None:
            quarantine_entries.append(
                QuarantineEntry(
                    row_index=idx,
                    column_name="event_timestamp",
                    violation_type="TIMESTAMP_PARSE_ERROR",
                    detail="Invalid ISO-8601 timestamp",
                    raw_snippet_redacted=sanitize_record_snippet(row, entity_salt),
                )
            )
            continue

        label_val = _parse_binary_label(row.get(spec.label_column))
        if label_val is None:
            quarantine_entries.append(
                QuarantineEntry(
                    row_index=idx,
                    column_name=spec.label_column,
                    violation_type="INVALID_LABEL",
                    detail=f"{spec.label_column} must be 0 or 1",
                    raw_snippet_redacted=sanitize_record_snippet(row, entity_salt),
                )
            )
            continue

        clean_row: dict[str, Any] = {
            "event_step": idx,
            "entity_hash": pseudonymize_entity(entity_raw, entity_salt),
            "event_timestamp": datetime.fromtimestamp(ts_epoch, tz=timezone.utc).isoformat(),
            "event_epoch": ts_epoch,
            spec.label_column: label_val,
        }

        bad_field: tuple[str, str, str] | None = None
        for col, (lo, hi) in spec.numeric_bounds.items():
            parsed = _parse_finite_float(row.get(col))
            if parsed is None:
                bad_field = (col, "TYPE_OR_NAN_ERROR", f"{col} must be a finite number")
                break
            if parsed < lo or parsed > hi:
                bad_field = (col, "RANGE_VIOLATION", f"{col}={parsed} outside [{lo}, {hi}]")
                break
            clean_row[col] = parsed

        if bad_field is not None:
            col, v_type, detail = bad_field
            quarantine_entries.append(
                QuarantineEntry(
                    row_index=idx,
                    column_name=col,
                    violation_type=v_type,
                    detail=detail,
                    raw_snippet_redacted=sanitize_record_snippet(row, entity_salt),
                )
            )
            continue

        accepted_rows.append(clean_row)

    accepted_df = (
        pl.DataFrame(accepted_rows).sort(["event_epoch", "event_step"])
        if accepted_rows
        else pl.DataFrame()
    )

    return IngestionResult(
        batch_id=batch_id,
        dataset_profile=profile,
        source_name=source_name,
        schema_hash=schema_hash,
        total_rows=len(records),
        accepted_rows=len(accepted_rows),
        quarantined_rows=len(quarantine_entries),
        accepted_df=accepted_df,
        quarantine_entries=quarantine_entries,
        created_at=now_iso,
    )
