"""SQLite operational persistence for batches, quarantine, runs, drift, alerts, and dispositions."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vigilrisk.config import PROJECT_ROOT
from vigilrisk.ingestion import IngestionResult
from vigilrisk.privacy import redact_pii

_SCHEMA_PATH = Path(__file__).resolve().parent / "sql" / "schema.sql"


class OperationalStore:
    """Thread-safe parameterized SQLite persistence wrapper."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)

    def save_ingestion(self, result: IngestionResult) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_batches (
                    batch_id, dataset_profile, source_name, schema_hash,
                    total_rows, accepted_rows, quarantined_rows, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.batch_id,
                    result.dataset_profile,
                    result.source_name,
                    result.schema_hash,
                    result.total_rows,
                    result.accepted_rows,
                    result.quarantined_rows,
                    result.created_at,
                ),
            )
            if result.quarantine_entries:
                conn.executemany(
                    """
                    INSERT INTO quarantined_records (
                        batch_id, row_index, column_name, violation_type,
                        detail, raw_snippet_redacted, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            result.batch_id,
                            entry.row_index,
                            entry.column_name,
                            entry.violation_type,
                            entry.detail,
                            entry.raw_snippet_redacted,
                            result.created_at,
                        )
                        for entry in result.quarantine_entries
                    ],
                )

    def save_run_bundle(
        self,
        run_id: str,
        batch_id: str,
        dataset_profile: str,
        scenario_name: str,
        target_alpha: float,
        train_rows: int,
        calib_rows: int,
        test_rows: int,
        metrics: dict[str, Any],
        summary: dict[str, Any],
        drift_rows: list[dict[str, Any]],
        alert_rows: list[dict[str, Any]],
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_runs (
                    run_id, batch_id, dataset_profile, scenario_name,
                    target_alpha, train_rows, calib_rows, test_rows,
                    metrics_json, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    batch_id,
                    dataset_profile,
                    scenario_name,
                    target_alpha,
                    train_rows,
                    calib_rows,
                    test_rows,
                    json.dumps(metrics),
                    json.dumps(summary),
                    created_at,
                ),
            )
            if drift_rows:
                conn.executemany(
                    """
                    INSERT INTO drift_snapshots (
                        run_id, feature_name, ks_stat, ks_pvalue, psi_score,
                        wasserstein_dist, drift_severity, ref_mean, cur_mean
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            run_id,
                            d["feature_name"],
                            d["ks_stat"],
                            d["ks_pvalue"],
                            d["psi_score"],
                            d["wasserstein_dist"],
                            d["drift_severity"],
                            d["ref_mean"],
                            d["cur_mean"],
                        )
                        for d in drift_rows
                    ],
                )
            if alert_rows:
                conn.executemany(
                    """
                    INSERT INTO risk_alerts (
                        alert_id, run_id, entity_hash, event_step, event_timestamp,
                        calibrated_prob, risk_lower, risk_upper, raw_anomaly_score,
                        drift_context_flag, suppressed_by_policy, suppressed_reason,
                        actual_label, top_contributors_json, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            a["alert_id"],
                            run_id,
                            a["entity_hash"],
                            a["event_step"],
                            a["event_timestamp"],
                            a["calibrated_prob"],
                            a["risk_lower"],
                            a["risk_upper"],
                            a["raw_anomaly_score"],
                            int(bool(a["drift_context_flag"])),
                            int(bool(a["suppressed_by_policy"])),
                            a["suppressed_reason"],
                            int(a["actual_label"]),
                            json.dumps(a["top_contributors"]),
                            a.get("status", "open"),
                        )
                        for a in alert_rows
                    ],
                )

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.run_id, r.batch_id, r.dataset_profile, r.scenario_name,
                       r.target_alpha, r.train_rows, r.calib_rows, r.test_rows,
                       r.metrics_json, r.created_at,
                       b.total_rows, b.accepted_rows, b.quarantined_rows, b.source_name
                FROM model_runs r
                JOIN ingestion_batches b ON b.batch_id = r.batch_id
                ORDER BY r.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["metrics"] = json.loads(item.pop("metrics_json"))
            out.append(item)
        return out

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            run = conn.execute(
                """
                SELECT r.*, b.source_name, b.schema_hash, b.total_rows,
                       b.accepted_rows, b.quarantined_rows
                FROM model_runs r
                JOIN ingestion_batches b ON b.batch_id = r.batch_id
                WHERE r.run_id = ?
                """,
                (run_id,),
            ).fetchone()
            if run is None:
                return None

            quarantine = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT quarantine_id, row_index, column_name, violation_type,
                           detail, raw_snippet_redacted, created_at
                    FROM quarantined_records
                    WHERE batch_id = ?
                    ORDER BY row_index ASC
                    LIMIT 100
                    """,
                    (run["batch_id"],),
                ).fetchall()
            ]
            drift = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT feature_name, ks_stat, ks_pvalue, psi_score,
                           wasserstein_dist, drift_severity, ref_mean, cur_mean
                    FROM drift_snapshots
                    WHERE run_id = ?
                    ORDER BY psi_score DESC
                    """,
                    (run_id,),
                ).fetchall()
            ]
            alerts = []
            for r in conn.execute(
                """
                SELECT alert_id, entity_hash, event_step, event_timestamp,
                       calibrated_prob, risk_lower, risk_upper, raw_anomaly_score,
                       drift_context_flag, suppressed_by_policy, suppressed_reason,
                       actual_label, top_contributors_json, status
                FROM risk_alerts
                WHERE run_id = ?
                ORDER BY calibrated_prob DESC, event_step ASC
                LIMIT 250
                """,
                (run_id,),
            ).fetchall():
                item = dict(r)
                item["drift_context_flag"] = bool(item["drift_context_flag"])
                item["suppressed_by_policy"] = bool(item["suppressed_by_policy"])
                item["top_contributors"] = json.loads(item.pop("top_contributors_json"))
                alerts.append(item)

        payload = dict(run)
        payload["metrics"] = json.loads(payload.pop("metrics_json"))
        payload["summary"] = json.loads(payload.pop("summary_json"))
        payload["quarantine"] = quarantine
        payload["drift"] = drift
        payload["alerts"] = alerts
        payload["project_root_mode"] = str(PROJECT_ROOT.name)
        return payload

    def record_disposition(
        self, alert_id: str, disposition_label: str, note: str
    ) -> dict[str, Any] | None:
        valid_labels = {"confirmed_anomaly", "false_positive", "benign_drift"}
        if disposition_label not in valid_labels:
            raise ValueError(f"disposition_label must be one of {sorted(valid_labels)}")

        clean_note = redact_pii(note.strip())[:500]
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            alert = conn.execute(
                "SELECT alert_id, run_id FROM risk_alerts WHERE alert_id = ?",
                (alert_id,),
            ).fetchone()
            if alert is None:
                return None
            conn.execute(
                """
                INSERT INTO analyst_dispositions (
                    alert_id, disposition_label, note_redacted, created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (alert_id, disposition_label, clean_note, now_iso),
            )
            conn.execute(
                "UPDATE risk_alerts SET status = ? WHERE alert_id = ?",
                (disposition_label, alert_id),
            )
            stats_rows = conn.execute(
                """
                SELECT status, COUNT(*) as cnt
                FROM risk_alerts
                WHERE run_id = ? AND suppressed_by_policy = 0
                GROUP BY status
                """,
                (alert["run_id"],),
            ).fetchall()

        counts = {r["status"]: int(r["cnt"]) for r in stats_rows}
        confirmed = counts.get("confirmed_anomaly", 0)
        false_pos = counts.get("false_positive", 0)
        benign = counts.get("benign_drift", 0)
        reviewed = confirmed + false_pos + benign
        empirical_precision = round(confirmed / reviewed, 4) if reviewed > 0 else None

        return {
            "alert_id": alert_id,
            "run_id": alert["run_id"],
            "status": disposition_label,
            "note_redacted": clean_note,
            "reviewed_count": reviewed,
            "counts": counts,
            "empirical_precision": empirical_precision,
            "updated_at": now_iso,
        }
