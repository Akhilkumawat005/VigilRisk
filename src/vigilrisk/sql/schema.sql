-- Operational state & audit schema for VigilRisk (SQLite)

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS ingestion_batches (
    batch_id TEXT PRIMARY KEY,
    dataset_profile TEXT NOT NULL,
    source_name TEXT NOT NULL,
    schema_hash TEXT NOT NULL,
    total_rows INTEGER NOT NULL,
    accepted_rows INTEGER NOT NULL,
    quarantined_rows INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quarantined_records (
    quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL REFERENCES ingestion_batches(batch_id) ON DELETE CASCADE,
    row_index INTEGER NOT NULL,
    column_name TEXT NOT NULL,
    violation_type TEXT NOT NULL,
    detail TEXT NOT NULL,
    raw_snippet_redacted TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_quarantine_batch ON quarantined_records(batch_id);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES ingestion_batches(batch_id) ON DELETE CASCADE,
    dataset_profile TEXT NOT NULL,
    scenario_name TEXT NOT NULL,
    target_alpha REAL NOT NULL,
    train_rows INTEGER NOT NULL,
    calib_rows INTEGER NOT NULL,
    test_rows INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    feature_name TEXT NOT NULL,
    ks_stat REAL NOT NULL,
    ks_pvalue REAL NOT NULL,
    psi_score REAL NOT NULL,
    wasserstein_dist REAL NOT NULL,
    drift_severity TEXT NOT NULL,
    ref_mean REAL NOT NULL,
    cur_mean REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_drift_run ON drift_snapshots(run_id);

CREATE TABLE IF NOT EXISTS risk_alerts (
    alert_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    entity_hash TEXT NOT NULL,
    event_step INTEGER NOT NULL,
    event_timestamp TEXT NOT NULL,
    calibrated_prob REAL NOT NULL,
    risk_lower REAL NOT NULL,
    risk_upper REAL NOT NULL,
    raw_anomaly_score REAL NOT NULL,
    drift_context_flag INTEGER NOT NULL,
    suppressed_by_policy INTEGER NOT NULL,
    suppressed_reason TEXT,
    actual_label INTEGER NOT NULL,
    top_contributors_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open'
);

CREATE INDEX IF NOT EXISTS idx_alerts_run_status ON risk_alerts(run_id, status);

CREATE TABLE IF NOT EXISTS analyst_dispositions (
    disposition_id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT NOT NULL REFERENCES risk_alerts(alert_id) ON DELETE CASCADE,
    disposition_label TEXT NOT NULL,
    note_redacted TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_disp_alert ON analyst_dispositions(alert_id);
