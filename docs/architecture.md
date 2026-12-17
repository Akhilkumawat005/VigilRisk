# VigilRisk Architecture & Engineering Design

## 1. End-to-End Data & Modeling Flow

```mermaid
flowchart LR
    A["CSV / JSONL / Generator"] --> B["Schema Quarantine Gate (Pydantic + Bounds)"]
    B -- "Valid Rows" --> C["DuckDB Causal SQL Window Engine"]
    B -- "Violations" --> Q["SQLite Quarantine Ledger (PII Redacted)"]
    C -- "Zero-Copy Arrow" --> D["Polars Feature Matrix"]
    D --> E["Chronological Split (50% Train / 20% Calib / 30% Test)"]
    E --> F["Hybrid GLM + GBDT Pipeline (RobustScaler)"]
    F --> G["FrozenEstimator Calibration + CQR Bounds"]
    D --> H["KS / PSI / Wasserstein Drift Engine"]
    G --> I["Profile-Aware Noise Suppression & Triage"]
    H --> I
    I --> J["SQLite Operational Store + FastAPI + React Workbench"]
```

## 2. Why Each Architectural Decision Matters
1. **Strict Causal SQL Windows (`ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING`):** Every rolling mean, standard deviation, and lag delta in DuckDB depends exclusively on prior events within the same pseudonymized `entity_hash`, preventing temporal look-ahead leakage by construction.
2. **Schema Quarantine Gate Before Feature Engineering:** Malformed strings, `NaN`/`Inf`, missing fields, and out-of-range metrics are diverted into `quarantined_records` with sanitized PII-redacted snippets instead of silently poisoning rolling statistics or crashing downstream estimators.
3. **Hybrid Smooth + Non-Linear Ensemble (`LogisticRegression` + `HistGradientBoostingClassifier`):** Tree-only estimators clamp predictions flat when covariate shift pushes features past training ranges; combining a regularized GLM with a shallow regularized GBDT preserves extrapolation smoothness while capturing sharp threshold faults.
4. **Recency-Focused `FrozenEstimator` Calibration & Conformalized Quantile Regression (CQR):** Adapts calibration and uncertainty bounds to the recent calibration window using blended GBDT + linear `QuantileRegressor` bounds, keeping intervals tight on nominal events and wide on tail-risk bursts.
5. **Privacy-First Boundary:** Entity IDs are pseudonymized via keyed SHA-256 (`VIGILRISK_ENTITY_HASH_SALT`), PII/credentials/paths are masked prior to persistence, and optional Gemini API executive briefs transmit strictly anonymized aggregate metrics with `store=False`.
