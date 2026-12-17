# Changelog

## 0.1.0 — Initial Public Release Candidate
- Implemented Schema Quarantine Gate isolating malformed/type-drifted records with automatic PII redaction prior to SQL collation.
- Built DuckDB parameterized causal SQL window feature store (`ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING`) with zero-copy Apache Arrow export to Polars.
- Implemented leakage-free chronological splits, `FrozenEstimator` probability calibration (`CalibratedClassifierCV`), Conformalized Quantile Regression (CQR) loss bounds, and temporal data-leakage audit (`TimeSeriesSplit` vs. shuffled `KFold`).
- Added multivariate covariate drift analyzer (`KS`, `PSI`, normalized `Wasserstein`) and profile-aware alert noise suppression.
- Built FastAPI backend with SQLite operational persistence, security headers, rate limiting, Markdown report export, and optional PII-redacted Gemini Interactions API brief synthesis with local deterministic fallback.
- Built responsive dark/light React 19 + TypeScript workbench with interactive SVG Precision-Recall, Calibration Reliability, Conformal Interval Timeline, Drift/Quarantine Inspector, and Closed-Loop Analyst Triage Queue.
- Added automated `pytest` + `vitest` suites, `Dockerfile`, `docker-compose.yml`, and GitHub Actions CI.
