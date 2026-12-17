# VigilRisk — Drift-Aware Quantitative Risk & Operational Anomaly Pipeline

**VigilRisk** is an end-to-end data collation, schema-quarantine, SQL feature engineering, probability calibration, conformal uncertainty, and drift-triage pipeline built with **Python, DuckDB, Polars, Scikit-learn, FastAPI, SQLite, Linux/Docker, and React (TypeScript)**.

Instead of evaluating uncalibrated outlier detectors on randomly shuffled data—where look-ahead scaling and stationary thresholds hide real-world alert fatigue—VigilRisk enforces strict chronological integrity, quantifies offline leakage inflation, separates permanent covariate shift from operational incidents, and pairs every prediction with finite-sample conformal bounds.

---

## Demo Video & Screenshots

![VigilRisk Interactive Workbench Walkthrough](docs/media/vigilrisk_demo.gif)

- **Full-Resolution 60s Video (`1440×900` H.264 Main MP4):** [Watch locally (`docs/media/vigilrisk_demo_60s.mp4`)](docs/media/vigilrisk_demo_60s.mp4) · [Browser stream / raw download on GitHub](docs/media/vigilrisk_demo_60s.mp4?raw=1)

> [!NOTE]
> GitHub strips `<video>` tags that reference repository files, so the animated walkthrough above (`docs/media/vigilrisk_demo.gif`) plays natively in both GitHub and local Markdown previews. To also embed a scrubbable HTML5 `<video>` player directly in GitHub's web view, drag and drop `docs/media/vigilrisk_demo_60s.mp4` into GitHub's README editor.

### Workbench Previews

![Out-of-Time Benchmarks and Calibration Curves](docs/media/01_benchmarks_overview.png)

<details>
<summary>View additional screenshots (Leakage Audit, Conformal Timelines, Drift Matrix & Triage Queue, Credit Risk PD × LGD × EAD)</summary>

| View | Preview |
| :--- | :--- |
| **Temporal Leakage Audit & Risk Brief** | ![Leakage Audit and Brief](docs/media/02_leakage_and_brief.png) |
| **Conformal Risk Probability Timeline** | ![Conformal Probability Timeline](docs/media/03_conformal_probability.png) |
| **Conformalized Quantile Regression (Severity)** | ![Conformal Severity CQR](docs/media/04_conformal_severity.png) |
| **Covariate Drift Matrix & Schema Quarantine** | ![Drift Matrix and Quarantine](docs/media/05_drift_and_quarantine.png) |
| **Feature Attribution & Analyst Triage Queue** | ![Triage Queue and Disposition](docs/media/06_triage_disposition.png) |
| **Credit Risk (`PD × LGD × EAD`) Regime Shock** | ![Credit Risk Domain](docs/media/07_credit_risk_pd_lgd_ead.png) |

</details>

## Key Engineering Capabilities

1. **Schema Quarantine Gate (`src/vigilrisk/ingestion.py`)**
   - Enforces typed column contracts, finite bounds, and ISO-8601 timestamps before SQL collation.
   - Isolates corrupted rows (sentinel negatives, `NaN`, type mutations, bad timestamps) into a SQLite dead-letter ledger (`quarantined_records`) with PII automatically redacted—never crashing or poisoning rolling SQL statistics.

2. **Causal DuckDB + Zero-Copy Polars Arrow Feature Store (`src/vigilrisk/features.py`)**
   - Computes rolling means, standard deviations, lag deltas, and congestion/leverage stress indices inside **DuckDB** using strictly causal window frames (`ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING`) partitioned by pseudonymized `entity_hash`.
   - Transfers query outputs via zero-copy Apache Arrow (`pl.from_arrow`) into **Polars**.

3. **Leakage-Free Modeling, Calibration & Conformal Bounds (`src/vigilrisk/modeling.py`)**
   - **Hybrid Base Ensemble:** Combines regularized `LogisticRegression` (smooth extrapolation under covariate drift) with `HistGradientBoostingClassifier` inside a scoped `Pipeline` fit strictly on the chronological training window.
   - **Probability Calibration (`FrozenEstimator` + `CalibratedClassifierCV`):** Uses Platt/Isotonic calibration on a recency-focused chronological calibration slice, evaluated via **Brier Score** and **10-bin Expected Calibration Error (ECE)**.
   - **Mondrian Conformal Classification Sets & Conformalized Quantile Regression (CQR):** Wraps predictions in distribution-free finite-sample intervals blending GBDT quantile trees with linear `QuantileRegressor` for drift-resilient severity bounds.
   - **Temporal Leakage Self-Audit:** Runs an explicit diagnostic comparing global-scaled shuffled `KFold` against purged `TimeSeriesSplit` on the identical pool to surface offline PR-AUC inflation.

4. **Multivariate Drift Diagnostics & Noise Suppression (`src/vigilrisk/drift.py`)**
   - Measures per-feature **Population Stability Index (PSI)**, **two-sample Kolmogorov-Smirnov (KS)** statistics, and **std-normalized Wasserstein distance** between training reference and evaluation windows.
   - Applies domain-appropriate suppression (2-of-3 persistence + cooldown burst coalescing for continuous operational telemetry; low-exposure conformal gating for credit risk) to cut false-positive noise.

5. **Interactive Workbench UI, Triage Persistence & Optional Gemini Briefings**
   - **React 19 + TypeScript + Vite Workbench (`frontend/`):** Interactive SVG Precision-Recall curves, Calibration Reliability diagrams, Conformal Risk Timelines, Drift & Quarantine Inspector, and Closed-Loop Analyst Triage Queue persisted in SQLite.
   - **Optional Gemini API Briefings (`src/vigilrisk/briefing.py`):** Uses `google-genai` Interactions API (`gemini-4-hydrogen`, `store=False`, structured JSON output) strictly over **PII-redacted** aggregate metrics when `GEMINI_API_KEY` is configured, falling back transparently to a deterministic quantitative narrative engine locally.

---

## Measured Benchmarks (Observed CLI Output)

> All runs include 4 injected schema violations cleanly quarantined prior to SQL feature engineering (`target_alpha = 0.10`, `seed = 42`).

### 1. Operational Telemetry (`ops_telemetry` / `drift_and_burst`, `n = 3,600`)
*Empirical Severity CQR Coverage: `94.1%` | Conformal Classification Coverage: `100.0%` | Leakage Gap: `+0.0000`*

| Model / Strategy | PR-AUC | Brier ↓ | ECE ↓ | Recall@5%FPR | Actionable / Raw Alerts | Noise Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Z-Score Threshold | 0.7903 | 0.1021 | 0.2726 | 100.0% | 128 / 128 | 0.0% |
| Uncalibrated IsolationForest | 0.7913 | 0.2262 | 0.4606 | 100.0% | 566 / 566 | 0.0% |
| Uncalibrated Tree/Ensemble | 1.0000 | 0.0002 | 0.0053 | 100.0% | 32 / 32 | 0.0% |
| **VigilRisk Calibrated + Conformal** | **1.0000** | **0.0002** | **0.0036** | **100.0%** | **16 / 32** | **97.2%** |

### 2. Quantitative Credit & Exposure Loss (`credit_risk` / `regime_shock`, `n = 3,000`)
*Empirical Severity CQR Coverage: `81.2%` | Conformal Classification Coverage: `89.99%` | Leakage Gap: `+0.0098`*

| Model / Strategy | PR-AUC | Brier ↓ | ECE ↓ | Recall@5%FPR | Actionable / Raw Alerts | Noise Reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Z-Score Threshold | 0.7005 | 0.2191 | 0.0746 | 19.1% | 398 / 398 | 0.0% |
| Uncalibrated IsolationForest | 0.7270 | 0.2325 | 0.1072 | 22.2% | 342 / 342 | 14.1% |
| Uncalibrated Tree/Ensemble | 0.7692 | 0.2073 | 0.1037 | 31.8% | 284 / 284 | 0.0% |
| **VigilRisk Calibrated + Conformal** | **0.7692** | **0.2064** | **0.0956** | **31.8%** | **335 / 349** | **15.8%** |

---

## Repository Structure

```text
vigilrisk/
├── .github/workflows/ci.yml    # GitHub Actions (ruff, mypy, pytest, tsc, vitest, vite build)
├── .env.example                # Safe environment variable template
├── Dockerfile                  # Multi-stage Linux container (non-root appuser, ${PORT:-8000})
├── docker-compose.yml          # One-command container deployment
├── render.yaml                 # Render Blueprint for one-click Docker web service deploy
├── examples/                   # Ready-to-ingest sample CSV batch with schema corruptions
├── pyproject.toml              # Python dependencies, ruff, mypy, pytest config
├── docs/
│   ├── architecture.md         # System flow and design rationale
│   └── media/                  # Auto-playing README GIF, 60s H.264 MP4 & PNG captures
├── SECURITY.md                 # Threat model, PII boundary, and disclosure policy
├── src/vigilrisk/
│   ├── api.py                  # Hardened FastAPI server + static UI mount
│   ├── briefing.py             # Gemini API (optional) + deterministic risk brief engine
│   ├── cli.py                  # Typer CLI (run-benchmark, ingest-file, serve)
│   ├── config.py               # Workspace-independent runtime config & path guard
│   ├── datasets.py             # Deterministic generators & CSV/JSONL parser
│   ├── drift.py                # KS, PSI, and Wasserstein drift metrics
│   ├── features.py             # DuckDB causal SQL window engine -> Polars Arrow
│   ├── ingestion.py            # Schema Quarantine Gate
│   ├── modeling.py             # Hybrid ensemble, FrozenEstimator calibration, CQR & benchmarks
│   ├── pipeline.py             # End-to-end orchestrator & Markdown report exporter
│   ├── privacy.py              # Entity SHA-256 pseudonymization & PII regex redaction
│   ├── sql/schema.sql          # SQLite operational & audit schema
│   └── storage.py              # Parameterized SQLite persistence
├── frontend/                   # React 19 + TypeScript + Vite + Tailwind CSS workbench
└── tests/                      # Security, causal leakage, CLI, and E2E API test suites
```

---

## Quick Start

### 1. Local Python & Frontend Setup

```bash
# 1. Create and activate an isolated Python (>=3.10) environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

# 2. Install VigilRisk with dev & optional Gemini SDK dependencies
pip install -e ".[dev,gemini]"

# 3. Build the interactive React workbench
cd frontend
npm install
npm run build
cd ..
```

### 2. Configure Environment (Optional)

```bash
cp .env.example .env
# Optional: set GEMINI_API_KEY in .env to enable Gemini 4 Hydrogen briefings.
# Leave unset to run 100% locally via the deterministic brief engine.
```

### 3. Run via CLI or Launch the Web Workbench

```bash
# Run a reproducible benchmark and export a Markdown report
vigilrisk run-benchmark --profile ops_telemetry --scenario drift_and_burst --n-rows 3600 --report-out data/runtime/report.md

# Ingest the included sample CSV batch through the Schema Quarantine Gate
vigilrisk ingest-file examples/sample_ops_telemetry.csv --profile ops_telemetry

# Serve the API + interactive workbench UI on http://127.0.0.1:8000
vigilrisk serve --host 127.0.0.1 --port 8000
```

### 4. Run with Docker (Linux Container)

```bash
docker compose up --build
```

### 5. Deploy Live on Render

VigilRisk includes a [render.yaml](render.yaml) Blueprint configured for Render's Docker runtime (`healthCheckPath: /api/health`, dynamic `$PORT`, auto-generated `VIGILRISK_ENTITY_HASH_SALT`, and `VIGILRISK_SEED_ROWS=1800` sized for `512 MB` free-tier startup):

1. Push the repository to GitHub.
2. In Render, click **New → Blueprint** and select your repository (or create a **Web Service** with **Runtime: Docker**).
3. Optionally add `GEMINI_API_KEY` in Render Environment Variables to enable Gemini 4 Hydrogen briefings.
4. *(Optional)* Attach a persistent Render Disk mounted at `/app/data/runtime` if you want uploaded CSV runs and triage dispositions persisted across restarts; otherwise cold boots auto-seed showcase runs cleanly.

---

## Testing & Quality Verification

```bash
# Python lint, strict type-checking, and pytest coverage suite
ruff check src tests
mypy src
pytest --cov=vigilrisk --cov-report=term-missing

# Frontend TypeScript check, Vitest, and production build
cd frontend
npm run build
npm test
```

---

## API Overview

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status & Gemini configuration check |
| `GET` | `/api/profiles` | Supported dataset profiles and scenarios |
| `GET` | `/api/runs` | List persisted benchmark runs from SQLite |
| `GET` | `/api/runs/{run_id}` | Full run metrics, curves, drift matrix, quarantine log, and alerts |
| `POST` | `/api/runs/execute` | Execute a new parameterized benchmark run |
| `POST` | `/api/runs/upload` | Upload `.csv`/`.jsonl`/`.json` through the Schema Quarantine Gate |
| `POST` | `/api/alerts/{alert_id}/disposition` | Persist analyst triage disposition & update empirical precision |
| `POST` | `/api/runs/{run_id}/brief` | Synthesize PII-redacted structured risk briefing |
| `GET` | `/api/runs/{run_id}/report.md` | Download Markdown benchmark report |

---

## Security & Privacy Summary
- **Workspace Independence:** All paths resolve dynamically relative to the repository root (`resolve_contained_path` rejects `../` traversal).
- **Privacy First:** Entity identifiers are pseudonymized via keyed SHA-256 (`VIGILRISK_ENTITY_HASH_SALT`), sensitive text fields are scrubbed prior to persistence, and external AI calls are strictly opt-in over aggregate metrics only.
- **HTTP & Upload Hardening:** FastAPI enforces strict CSP (`default-src 'self'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, per-IP sliding-window rate limits, upload byte/row caps, and parameterized SQLite queries. See [SECURITY.md](SECURITY.md).

## Known Limitations
- **Covariate Shift Exchangeability:** Conformal Prediction assumes approximate local exchangeability within the recent calibration window; extreme sudden step-changes larger than anything observed during calibration can reduce empirical coverage until analyst feedback or a fresh calibration window arrives.
- **Batch Execution Scope:** Designed for high-throughput batch/micro-batch SQL collation (`<= 250,000` rows per upload); sub-millisecond streaming event buses (e.g., Kafka/Flink) are intentionally out of scope to keep single-node deployment dependency-light.
- **External Benchmark File Mapping:** Custom CSV/JSONL uploads must conform to either the `ops_telemetry` or `credit_risk` schema contract (`entity_id`, `event_timestamp`, `is_anomaly`, `severity_loss`, and profile features).
