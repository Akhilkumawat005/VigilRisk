# VigilRisk — Drift-Aware Quantitative Risk & Operational Anomaly Pipeline

**VigilRisk** is an end-to-end data collation, schema-quarantine, causal SQL feature engineering, probability calibration, conformal uncertainty, and drift-triage pipeline built with **Python, DuckDB, Polars, Scikit-learn, FastAPI, SQLite, Linux/Docker, and React 19 (TypeScript)**.

Instead of evaluating uncalibrated outlier detectors on randomly shuffled data—where look-ahead scaling and stationary thresholds hide real-world alert fatigue—VigilRisk enforces strict chronological integrity, quantifies offline leakage inflation, separates permanent covariate shift from operational incidents, and pairs every prediction with finite-sample conformal bounds.

---

## Problem Statement

Conventional anomaly and quantitative risk pipelines routinely fail when promoted from static notebooks to live telemetry or financial loss tapes:

1. **Temporal Data Leakage:** Fitting scalers globally or evaluating with shuffled `KFold` cross-validation leaks future operating regimes into training folds, artificially inflating offline Precision–Recall scores.
2. **Silent Schema Corruption:** Sentinel negatives, `NaN`/`Inf` values, bad timestamps, and type mutations silently distort rolling means/variances or crash batch jobs.
3. **Uncalibrated Risk Scores & Alert Fatigue:** Raw `IsolationForest` scores and static Z-score thresholds fire incessantly during harmless regime shifts while giving poorly calibrated incident probabilities and zero uncertainty intervals for expected severity loss.

**VigilRisk solves these root causes** by quarantining malformed rows before SQL collation, computing strictly causal DuckDB window features over pseudonymized entities, calibrating a smooth + non-linear ensemble on recent chronological slices, attaching distribution-free Mondrian conformal classification sets and Conformalized Quantile Regression (CQR) loss bounds, and persisting closed-loop analyst dispositions in SQLite.

---

## Demo Video & Screenshots

![VigilRisk Interactive Workbench Walkthrough](docs/media/vigilrisk_demo.gif)

- **Full-Resolution 60s Video (`1440×900` H.264 Main MP4):** [Watch locally (`docs/media/vigilrisk_demo_60s.mp4`)](docs/media/vigilrisk_demo_60s.mp4) · [Browser stream / raw download on GitHub](docs/media/vigilrisk_demo_60s.mp4?raw=1)

> [!NOTE]
> GitHub strips `<video>` tags that reference files inside a repository, so the animated walkthrough above (`docs/media/vigilrisk_demo.gif`) renders and loops natively in both GitHub and local Markdown previews. If you also want a scrubbable HTML5 `<video>` player in GitHub's web view, edit `README.md` on GitHub and drag-and-drop `docs/media/vigilrisk_demo_60s.mp4` into the editor.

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

---

## Key Engineering Capabilities

1. **Schema Quarantine Gate (`src/vigilrisk/ingestion.py`)**
   - Enforces typed column contracts, finite bounds, and ISO-8601 timestamps before SQL collation.
   - Isolates corrupted rows (sentinel negatives, `NaN`, type mutations, bad timestamps, out-of-range metrics) into a SQLite dead-letter ledger (`quarantined_records`) with PII automatically redacted—never crashing or poisoning rolling SQL statistics.

2. **Causal DuckDB + Zero-Copy Polars Arrow Feature Store (`src/vigilrisk/features.py`)**
   - Computes rolling means, standard deviations, lag deltas, and congestion/leverage stress indices inside **DuckDB** using strictly causal window frames (`ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING`) partitioned by keyed SHA-256 `entity_hash`.
   - Transfers query outputs via zero-copy Apache Arrow (`pl.from_arrow`) into **Polars**.

3. **Leakage-Free Modeling, Calibration & Conformal Bounds (`src/vigilrisk/modeling.py`)**
   - **Hybrid Base Ensemble:** Combines regularized `LogisticRegression` (smooth extrapolation under covariate drift) with `HistGradientBoostingClassifier` inside a scoped `Pipeline` fit strictly on the chronological training window.
   - **Probability Calibration (`FrozenEstimator` + `CalibratedClassifierCV`):** Fits Platt/Isotonic calibration on a recency-focused chronological calibration slice, evaluated via **Brier Score** and **10-bin Expected Calibration Error (ECE)**.
   - **Mondrian Conformal Sets & Conformalized Quantile Regression (CQR):** Produces finite-sample classification prediction sets and loss-severity intervals blending GBDT quantile trees with linear `QuantileRegressor` for drift resilience.
   - **Temporal Leakage Self-Audit:** Compares global-scaled shuffled `KFold` against purged `TimeSeriesSplit` on the same labeled pool to surface artificial PR-AUC inflation.

4. **Multivariate Drift Diagnostics & Noise Suppression (`src/vigilrisk/drift.py`)**
   - Measures per-feature **Population Stability Index (PSI)**, **two-sample Kolmogorov-Smirnov (KS)** statistics, and **std-normalized Wasserstein distance** between training reference and evaluation windows.
   - Applies profile-aware alert suppression (2-of-3 persistence + burst cooldown coalescing for continuous operational telemetry; low-exposure conformal gating for credit risk) to cut false-positive noise.

5. **Interactive Workbench UI, Triage Persistence & Optional Gemini Briefings**
   - **React 19 + TypeScript + Vite Workbench (`frontend/`):** Interactive SVG Precision–Recall curves, Calibration Reliability diagrams, Conformal Risk Timelines (Probability & CQR Loss modes), Covariate Drift & Dead-Letter Quarantine Inspector, and Closed-Loop Analyst Triage Queue persisted in SQLite.
   - **Optional Gemini API Briefings (`src/vigilrisk/briefing.py`):** Uses the `google-genai` Interactions API (`gemini-4-hydrogen`, `store=False`, structured JSON output) strictly over **PII-redacted** aggregate metrics when `GEMINI_API_KEY` is configured, falling back transparently to a local deterministic narrative engine.

---

## Technology Stack

| Layer | Technologies | Purpose |
| :--- | :--- | :--- |
| **Ingestion & Privacy** | Python (`>=3.10`), Pydantic (`>=2.9`), regex redaction, keyed SHA-256 | Typed Schema Quarantine Gate, entity pseudonymization, path containment |
| **SQL & Analytical Prep** | DuckDB (`>=1.1`), Polars (`>=1.15`), PyArrow (`>=17.0`) | Strict causal SQL window features (`ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING`) & zero-copy Arrow bridge |
| **ML & Statistical Risk** | Scikit-learn (`>=1.6`), NumPy, SciPy | Hybrid GLM + HGB ensemble, `FrozenEstimator` calibration, Mondrian conformal sets, CQR severity intervals, KS/PSI/Wasserstein drift |
| **API & Persistence** | FastAPI (`>=0.115`), Uvicorn, Pydantic Settings, SQLite (`sql/schema.sql`), Typer + Rich | Parameterized persistence, rate-limited REST API, CLI workflows, static SPA serving |
| **Frontend Workbench** | React 19 (`^19.0`), TypeScript (`^5.7`), Vite (`^6.0`), Tailwind CSS v4 (`^4.0`), Lucide Icons, Vitest | Interactive SVG benchmarks, conformal timelines, drift/quarantine inspection, triage queue |
| **Container & CI/CD** | Docker (`node:22-alpine` + `python:3.11-slim`), Docker Compose, Render (`render.yaml`), GitHub Actions | Reproducible builds, automated secret scan, `ruff`, `mypy --strict`, `pytest`, `vitest`, `npm audit`, `pip-audit` |
| **AI Synthesis (Optional)** | `google-genai` (`>=1.0`, `gemini-4-hydrogen`) | Opt-in executive risk summaries over redacted aggregate metrics (`GEMINI_API_KEY` optional) |

---

## Architecture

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

For design rationale behind every stage (window causality, smooth/tree ensembling under shift, recency calibration, and privacy trust boundaries), see [docs/architecture.md](docs/architecture.md).

---

## Repository Structure

```text
vigilrisk/
├── .github/workflows/ci.yml    # GitHub Actions (secret hygiene, ruff, mypy, pytest, pip-audit, npm audit, vitest, Docker)
├── .dockerignore               # Excludes local caches, .venv, .env, and runtime artifacts from Docker builds
├── .env.example                # Safe environment variable template
├── CHANGELOG.md                # Release notes and implemented milestones
├── CONTRIBUTING.md             # Contributor setup and PR verification gates
├── Dockerfile                  # Multi-stage Linux container (non-root appuser, ${PORT:-8000})
├── docker-compose.yml          # One-command container deployment with named runtime volume
├── render.yaml                 # Render Blueprint for free-tier Docker web service deployment
├── pyproject.toml              # Python dependencies, CLI entry point (`vigilrisk`), ruff, mypy, pytest config
├── SECURITY.md                 # Threat model, PII privacy boundary, and responsible disclosure policy
├── docs/
│   ├── architecture.md         # System flow and engineering design rationale
│   └── media/                  # Auto-playing README GIF, 60s H.264 MP4 & PNG workbench captures
├── examples/
│   └── sample_ops_telemetry.csv # Ready-to-ingest sample batch with injected schema violations
├── src/vigilrisk/
│   ├── api.py                  # Hardened FastAPI server, rate limiting, security headers, SPA static mount
│   ├── briefing.py             # Optional Gemini Interactions brief + deterministic fallback engine
│   ├── cli.py                  # Typer CLI (run-benchmark, ingest-file, serve)
│   ├── config.py               # Workspace-independent runtime config & path-traversal guard
│   ├── datasets.py             # Deterministic benchmark generators & CSV/JSONL parser
│   ├── drift.py                # KS, PSI, and normalized Wasserstein drift diagnostics
│   ├── features.py             # DuckDB causal SQL window engine -> Polars Arrow
│   ├── ingestion.py            # Schema Quarantine Gate
│   ├── modeling.py             # Hybrid ensemble, FrozenEstimator calibration, CQR bounds & leakage audit
│   ├── pipeline.py             # End-to-end pipeline orchestrator & Markdown report exporter
│   ├── privacy.py              # Entity SHA-256 pseudonymization & PII/secret/path regex redaction
│   ├── sql/schema.sql          # SQLite schema (runs, benchmarks, drift, quarantined_records, alerts)
│   └── storage.py              # Parameterized SQLite operational store
├── frontend/                   # React 19 + TypeScript + Vite + Tailwind CSS v4 workbench
│   ├── src/                    # Components, API client, TypeScript contracts, and Vitest suite
│   ├── package.json            # Scripts (`dev`, `build`, `preview`, `test`, `typecheck`)
│   └── vite.config.ts          # Vite configuration proxying `/api` to `http://127.0.0.1:8000`
└── tests/                      # CLI, leakage/calibration, E2E pipeline, and security/quarantine test suites
```

---

## Prerequisites

- **Local Development (Source Build):**
  - **Python `>= 3.10`** (tested on Python `3.10.11`; Docker container and CI run Python `3.11`)
  - **Node.js `>= 20` / `22 LTS`** and **`npm`** (CI runs Node `22`; Dockerfile builds frontend on `node:22-alpine`)
  - **Git**
- **Containerized Run (Optional):**
  - **Docker Engine / Docker Desktop** with **Docker Compose** (no local Python or Node installation needed)
- **Optional Cloud AI Briefings:**
  - **Google Gemini API Key** (`GEMINI_API_KEY`). Completely optional—leave unset to run 100% locally via the deterministic quantitative briefing engine.

---

## Installation

### Windows (PowerShell)

```powershell
git clone https://github.com/Akhilkumawat005/VigilRisk.git
cd VigilRisk

# 1. Create and activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install VigilRisk, dev tools, and optional Gemini SDK
pip install -e ".[dev,gemini]"

# 3. Build the interactive React workbench
cd frontend
npm install
npm run build
cd ..
```

### Linux / macOS (Bash)

```bash
git clone https://github.com/Akhilkumawat005/VigilRisk.git
cd VigilRisk

# 1. Create and activate Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install VigilRisk, dev tools, and optional Gemini SDK
pip install -e ".[dev,gemini]"

# 3. Build the interactive React workbench
cd frontend
npm install
npm run build
cd ..
```

---

## Environment Configuration

Copy `.env.example` to `.env` for local overrides (`.env` is gitignored; never commit real secrets):

```bash
cp .env.example .env
```

All settings below load automatically from `.env` or process environment variables via `src/vigilrisk/config.py`:

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `VIGILRISK_ENV` | `development` | Environment label (`development` \| `production`); triggers startup salt warning in `production` if placeholder is unchanged |
| `VIGILRISK_HOST` | `127.0.0.1` | Default server bind host |
| `VIGILRISK_PORT` | `8000` | Default settings port (`1`–`65535`); Docker startup uses `${PORT:-8000}` |
| `VIGILRISK_DATA_DIR` | `data/runtime` | Runtime artifact directory (relative paths resolve against repository root) |
| `VIGILRISK_SQLITE_PATH` | `data/runtime/vigilrisk_ops.db` | SQLite operational database path |
| `VIGILRISK_DUCKDB_PATH` | `data/runtime/vigilrisk_analytics.duckdb` | DuckDB analytical store path |
| `VIGILRISK_ENTITY_HASH_SALT` | `vigilrisk-local-dev-salt-change-in-prod` | Secret salt for keyed SHA-256 `entity_id` pseudonymization (set 32+ random chars in production) |
| `VIGILRISK_MAX_UPLOAD_BYTES` | `5242880` (5 MiB) | Maximum multipart upload file size (`1024`–`52428800` bytes) |
| `VIGILRISK_MAX_UPLOAD_ROWS` | `250000` | Maximum records parsed per CSV/JSONL/JSON upload (`10`–`2000000`) |
| `VIGILRISK_CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated allowed CORS origins (`RENDER_EXTERNAL_URL` is appended automatically when set) |
| `VIGILRISK_TRUST_PROXY` | `false` | Set `true` behind trusted reverse proxies (e.g. Render) so rate limiting uses `X-Forwarded-For` |
| `VIGILRISK_SEED_ROWS` | `3600` | Number of synthetic benchmark rows seeded on empty database startup (`300`–`50000`; `1800` in `render.yaml`) |
| `GEMINI_API_KEY` | *(unset)* | Optional Gemini API key; leave blank to run 100% locally via deterministic brief synthesis |
| `VIGILRISK_GEMINI_MODEL` | `gemini-4-hydrogen` | Gemini model ID used when `GEMINI_API_KEY` is configured |

---

## Execution Instructions

### 1. CLI Workflows (`vigilrisk`)

With the virtual environment activated (or via `.\.venv\Scripts\vigilrisk.exe` on Windows / `./.venv/bin/vigilrisk` on Linux/macOS):

```bash
# Run a reproducible synthetic benchmark and export a Markdown report
vigilrisk run-benchmark --profile ops_telemetry --scenario drift_and_burst --n-rows 3600 --alpha 0.10 --seed 42 --report-out data/runtime/report.md

# Run the Credit Loss (PD x LGD x EAD) benchmark and emit JSON metrics
vigilrisk run-benchmark --profile credit_risk --scenario regime_shock --n-rows 3000 --json-out

# Ingest the included sample CSV batch (or any relative CSV/JSONL/JSON file inside the repo)
vigilrisk ingest-file examples/sample_ops_telemetry.csv --profile ops_telemetry

# Serve the FastAPI backend + built React workbench UI
vigilrisk serve --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. On an empty database, the server automatically seeds showcase `ops_telemetry` (`drift_and_burst`) and `credit_risk` (`regime_shock`) runs on startup.

### 2. Custom File Schema Contracts (`.csv`, `.jsonl`, `.json`)

Files uploaded via the UI (`POST /api/runs/upload`) or `vigilrisk ingest-file` must stay within `VIGILRISK_MAX_UPLOAD_BYTES` (default `5 MiB`) and conform to one of the two typed contracts defined in `src/vigilrisk/datasets.py` (`is_anomaly` in `{0, 1}`, ISO-8601 `event_timestamp`). Malformed rows are safely diverted into SQLite `quarantined_records`.

- **`ops_telemetry` required columns:** `entity_id`, `event_timestamp`, `cpu_util` (`0`–`100`), `mem_pressure` (`0`–`100`), `io_wait_ms` (`0`–`10000`), `net_drop_rate` (`0`–`1`), `p99_latency_ms` (`0.1`–`60000`), `queue_depth` (`0`–`50000`), `error_rate` (`0`–`1`), `is_anomaly` (`0`/`1`), `severity_loss` (`0`–`1000000`).
- **`credit_risk` required columns:** `entity_id`, `event_timestamp`, `income_k` (`1`–`10000`), `loan_amount_k` (`0.1`–`5000`), `interest_rate` (`0.5`–`60`), `dti_ratio` (`0`–`150`), `revolving_util` (`0`–`150`), `delinquency_24m` (`0`–`50`), `ead_amount` (`10`–`5000000`), `is_anomaly` (`0`/`1`), `severity_loss` (`0`–`5000000`).

See [examples/sample_ops_telemetry.csv](examples/sample_ops_telemetry.csv) for a ready-to-run input batch containing valid rows plus intentional schema corruptions.

### 3. Hot-Reload Development Mode (2 Terminals)

```bash
# Terminal 1 — FastAPI API server (:8000)
vigilrisk serve --host 127.0.0.1 --port 8000

# Terminal 2 — Vite React dev server (:5173, proxies /api -> :8000)
cd frontend
npm run dev
```

Open **http://127.0.0.1:5173**.

### 4. Run with Docker (Linux Container)

```bash
docker compose up --build
```

Runs the multi-stage non-root container (`node:22-alpine` frontend build -> `python:3.11-slim` runtime) with named volume persistence (`vigilrisk_data:/app/data/runtime`) and built-in `/api/health` Docker healthcheck. Open **http://127.0.0.1:8000**.

### 5. Deploy Live on Render

VigilRisk includes a [render.yaml](render.yaml) Blueprint tuned for Render's Docker runtime (`healthCheckPath: /api/health`, dynamic `${PORT:-8000}`, auto-generated `VIGILRISK_ENTITY_HASH_SALT`, `VIGILRISK_TRUST_PROXY=true`, and `VIGILRISK_SEED_ROWS=1800` for `512 MB` free-tier startup):

1. Push the repository to GitHub.
2. In Render, click **New → Blueprint** and connect your GitHub repository (or create a **Web Service** with **Runtime: Docker**).
3. *(Optional)* Add `GEMINI_API_KEY` in Render Environment Variables to enable Gemini 4 Hydrogen risk briefings.
4. *(Optional)* Attach a persistent Render Disk mounted at `/app/data/runtime` if you want uploaded batches and analyst dispositions retained across deploys/restarts.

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

## Testing & Quality Verification

```bash
# Python lint + security rules, strict type checking, tests & coverage, vulnerability audit
ruff check src tests
mypy src
pytest --cov=vigilrisk --cov-report=term-missing
pip-audit

# Frontend TypeScript check, vulnerability audit, Vitest suite & production build
cd frontend
npm run typecheck
npm audit --audit-level=high
npm test
npm run build
cd ..
```

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs 4 automated jobs on every push and pull request (`contents: read` minimal token permissions):
1. `secret-hygiene-scan` — blocks tracked `.env` / `.db` / `.duckdb` / private keys and scans source/docs for leaked tokens or host paths.
2. `python-qa` — runs `ruff`, `mypy`, `pytest --cov`, CLI benchmark + CSV ingestion smoke checks, and `pip-audit`.
3. `frontend-qa` — runs `npm ci`, `npm audit --audit-level=high`, `npm run typecheck`, `vitest run`, and `vite build`.
4. `docker-verify` — builds the production Linux Docker image cleanly.

---

## API Overview

Rate-limited endpoints enforce a sliding-window limit of **45 requests / 60s per client IP** (`429 Too Many Requests`). Interactive OpenAPI docs are available locally at `/docs` when running the server.

| Method | Endpoint | Inputs / Constraints | Response |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | — | Service status, `environment`, `gemini_configured`, `latest_run_id` |
| `GET` | `/api/profiles` | — | Available `ops_telemetry` and `credit_risk` profiles & scenarios |
| `GET` | `/api/runs` | Query: `limit` (default `20`, clamped `1`–`100`) | Persisted benchmark run summaries from SQLite |
| `GET` | `/api/runs/{run_id}` | Path: `run_id` (`^[A-Za-z0-9_-]{4,64}$`) | Full run telemetry, benchmark curves, drift matrix, quarantine entries, and alerts |
| `POST` | `/api/runs/execute` | JSON: `profile`, `scenario`, `n_rows` (`120`–`100000`), `target_alpha` (`0.02`–`0.35`), `seed` (`0`–`999999`) | Executes full pipeline and persists run (`429` if rate-limited) |
| `POST` | `/api/runs/upload` | Multipart form: `file` (`.csv`/`.jsonl`/`.json`, bounded bytes/rows), `profile`, `target_alpha` (`0.02`–`0.35`) | Parses upload through Schema Quarantine Gate and persists scored run |
| `POST` | `/api/alerts/{alert_id}/disposition` | Path: `alert_id`; JSON: `disposition_label` (`confirmed_anomaly` \| `false_positive` \| `benign_drift`), `note` (`<=500` chars) | Redacts note PII, stores triage decision, and returns recomputed empirical precision |
| `POST` | `/api/runs/{run_id}/brief` | Path: `run_id` | Synthesizes structured risk briefing (`gemini` when configured, otherwise `deterministic_local`) |
| `GET` | `/api/runs/{run_id}/report.md` | Path: `run_id` | Downloads run summary as a Markdown attachment (`{run_id}-benchmark-report.md`) |

---

## Security & Privacy Summary

- **Workspace Independence:** All filesystem paths resolve dynamically relative to the detected repository root (`resolve_contained_path` rejects `../` traversal escapes).
- **Privacy First:** Entity identifiers are pseudonymized via keyed SHA-256 (`VIGILRISK_ENTITY_HASH_SALT`), emails/IPs/tokens/digits/host paths are redacted before persistence in quarantined snippets and analyst notes, and optional Gemini API briefings send strictly PII-redacted aggregate metrics (`store=False`).
- **HTTP, SQL & Container Hardening:** FastAPI sets `Content-Security-Policy` (`default-src 'self'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `Permissions-Policy`; SQLite queries are parameterized; the Docker container runs as non-root `appuser`. See [SECURITY.md](SECURITY.md) for the full threat model and responsible disclosure guidance.

---

## Known Limitations

- **Covariate Shift Exchangeability:** Split Conformal Prediction and CQR assume approximate local exchangeability with the calibration window; extreme sudden step-changes larger than anything observed during calibration can reduce empirical coverage until analyst triage feedback or a refreshed calibration window arrives.
- **Batch Execution Scope:** Engineered for reproducible batch and micro-batch SQL collation (`<= 250,000` rows per upload); sub-millisecond streaming brokers (e.g., Kafka/Flink) are intentionally out of scope to keep single-node deployment dependency-light.
- **External Upload Schemas:** Uploaded `.csv` / `.jsonl` / `.json` batches must map cleanly to the `ops_telemetry` or `credit_risk` contract columns above.

---

## Documentation & Contribution

- **Architecture & Design Rationale:** [docs/architecture.md](docs/architecture.md)
- **Security & Privacy Threat Model:** [SECURITY.md](SECURITY.md)
- **Contributing Guide & PR Checks:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Release Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **License Note:** No open-source `LICENSE` file has been attached to the repository yet; add a suitable license file if distributing or accepting external contributions publicly.
