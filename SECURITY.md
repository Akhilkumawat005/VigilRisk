# Security & Privacy Policy — VigilRisk

## 1. Threat Model & Trust Boundaries
VigilRisk processes operational telemetry, financial/credit loss tapes, and user-uploaded CSV/JSONL files. The primary security risks are:
- **Path traversal** via CLI paths or workspace resolution.
- **Resource exhaustion / DoS** via oversized uploads or high-frequency ML re-execution endpoints.
- **SQL injection** in dynamic analytical queries or alert disposition persistence.
- **PII / credential leakage** via quarantined raw snippets, analyst notes, logs, or optional external AI calls.
- **Client-side XSS / clickjacking** in the interactive workbench UI.

## 2. Implemented Controls
- **Path & Workspace Independence:** All paths resolve relative to the discovered repository root (`PROJECT_ROOT`), validated with `Path.resolve().is_relative_to(...)` (`resolve_contained_path`) to reject traversal escapes.
- **Upload & Payload Bounds:** Multipart uploads enforce byte caps (`VIGILRISK_MAX_UPLOAD_BYTES`, default 5 MiB), row limits (`VIGILRISK_MAX_UPLOAD_ROWS`), and strict `.csv` / `.jsonl` / `.json` allowlisting.
- **Schema Quarantine Gate:** Malformed values, `NaN`/`Inf`, missing columns, and invalid timestamps are isolated into `quarantined_records` prior to DuckDB SQL execution.
- **Parameterized SQL:** All SQLite writes and queries use bound `?` parameters; DuckDB processes Arrow-registered typed tables cleanly.
- **PII Redaction & Pseudonymization:**
  - `entity_id` values are pseudonymized via keyed SHA-256 (`VIGILRISK_ENTITY_HASH_SALT`) before feature collation and alert storage.
  - Emails, IPv4 addresses, API tokens (`AIza...`, `sk-...`, `Bearer ...`), long digit sequences, and host OS user paths are masked (`[REDACTED_*]`) before saving quarantined snippets or analyst notes.
- **External AI Privacy Boundary:** Gemini API synthesis (`google-genai` Interactions API with `store=False`) is **opt-in** (`GEMINI_API_KEY` unset by default) and transmits only PII-redacted aggregate benchmarks—never raw telemetry or customer rows.
- **HTTP Hardening & Rate Limiting:** FastAPI attaches `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and sliding-window per-IP rate limiting (`429`) on heavy routes.
- **Non-Root Containerization:** The Linux `Dockerfile` drops privileges to `appuser`.

## 3. Responsible Vulnerability Reporting
If you discover a security vulnerability, please avoid opening a public issue with exploit details. Report privately to the repository maintainer with reproduction steps and impact scope so it can be patched prior to public disclosure.
