# Contributing to VigilRisk

Thank you for contributing to VigilRisk. Please keep changes modular, strictly typed, leakage-free, and verified across both Python and TypeScript checks.

## Development Setup
1. Create a local Python virtual environment (`>=3.10`) and install editable dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # Linux/macOS: source .venv/bin/activate
   pip install -e ".[dev]"
   ```
2. Install frontend dependencies:
   ```bash
   cd frontend && npm install
   ```

## Quality Gates Before Opening a Pull Request
- Python lint & formatting: `ruff check src tests`
- Python strict static types: `mypy src`
- Python test suite: `pytest --cov=vigilrisk`
- Frontend TypeScript, tests, and build: `cd frontend && npm run build && npm test`
- Never commit `.env` files, API keys, runtime `.db` / `.duckdb` artifacts, or hardcoded local filesystem paths.
