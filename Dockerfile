# Multi-stage Linux container for VigilRisk (Frontend + Python API + DuckDB/Polars/Scikit-learn)

FROM node:22-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIGILRISK_HOST=0.0.0.0 \
    VIGILRISK_PORT=8000 \
    VIGILRISK_DATA_DIR=/app/data/runtime \
    VIGILRISK_SQLITE_PATH=/app/data/runtime/vigilrisk_ops.db \
    VIGILRISK_DUCKDB_PATH=/app/data/runtime/vigilrisk_analytics.duckdb

WORKDIR /app
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --upgrade pip "setuptools>=84.1.0" && pip install --no-cache-dir .

COPY --from=frontend-build /app/frontend/dist ./frontend/dist
RUN mkdir -p /app/data/runtime && chown -R appuser:appgroup /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/api/health', timeout=3)"

CMD ["sh", "-c", "exec vigilrisk serve --host 0.0.0.0 --port ${PORT:-8000}"]
