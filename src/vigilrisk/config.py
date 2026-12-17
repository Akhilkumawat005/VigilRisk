"""Runtime configuration and workspace-independent path resolution for VigilRisk."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root() -> Path:
    """Resolve the repository root dynamically without assuming fixed OS paths."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


PROJECT_ROOT: Path = find_project_root()


class Settings(BaseSettings):
    """Application settings loaded from environment variables or an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    vigilrisk_env: str = Field(default="development", alias="VIGILRISK_ENV")
    vigilrisk_host: str = Field(default="127.0.0.1", alias="VIGILRISK_HOST")
    vigilrisk_port: int = Field(default=8000, ge=1, le=65535, alias="VIGILRISK_PORT")

    vigilrisk_data_dir: str = Field(default="data/runtime", alias="VIGILRISK_DATA_DIR")
    vigilrisk_sqlite_path: str = Field(
        default="data/runtime/vigilrisk_ops.db", alias="VIGILRISK_SQLITE_PATH"
    )
    vigilrisk_duckdb_path: str = Field(
        default="data/runtime/vigilrisk_analytics.duckdb", alias="VIGILRISK_DUCKDB_PATH"
    )

    vigilrisk_entity_hash_salt: SecretStr = Field(
        default=SecretStr("vigilrisk-local-dev-salt-change-in-prod"),
        alias="VIGILRISK_ENTITY_HASH_SALT",
    )
    vigilrisk_max_upload_bytes: int = Field(
        default=5 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024, alias="VIGILRISK_MAX_UPLOAD_BYTES"
    )
    vigilrisk_max_upload_rows: int = Field(
        default=250_000, ge=10, le=2_000_000, alias="VIGILRISK_MAX_UPLOAD_ROWS"
    )
    vigilrisk_cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
        alias="VIGILRISK_CORS_ORIGINS",
    )
    vigilrisk_trust_proxy: bool = Field(default=False, alias="VIGILRISK_TRUST_PROXY")
    vigilrisk_seed_rows: int = Field(
        default=3600, ge=300, le=50_000, alias="VIGILRISK_SEED_ROWS"
    )

    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    vigilrisk_gemini_model: str = Field(default="gemini-4-hydrogen", alias="VIGILRISK_GEMINI_MODEL")

    def resolve_path(self, configured: str) -> Path:
        """Resolve a configured path relative to PROJECT_ROOT unless already absolute."""
        candidate = Path(configured)
        if candidate.is_absolute():
            return candidate.resolve()
        return (PROJECT_ROOT / candidate).resolve()

    @property
    def data_dir(self) -> Path:
        path = self.resolve_path(self.vigilrisk_data_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def sqlite_path(self) -> Path:
        path = self.resolve_path(self.vigilrisk_sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def duckdb_path(self) -> Path:
        path = self.resolve_path(self.vigilrisk_duckdb_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [
            origin.strip() for origin in self.vigilrisk_cors_origins.split(",") if origin.strip()
        ]
        render_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
        if render_url and render_url not in origins:
            origins.append(render_url)
        return origins


def resolve_contained_path(candidate: Path | str, allowed_root: Path) -> Path:
    """Resolve a path and raise ValueError if it escapes allowed_root."""
    root_resolved = allowed_root.resolve()
    raw = Path(candidate)
    resolved = raw.resolve() if raw.is_absolute() else (root_resolved / raw).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path traversal blocked: '{candidate}' escapes '{root_resolved}'")
    return resolved


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
