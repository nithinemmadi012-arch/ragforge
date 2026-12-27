"""Application settings, loaded from environment variables / .env (12-factor style).

Every secret is optional: a component whose key is missing is reported as
*unavailable* by the registry instead of crashing the app.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DeployProfile(StrEnum):
    FULL = "full"  # everything installed / reachable is offered
    DEMO = "demo"  # only lightweight, CPU-friendly, demo-safe components
    # Small cloud host without local models: components that need packages or a
    # local server (Ollama) that the host lacks are shown as "run locally".
    CLOUD = "cloud"


def sqlalchemy_postgres_url(url: str) -> str:
    """Accept the plain ``postgresql://`` URL that Supabase/Neon show and pick psycopg 3."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


def libpq_url(url: str) -> str:
    """The reverse: a SQLAlchemy URL -> a URL psycopg.connect() understands."""
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAGFORGE_",
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- app ---
    app_name: str = "RAGForge"
    deploy_profile: DeployProfile = DeployProfile.FULL
    data_dir: Path = Path("./data")
    max_upload_mb: int = 25
    #: Files per upload request; each is held in memory until it is stored
    max_upload_files: Annotated[int, Field(ge=1, le=200)] = 20
    ingest_workers: int = 2
    #: A queued/running job or evaluation with no progress for this long is failed
    stale_job_minutes: Annotated[int, Field(ge=1)] = 10
    #: Document vectors kept per embedder (query vectors: a tenth). ~4 KB each at 1024d
    embedding_cache_size: Annotated[int, Field(ge=1)] = 50_000
    # SQLAlchemy URL. Empty = SQLite file in data_dir. Postgres example:
    # postgresql+psycopg://ragforge:ragforge@localhost:5432/ragforge
    # (a plain postgresql:// URL, e.g. from Supabase, is accepted too)
    database_url: str = ""
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    # Optional regex for extra origins, e.g. Vercel preview URLs:
    # https://ragforge(-[a-z0-9-]+)?\.vercel\.app
    cors_origin_regex: str | None = None

    # --- logging ---
    log_level: str = "INFO"  # DEBUG | INFO | WARNING | ERROR
    log_to_console: bool = True
    log_console_color: bool = True  # auto-disabled when output is not a terminal / NO_COLOR is set
    log_to_file: bool = True
    log_dir: Path = Path("./logs")  # absolute path allowed, e.g. C:/logs/ragforge
    log_file_name: str = "ragforge.log"  # everything at log_level and above
    log_error_file_name: str = "ragforge.error.log"  # WARNING and above only
    log_file_format: Literal["text", "json"] = "text"  # json = one object per line
    log_max_mb: int = 10  # rotate when a file reaches this size
    log_backup_count: int = 5  # rotated files to keep

    # --- LLMs ---
    ollama_base_url: str = "http://localhost:11434"
    groq_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    llm_timeout_s: float = 180.0

    # --- vector databases ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    milvus_uri: str = "http://localhost:19530"
    milvus_token: SecretStr | None = None
    weaviate_url: str = "http://localhost:8080"
    weaviate_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    # Postgres + pgvector. Empty = use database_url when that is Postgres.
    pgvector_url: SecretStr | None = None

    # --- original-file archive (Supabase Storage); empty = keep files local only ---
    supabase_url: str = ""
    supabase_service_key: SecretStr | None = None
    supabase_bucket: str = "ragforge-uploads"

    # --- hosted parsers / rerankers ---
    llama_cloud_api_key: SecretStr | None = None
    cohere_api_key: SecretStr | None = None
    jina_api_key: SecretStr | None = None
    jina_base_url: str = "https://api.jina.ai/v1"
    cohere_base_url: str = "https://api.cohere.com"

    # ---- derived paths ----
    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return sqlalchemy_postgres_url(self.database_url)
        return f"sqlite:///{(self.data_dir / 'ragforge.sqlite3').resolve().as_posix()}"

    @property
    def resolved_pgvector_url(self) -> str | None:
        """libpq URL for the pgvector store, or None when no Postgres is configured."""
        url = self.secret("pgvector_url") or self.resolved_database_url
        url = sqlalchemy_postgres_url(url)
        return libpq_url(url) if url.startswith("postgresql+psycopg://") else None

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def secret(self, name: str) -> str | None:
        """Return the plain value of a secret setting (or None if unset/empty)."""
        value = getattr(self, name, None)
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        return raw or None

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.upload_dir, self.vector_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
