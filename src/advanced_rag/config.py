"""Centralized, fail-fast application settings loaded from `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration validated at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Application ---
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- PostgreSQL + pgvector ---
    postgres_user: str = "rag_user"
    postgres_password: SecretStr | None = None  # for docker compose; the app itself uses DATABASE_URL
    postgres_db: str = "advanced_rag"
    postgres_host: str = "127.0.0.1"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    database_url: SecretStr

    # --- Chunking ---
    chunk_size: int = Field(default=450, gt=0, le=2000)
    chunk_overlap: int = Field(default=100, ge=0)

    # --- Embeddings ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)
    embedding_cache_dir: Path = Path(".cache/fastembed")
    embedding_query_prefix: str = ""
    embedding_threads: int | None = Field(default=None, ge=1)  # None: one per processor core
    embedding_batch_size: int = Field(default=8, ge=1, le=256)  # smaller needs less memory

    # --- Retrieval & Hybrid Search ---
    # rrf_k, bm25_k1, bm25_b and weight_lexical were chosen on the 809 SciFact training questions.
    top_k_vector: int = Field(default=20, ge=1, le=200)
    top_k_fts: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=20, ge=1)
    top_k_fused: int = Field(default=15, ge=1, le=200)
    lexical_mode: Literal["bm25", "any", "all"] = "bm25"
    bm25_k1: float = Field(default=1.2, ge=0, le=5)
    bm25_b: float = Field(default=0.4, ge=0, le=1)
    weight_vector: float = Field(default=1.0, ge=0)
    weight_lexical: float = Field(default=0.5, ge=0)
    hnsw_ef_search: int = Field(default=100, ge=1, le=1000)
    enable_query_decomposition: bool = True
    max_subqueries: int = Field(default=3, ge=1, le=10)

    # --- Reranking ---
    enable_reranking: bool = False
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_max_length: int = Field(default=512, ge=64, le=1024)
    rerank_cache_dir: Path = Path(".cache/flashrank")

    # --- Generation ---
    top_k_context: int = Field(default=5, ge=1, le=50)  # chunks the language model reads
    gemini_api_key: SecretStr
    llm_model: str = "gemini-3.5-flash-lite"  # the model that evals/run_answers.py was run with
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_timeout_seconds: int = Field(default=90, ge=5, le=180)  # Google can take 45 s when busy

    @field_validator("gemini_api_key")
    @classmethod
    def reject_placeholder_api_key(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw or raw == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing or still set to placeholder in .env"
            )
        return value

    @field_validator("database_url")
    @classmethod
    def validate_postgres_scheme(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw.startswith(("postgresql://", "postgres://")):
            raise ValueError("DATABASE_URL must start with postgresql:// or postgres://")
        return value

    @model_validator(mode="after")
    def validate_cross_field_invariants(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be < chunk_size ({self.chunk_size})"
            )
        if self.top_k_context > self.top_k_fused:
            raise ValueError(
                f"top_k_context ({self.top_k_context}) cannot exceed top_k_fused ({self.top_k_fused})"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance (call `.cache_clear()` in tests)."""
    return Settings()
