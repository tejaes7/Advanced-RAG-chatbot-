"""Unit tests for configuration invariants and core Pydantic schemas."""

import hashlib

import pytest
from pydantic import ValidationError

from advanced_rag.config import Settings
from advanced_rag.schemas import (
    ChunkRecord,
    Citation,
    DocumentMetadata,
    RAGResponse,
)


def _valid_settings_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "postgres_password": "test_password",
        "database_url": "postgresql://rag_user:test_password@localhost:5432/advanced_rag",
        "gemini_api_key": "test-gemini-key-not-real",
        "chunk_size": 450,
        "chunk_overlap": 100,
        "top_k_fused": 15,
        "top_k_context": 5,
    }
    base.update(overrides)
    return base


def test_settings_rejects_placeholder_gemini_key() -> None:
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings(_env_file=None, **_valid_settings_kwargs(gemini_api_key="your_gemini_api_key_here"))


def test_settings_need_only_the_address_and_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a host such as Render there is no .env file, only these two variables."""
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@db.example/app?sslmode=require")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key-not-real")
    settings = Settings(_env_file=None)
    assert settings.database_url.get_secret_value().endswith("sslmode=require")


def test_settings_rejects_overlap_gte_chunk_size() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(_env_file=None, **_valid_settings_kwargs(chunk_size=100, chunk_overlap=100))


def test_settings_rejects_rerank_exceeding_fused() -> None:
    with pytest.raises(ValidationError, match="top_k_context"):
        Settings(_env_file=None, **_valid_settings_kwargs(top_k_fused=5, top_k_context=6))


def test_settings_rejects_invalid_database_scheme() -> None:
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        Settings(_env_file=None, **_valid_settings_kwargs(database_url="mysql://localhost/db"))


def test_schemas_enforce_strict_metadata_and_hash() -> None:
    digest = hashlib.sha256(b"sample content").hexdigest()
    meta = DocumentMetadata(
        source="manual.pdf",
        edition="2026.1",
        doc_type="pdf",
        page_number=1,
        content_hash=digest,
    )
    chunk = ChunkRecord(
        chunk_id="doc1:0",
        doc_id="doc1",
        chunk_index=0,
        text="Hello RAG",
        token_count=2,
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dim=384,
        metadata=meta,
    )
    resp = RAGResponse(
        query="What is this?",
        answer="It is a test.",
        citations=[
            Citation(
                chunk_id=chunk.chunk_id,
                source=meta.source,
                edition=meta.edition,
                page_number=meta.page_number,
            )
        ],
        subqueries_used=["What is this?"],
    )
    assert resp.citations[0].edition == "2026.1"

    with pytest.raises(ValidationError):
        DocumentMetadata(
            source="manual.pdf",
            edition="2026.1",
            doc_type="pdf",
            content_hash="not-a-sha256",
        )
