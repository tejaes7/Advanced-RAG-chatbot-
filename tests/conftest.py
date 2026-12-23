"""Shared test helpers."""

from __future__ import annotations

import hashlib
import os
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from advanced_rag.schemas import ChunkRecord, DocumentMetadata
from advanced_rag.storage.pgvector_store import PgVectorStore

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so tests can import evals/


def fake_token_count(text: str) -> int:
    """Count words plus 2 special tokens, like a very simple tokenizer."""
    return len(text.split()) + 2


def make_record(doc: str, index: int, text: str, *, dim: int = 4, edition: str = "v1") -> ChunkRecord:
    """Build a chunk without needing a real document or a real model."""
    return ChunkRecord(
        chunk_id=f"{doc}:{index}",
        doc_id=doc,
        chunk_index=index,
        text=text,
        token_count=fake_token_count(text),
        embedding_model="fake",
        embedding_dim=dim,
        metadata=DocumentMetadata(
            source=f"{doc}.txt",
            edition=edition,
            doc_type="text",
            content_hash=hashlib.sha256(text.encode()).hexdigest(),
        ),
    )


@pytest.fixture
def store() -> Iterator[PgVectorStore]:
    """A real PostgreSQL store in its own temporary schema, removed after the test.

    Set TEST_DATABASE_URL to run these tests. They are skipped without a database, except in CI,
    where a missing database is an error rather than a silent skip.
    """
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        if os.environ.get("CI"):
            pytest.fail("TEST_DATABASE_URL must be set in CI")
        pytest.skip("set TEST_DATABASE_URL to run the database tests")
    try:
        psycopg.connect(url, connect_timeout=5).close()
    except psycopg.OperationalError as exc:
        pytest.fail(f"TEST_DATABASE_URL is set but the database did not answer: {exc}")
    db = PgVectorStore(database_url=url, embedding_dim=4, schema=f"test_{uuid.uuid4().hex[:12]}")
    db.ensure_schema()
    yield db
    db.drop_schema()
