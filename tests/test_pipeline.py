"""Whole-pipeline tests: a real database, with fake models so they run in seconds."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import fake_token_count

from advanced_rag.ingestion.chunker import RecursiveTokenChunker
from advanced_rag.ingestion.loaders import DocumentLoader
from advanced_rag.pipeline import RAGPipeline
from advanced_rag.retrieval.hybrid_search import HybridRetriever
from advanced_rag.schemas import QueryPlan, RAGResponse
from advanced_rag.storage.pgvector_store import PgVectorStore


class FakeEmbedder:
    """Vector = counts of the letters a, e, i, o. Also counts how often it is called."""

    model_name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [text.lower().count(letter) + 0.01 for letter in "aeio"]


def _pipeline(store: PgVectorStore, embedder: FakeEmbedder, chunk_size: int = 40) -> RAGPipeline:
    return RAGPipeline(
        settings=SimpleNamespace(top_k_context=2),
        loader=DocumentLoader(),
        chunker=RecursiveTokenChunker(
            chunk_size=chunk_size, chunk_overlap=5, count_tokens=fake_token_count,
            max_tokens=512, embedding_model="fake", embedding_dim=4,
        ),
        embedder=embedder,
        store=store,
        decomposer=SimpleNamespace(
            decompose=lambda q: QueryPlan(original_query=q, subqueries=[q])
        ),
        retriever=HybridRetriever(store=store, embedder=embedder),
        reranker=SimpleNamespace(rerank=lambda _q, chunks: chunks[:3]),
        generator=SimpleNamespace(
            generate=lambda query, chunks, subqueries_used: RAGResponse(
                query=query, answer=chunks[0].text, retrieved_chunks=chunks,
                subqueries_used=subqueries_used,
            )
        ),
    )


def test_unchanged_files_are_skipped_and_changed_ones_are_not(
    store: PgVectorStore, tmp_path: Path
) -> None:
    file = tmp_path / "guide.txt"
    file.write_text("The HNSW index has two build settings, m and ef_construction.", encoding="utf-8")
    embedder = FakeEmbedder()
    pipeline = _pipeline(store, embedder)

    assert pipeline.ingest_file(file, edition="v1").skipped is False
    again = pipeline.ingest_file(file, edition="v1")
    assert (again.skipped, again.chunks, embedder.calls) == (True, 0, 1)

    file.write_text("Completely different text about bananas.", encoding="utf-8")
    assert pipeline.ingest_file(file, edition="v1").skipped is False
    assert store.search_fts("HNSW") == []

    # Same file, but new chunk settings: the stored chunks are out of date, so do it again.
    assert _pipeline(store, embedder, chunk_size=30).ingest_file(file, edition="v1").skipped is False


def test_ask_end_to_end_reports_time_per_step(store: PgVectorStore, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("Bananas are yellow and grow in warm places.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("The HNSW graph makes vector search fast.", encoding="utf-8")
    (tmp_path / "skip.zip").write_bytes(b"PK")
    pipeline = _pipeline(store, FakeEmbedder())
    results = pipeline.ingest_directory(tmp_path, edition="v1")
    assert [r.source for r in results] == ["a.txt", "b.txt"]

    response = pipeline.ask("What does the HNSW graph do?")
    assert "HNSW" in response.answer
    assert set(response.timings_ms) == {"decompose", "retrieve", "rerank", "generate"}
    assert all(ms >= 0 for ms in response.timings_ms.values())

    only_a = pipeline.ask("What does the HNSW graph do?", source="a.txt")
    assert {c.metadata.source for c in only_a.retrieved_chunks} == {"a.txt"}

    # With the re-ranker switched off, the language model gets the best merged results directly.
    pipeline.reranker = None
    plain = pipeline.ask("What does the HNSW graph do?")
    assert "rerank" not in plain.timings_ms
    assert 0 < len(plain.retrieved_chunks) <= pipeline.settings.top_k_context


def test_missing_folder_is_a_clear_error(store: PgVectorStore, tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        _pipeline(store, FakeEmbedder()).ingest_directory(tmp_path / "nope", edition="v1")
