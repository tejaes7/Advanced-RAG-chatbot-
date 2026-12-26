"""End-to-end RAG pipeline orchestrating ingestion and query answering."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from advanced_rag.config import Settings, get_settings
from advanced_rag.embeddings.embedder import LocalEmbedder
from advanced_rag.generation.generator import AnswerGenerator
from advanced_rag.ingestion.chunker import RecursiveTokenChunker
from advanced_rag.ingestion.loaders import DocumentLoader, _EXTENSION_MAP
from advanced_rag.retrieval.hybrid_search import HybridRetriever
from advanced_rag.retrieval.query_decomposer import QueryDecomposer
from advanced_rag.retrieval.reranker import FlashRankReranker
from advanced_rag.schemas import IngestResult, LoadedSegment, RAGResponse
from advanced_rag.storage.pgvector_store import PgVectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """High-level facade connecting ingestion, indexing, hybrid search, reranking, and generation."""

    def __init__(
        self,
        *,
        settings: Settings,
        loader: DocumentLoader,
        chunker: RecursiveTokenChunker,
        embedder: LocalEmbedder,
        store: PgVectorStore,
        decomposer: QueryDecomposer,
        retriever: HybridRetriever,
        reranker: FlashRankReranker | None,
        generator: AnswerGenerator,
    ) -> None:
        self.settings = settings
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.decomposer = decomposer
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RAGPipeline":
        """Construct the full pipeline from validated configuration."""
        cfg = settings or get_settings()
        embedder = LocalEmbedder.from_settings(cfg)
        store = PgVectorStore.from_settings(cfg)
        return cls(
            settings=cfg,
            loader=DocumentLoader(),
            chunker=RecursiveTokenChunker.from_settings(cfg, embedder=embedder),
            embedder=embedder,
            store=store,
            decomposer=QueryDecomposer.from_settings(cfg),
            retriever=HybridRetriever.from_settings(cfg, store=store, embedder=embedder),
            reranker=FlashRankReranker.from_settings(cfg) if cfg.enable_reranking else None,
            generator=AnswerGenerator.from_settings(cfg),
        )

    def ensure_ready(self) -> None:
        """Ensure database extension, tables, and indexes exist."""
        self.store.ensure_schema()

    def ingest_file(
        self,
        path: Path | str,
        *,
        edition: str,
        source_name: str | None = None,
    ) -> IngestResult:
        """Read, split, embed and store one document. Does nothing if it has not changed."""
        segments = self.loader.load(path, edition=edition, source_name=source_name)
        doc_id, source = segments[0].doc_id, segments[0].metadata.source
        fingerprint = self._fingerprint(segments)
        if self.store.document_fingerprint(doc_id) == fingerprint:
            logger.info("Unchanged, skipped: %s (edition=%s)", source, edition)
            return IngestResult(source=source, doc_id=doc_id, chunks=0, skipped=True)

        chunks = self.chunker.chunk_segments(segments)
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        count = self.store.upsert_document_chunks(
            chunks, embeddings, fingerprints={doc_id: fingerprint}
        )
        logger.info("Ingested %d chunks from %s (edition=%s)", count, source, edition)
        return IngestResult(source=source, doc_id=doc_id, chunks=count)

    def _fingerprint(self, segments: list[LoadedSegment]) -> str:
        """Hash everything that affects the stored chunks: the text AND the settings used."""
        parts = {
            "content": [(s.metadata.content_hash, s.metadata.section) for s in segments],
            "chunk_size": self.chunker.chunk_size,
            "chunk_overlap": self.chunker.chunk_overlap,
            "embedding_model": self.embedder.model_name,
        }
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()

    def ingest_directory(
        self,
        directory: Path | str,
        *,
        edition: str,
    ) -> list[IngestResult]:
        """Ingest all supported files inside a directory recursively."""
        root = Path(directory)
        if not root.is_dir():
            raise NotADirectoryError(f"Directory not found: {root}")

        results: list[IngestResult] = []
        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in _EXTENSION_MAP:
                continue
            rel = str(file_path.relative_to(root))
            results.append(self.ingest_file(file_path, edition=edition, source_name=rel))
        return results

    def ask(
        self,
        query: str,
        *,
        edition: str | None = None,
        source: str | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> RAGResponse:
        """Split the question, search, re-rank if enabled, answer. Records the time per step."""
        timings: dict[str, float] = {}
        with _timed(timings, "decompose"):
            plan = self.decomposer.decompose(query)
        with _timed(timings, "retrieve"):
            fused = self.retriever.retrieve(
                plan.subqueries, edition=edition, source=source, doc_ids=doc_ids
            )
        if self.reranker is None:
            best = fused[: self.settings.top_k_context]
        else:
            with _timed(timings, "rerank"):
                best = self.reranker.rerank(plan.original_query, fused)
        with _timed(timings, "generate"):
            response = self.generator.generate(
                query=plan.original_query,
                chunks=best,
                subqueries_used=plan.subqueries,
            )
        return response.model_copy(update={"timings_ms": timings})


@contextmanager
def _timed(timings: dict[str, float], step: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[step] = round((time.perf_counter() - start) * 1000, 1)
