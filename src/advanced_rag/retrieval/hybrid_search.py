"""Hybrid retrieval: search by meaning and by exact words, then merge the two rankings."""

from __future__ import annotations

from collections.abc import Sequence

from advanced_rag.config import Settings
from advanced_rag.embeddings.embedder import LocalEmbedder
from advanced_rag.schemas import RetrievedChunk
from advanced_rag.storage.pgvector_store import LexicalMode, PgVectorStore


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    rrf_k: int = 60,
    top_k: int = 15,
    weights: Sequence[float] | None = None,
) -> list[RetrievedChunk]:
    """Merge rankings with score(chunk) = sum of weight / (rrf_k + rank).

    Only the rank is used. Cosine similarity (0 to 1) and BM25 (0 to 20 or more) are on
    different scales, so adding their raw scores would let BM25 decide everything.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError(f"Got {len(weights)} weights for {len(ranked_lists)} rankings")

    scores: dict[str, float] = {}
    records: dict[str, RetrievedChunk] = {}
    for ranked, weight in zip(ranked_lists, weights, strict=True):
        for rank, item in enumerate(ranked, start=1):
            cid = item.chunk_id
            scores[cid] = scores.get(cid, 0.0) + weight / (rrf_k + rank)
            seen = records.get(cid)
            records[cid] = item if seen is None else seen.model_copy(
                update={
                    "vector_score": _max_optional(seen.vector_score, item.vector_score),
                    "fts_score": _max_optional(seen.fts_score, item.fts_score),
                }
            )

    fused = [records[cid].model_copy(update={"rrf_score": s}) for cid, s in scores.items()]
    fused.sort(key=lambda c: (-(c.rrf_score or 0.0), c.chunk_id))
    return fused[:top_k]


def _max_optional(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


class HybridRetriever:
    """Run both searches for every sub-query and merge all the rankings."""

    def __init__(
        self,
        *,
        store: PgVectorStore,
        embedder: LocalEmbedder,
        top_k_vector: int = 20,
        top_k_fts: int = 20,
        rrf_k: int = 60,
        top_k_fused: int = 15,
        lexical_mode: LexicalMode = "bm25",
        weight_vector: float = 1.0,
        weight_lexical: float = 1.0,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k_vector = top_k_vector
        self.top_k_fts = top_k_fts
        self.rrf_k = rrf_k
        self.top_k_fused = top_k_fused
        self.lexical_mode: LexicalMode = lexical_mode
        self.weight_vector = weight_vector
        self.weight_lexical = weight_lexical

    @classmethod
    def from_settings(
        cls, settings: Settings, *, store: PgVectorStore, embedder: LocalEmbedder
    ) -> HybridRetriever:
        """Create a retriever from application settings."""
        return cls(
            store=store,
            embedder=embedder,
            top_k_vector=settings.top_k_vector,
            top_k_fts=settings.top_k_fts,
            rrf_k=settings.rrf_k,
            top_k_fused=settings.top_k_fused,
            lexical_mode=settings.lexical_mode,
            weight_vector=settings.weight_vector,
            weight_lexical=settings.weight_lexical,
        )

    def retrieve(
        self,
        subqueries: Sequence[str],
        *,
        edition: str | None = None,
        source: str | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return the best chunks across all sub-queries."""
        queries = [q.strip() for q in subqueries if q.strip()]
        if not queries:
            raise ValueError("At least one non-empty query is required")

        rankings: list[list[RetrievedChunk]] = []
        weights: list[float] = []
        for query in queries:
            by_meaning = self.store.search_vector(
                self.embedder.embed_query(query),
                top_k=self.top_k_vector, edition=edition, source=source, doc_ids=doc_ids,
            )
            by_words = self.store.search_fts(
                query,
                top_k=self.top_k_fts, edition=edition, source=source, doc_ids=doc_ids,
                mode=self.lexical_mode,
            )
            rankings += [by_meaning, by_words]
            weights += [self.weight_vector, self.weight_lexical]

        return reciprocal_rank_fusion(
            rankings, rrf_k=self.rrf_k, top_k=self.top_k_fused, weights=weights
        )
