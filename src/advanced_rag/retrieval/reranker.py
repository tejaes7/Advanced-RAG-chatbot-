"""Cross-encoder reranking using FlashRank (local ONNX)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from flashrank import Ranker, RerankRequest

from advanced_rag.config import Settings
from advanced_rag.schemas import RetrievedChunk


class FlashRankReranker:
    """Re-score RRF candidates with a local cross-encoder and keep the top-K."""

    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: Path | str,
        max_length: int = 512,
        top_k: int = 5,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.top_k = top_k
        self._ranker = Ranker(
            model_name=model_name,
            cache_dir=str(self.cache_dir),
            max_length=max_length,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "FlashRankReranker":
        """Create a `FlashRankReranker` from application settings."""
        return cls(
            model_name=settings.rerank_model,
            cache_dir=settings.rerank_cache_dir,
            max_length=settings.rerank_max_length,
            top_k=settings.top_k_context,
        )

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score candidates against the original user query and return top-K sorted."""
        if not candidates:
            return []
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Cannot rerank with an empty query")

        limit = top_k if top_k is not None else self.top_k

        # One passage at a time, on purpose. The model file is compressed (quantized), so inside a
        # group the score of a passage shifts slightly with whatever else is in the group. Alone,
        # the same pair always gets the same score. It is also 2.7 times faster on a laptop CPU,
        # because short passages are not padded to the length of the longest one.
        reranked = [
            chunk.model_copy(update={"rerank_score": self._score(cleaned_query, chunk.text)})
            for chunk in candidates
        ]

        reranked.sort(key=lambda c: -(c.rerank_score or 0.0))
        return reranked[:limit]

    def _score(self, query: str, text: str) -> float:
        request = RerankRequest(query=query, passages=[{"id": 0, "text": text}])
        return float(self._ranker.rerank(request)[0]["score"])
