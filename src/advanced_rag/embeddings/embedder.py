"""Local text embeddings with FastEmbed (ONNX, runs on the CPU, no API calls)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fastembed import TextEmbedding
from tokenizers import Tokenizer

from advanced_rag.config import Settings


class LocalEmbedder:
    """Turn text into vectors, and count tokens the same way the model does."""

    def __init__(
        self,
        *,
        model_name: str,
        expected_dim: int,
        cache_dir: Path | str,
        query_prefix: str = "",
        threads: int | None = None,
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(
            model_name=model_name, cache_dir=str(self.cache_dir), threads=threads
        )

        # FastEmbed's tokenizer silently cuts text at the model's limit. Keep that limit, then
        # make a copy that never cuts, so the chunker can see when a chunk is too long.
        tokenizer = self._model.model.tokenizer
        self.max_tokens: int = (tokenizer.truncation or {}).get("max_length", 512)
        self._counter = Tokenizer.from_str(tokenizer.to_str())
        self._counter.no_truncation()
        self._counter.no_padding()

    @classmethod
    def from_settings(cls, settings: Settings) -> LocalEmbedder:
        """Create an embedder from application settings."""
        return cls(
            model_name=settings.embedding_model,
            expected_dim=settings.embedding_dim,
            cache_dir=settings.embedding_cache_dir,
            query_prefix=settings.embedding_query_prefix,
            threads=settings.embedding_threads,
            batch_size=settings.embedding_batch_size,
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens the way the model does, including its 2 special tokens."""
        return len(self._counter.encode(text).ids)

    def _validate_dim(self, vec: list[float]) -> list[float]:
        if len(vec) != self.expected_dim:
            raise ValueError(
                f"Embedding dimension mismatch for {self.model_name}: "
                f"expected {self.expected_dim}, got {len(vec)}"
            )
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed many texts, in the order given.

        Every text in a batch is padded to the longest one. Batching texts of similar length
        wastes less work: about 1.5x faster here (11 to 17 papers/s), with identical vectors.
        """
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors: list[list[float]] = [[] for _ in texts]
        embedded = self._model.embed([texts[i] for i in order], batch_size=self.batch_size)
        for i, arr in zip(order, embedded, strict=True):
            vectors[i] = self._validate_dim(arr.tolist())
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed one search question."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query")
        vectors = list(self._model.embed([f"{self.query_prefix}{cleaned}"], batch_size=1))
        return self._validate_dim(vectors[0].tolist())
