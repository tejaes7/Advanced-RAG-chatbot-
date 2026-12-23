"""Split documents into overlapping chunks that always fit inside the embedding model."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter

from advanced_rag.config import Settings
from advanced_rag.embeddings.embedder import LocalEmbedder
from advanced_rag.schemas import ChunkRecord, DocumentMetadata, LoadedSegment


def _title_line(meta: DocumentMetadata) -> str:
    """Put the document's title in front of each chunk, so a chunk still says what it is about.

    File name, edition and page are left out on purpose: they are the same for every chunk of a
    document, so they add noise to both searches. The answer prompt still gets them.
    """
    return f"{meta.section}\n" if meta.section else ""


class RecursiveTokenChunker:
    """Split at paragraphs first, then lines, sentences and words, until each piece fits."""

    def __init__(
        self,
        *,
        chunk_size: int,
        chunk_overlap: int,
        count_tokens: Callable[[str], int],
        max_tokens: int,
        embedding_model: str,
        embedding_dim: int,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if chunk_size > max_tokens:
            raise ValueError(
                f"chunk_size ({chunk_size}) is larger than the {max_tokens} tokens "
                f"{embedding_model} can read; the end of each chunk would be ignored"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.count_tokens = count_tokens
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim

    @classmethod
    def from_settings(cls, settings: Settings, *, embedder: LocalEmbedder) -> RecursiveTokenChunker:
        """Create a chunker that counts tokens with the embedding model's own tokenizer."""
        return cls(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            count_tokens=embedder.count_tokens,
            max_tokens=embedder.max_tokens,
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
        )

    def chunk_segments(self, segments: Sequence[LoadedSegment]) -> list[ChunkRecord]:
        """Split a document's segments into chunks numbered 0, 1, 2, ..."""
        chunks: list[ChunkRecord] = []
        for segment in segments:
            title = _title_line(segment.metadata)
            # The title uses part of the budget, so the text gets what is left.
            budget = self.chunk_size - (self.count_tokens(title) if title else 0)
            if budget <= self.chunk_overlap:
                title, budget = "", self.chunk_size
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=budget,
                chunk_overlap=self.chunk_overlap,
                length_function=self.count_tokens,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
            for piece in splitter.split_text(segment.text):
                body = piece.strip()
                if not body:
                    continue
                text = f"{title}{body}"
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{segment.doc_id}:{len(chunks)}",
                        doc_id=segment.doc_id,
                        chunk_index=len(chunks),
                        text=text,
                        token_count=self.count_tokens(text),
                        embedding_model=self.embedding_model,
                        embedding_dim=self.embedding_dim,
                        metadata=segment.metadata,
                    )
                )
        return chunks
