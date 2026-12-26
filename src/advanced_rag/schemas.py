"""Typed Pydantic v2 data contracts shared across ingestion, retrieval, and generation."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DocType = Literal["pdf", "html", "markdown", "text"]


class StrictSchema(BaseModel):
    """Base schema rejecting unknown fields and stripping accidental outer whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DocumentMetadata(StrictSchema):
    """Provenance and quality metadata attached to each document segment and chunk."""

    source: str = Field(min_length=1, description="Filename, path, or source URL.")
    edition: str = Field(min_length=1, description="Document version or edition tag.")
    doc_type: DocType
    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None
    ocr_used: bool = False
    content_hash: str = Field(
        pattern=r"^[a-f0-9]{64}$",
        description="SHA-256 hex digest of normalized source content for idempotency.",
    )
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LoadedSegment(StrictSchema):
    """Extracted text unit (e.g., one PDF page or cleaned HTML document) prior to chunking."""

    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: DocumentMetadata


class ChunkRecord(StrictSchema):
    """Normalized text chunk paired with embedding provenance ready for pgvector storage."""

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    embedding_model: str = Field(min_length=1)
    embedding_dim: int = Field(gt=0)
    metadata: DocumentMetadata


class QueryPlan(StrictSchema):
    """Original user query plus decomposed search sub-queries."""

    original_query: str = Field(min_length=1)
    subqueries: list[str] = Field(min_length=1)


class RetrievedChunk(StrictSchema):
    """Candidate chunk with stage-by-stage retrieval and reranking scores."""

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    metadata: DocumentMetadata
    vector_score: float | None = None
    fts_score: float | None = None
    rrf_score: float | None = Field(default=None, ge=0.0)
    rerank_score: float | None = None


class Citation(StrictSchema):
    """Verifiable source reference backing a generated answer."""

    chunk_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    edition: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None
    quote: str | None = None


class IngestResult(StrictSchema):
    """What happened to one document."""

    source: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    chunks: int = Field(ge=0)
    skipped: bool = Field(default=False, description="True when nothing had changed.")


class DocumentInfo(StrictSchema):
    """One stored document, for the list on the web page."""

    doc_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    edition: str = Field(min_length=1)
    doc_type: DocType
    chunks: int = Field(ge=1)
    pages: int | None = Field(default=None, ge=1, description="Pages with text. None if it has none.")


class Passage(StrictSchema):
    """One stored piece of a document, for reading. Neighbouring pieces share some text."""

    chunk_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None
    text: str = Field(min_length=1)


class RAGResponse(StrictSchema):
    """Final grounded response returned by the RAG pipeline."""

    query: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    subqueries_used: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    insufficient_context: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)
