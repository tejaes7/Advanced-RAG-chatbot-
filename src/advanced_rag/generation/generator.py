"""Grounded answer generation using Google Gemini with citation verification."""

from __future__ import annotations

from collections.abc import Sequence

from google import genai
from pydantic import BaseModel, Field

from advanced_rag.config import Settings
from advanced_rag.generation.prompts import RAG_SYSTEM_PROMPT
from advanced_rag.llm_utils import create_gemini_client, generate_structured
from advanced_rag.schemas import Citation, RAGResponse, RetrievedChunk


class _GeneratedAnswer(BaseModel):
    answer: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    insufficient_context: bool = False


class AnswerGenerator:
    """Synthesize a citation-backed answer strictly from reranked context chunks."""

    def __init__(
        self,
        *,
        client: genai.Client,
        model: str,
        max_retries: int = 3,
    ) -> None:
        self._client = client
        self.model = model
        self.max_retries = max_retries

    @classmethod
    def from_settings(cls, settings: Settings) -> "AnswerGenerator":
        """Create an `AnswerGenerator` from application settings."""
        client = create_gemini_client(
            settings.gemini_api_key.get_secret_value(),
            timeout_seconds=settings.llm_timeout_seconds,
        )
        return cls(
            client=client,
            model=settings.llm_model,
            max_retries=settings.llm_max_retries,
        )

    def generate(
        self,
        *,
        query: str,
        chunks: Sequence[RetrievedChunk],
        subqueries_used: Sequence[str],
    ) -> RAGResponse:
        """Generate a grounded `RAGResponse` and verify every cited chunk ID."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty")

        if not chunks:
            return RAGResponse(
                query=cleaned,
                answer="No relevant passages were found in the indexed documents to answer this question.",
                citations=[],
                subqueries_used=list(subqueries_used),
                retrieved_chunks=[],
                insufficient_context=True,
            )

        context_block = _format_context(chunks)
        prompt = f"User question:\n{cleaned}\n\n<context>\n{context_block}\n</context>"

        parsed = generate_structured(
            self._client,
            model=self.model,
            system_instruction=RAG_SYSTEM_PROMPT,
            contents=prompt,
            schema_cls=_GeneratedAnswer,
            max_retries=self.max_retries,
        )

        chunk_map = {c.chunk_id: c for c in chunks}
        citations: list[Citation] = []
        seen_cids: set[str] = set()
        for cid in parsed.cited_chunk_ids:
            if cid in chunk_map and cid not in seen_cids:
                seen_cids.add(cid)
                src = chunk_map[cid]
                citations.append(
                    Citation(
                        chunk_id=src.chunk_id,
                        source=src.metadata.source,
                        edition=src.metadata.edition,
                        page_number=src.metadata.page_number,
                        section=src.metadata.section,
                        quote=src.text[:200],
                    )
                )

        return RAGResponse(
            query=cleaned,
            answer=parsed.answer,
            citations=citations,
            subqueries_used=list(subqueries_used),
            retrieved_chunks=list(chunks),
            # An answer that names no valid source is never shown as a normal answer.
            insufficient_context=parsed.insufficient_context or not citations,
        )


def _format_context(chunks: Sequence[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        page_str = str(chunk.metadata.page_number) if chunk.metadata.page_number is not None else "n/a"
        blocks.append(
            f"[chunk_id={chunk.chunk_id} | source={chunk.metadata.source} | "
            f"edition={chunk.metadata.edition} | page={page_str}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)
