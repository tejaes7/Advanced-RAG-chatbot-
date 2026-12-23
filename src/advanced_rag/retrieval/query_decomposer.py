"""Query decomposition using Gemini structured output with safe fallback."""

from __future__ import annotations

import logging

from google import genai
from pydantic import BaseModel, Field

from advanced_rag.config import Settings
from advanced_rag.generation.prompts import QUERY_DECOMPOSITION_SYSTEM_PROMPT
from advanced_rag.llm_utils import create_gemini_client, generate_structured
from advanced_rag.schemas import QueryPlan

logger = logging.getLogger(__name__)

# Splitting the question is optional, so it must not hold up the answer for long.
TIMEOUT_SECONDS = 15


class _DecomposedQueries(BaseModel):
    subqueries: list[str] = Field(min_length=1)


class QueryDecomposer:
    """Break complex questions into focused sub-queries for hybrid retrieval."""

    def __init__(
        self,
        *,
        client: genai.Client,
        model: str,
        enabled: bool = True,
        max_subqueries: int = 3,
        max_retries: int = 0,  # optional step: if it fails, use the question as it is
    ) -> None:
        self._client = client
        self.model = model
        self.enabled = enabled
        self.max_subqueries = max_subqueries
        self.max_retries = max_retries

    @classmethod
    def from_settings(cls, settings: Settings) -> "QueryDecomposer":
        """Create a `QueryDecomposer` from application settings."""
        client = create_gemini_client(
            settings.gemini_api_key.get_secret_value(),
            timeout_seconds=min(TIMEOUT_SECONDS, settings.llm_timeout_seconds),
        )
        return cls(
            client=client,
            model=settings.llm_model,
            enabled=settings.enable_query_decomposition,
            max_subqueries=settings.max_subqueries,
        )

    def decompose(self, query: str) -> QueryPlan:
        """Return a `QueryPlan`, falling back to `[query]` if disabled or on API error."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty")

        if not self.enabled:
            return QueryPlan(original_query=cleaned, subqueries=[cleaned])

        prompt = (
            f"User question:\n{cleaned}\n\n"
            f"Return at most {self.max_subqueries} search sub-queries."
        )
        try:
            parsed = generate_structured(
                self._client,
                model=self.model,
                system_instruction=QUERY_DECOMPOSITION_SYSTEM_PROMPT,
                contents=prompt,
                schema_cls=_DecomposedQueries,
                max_retries=self.max_retries,
            )
            deduped = _deduplicate_queries(parsed.subqueries, limit=self.max_subqueries)
            if deduped:
                return QueryPlan(original_query=cleaned, subqueries=deduped)
        except Exception as exc:
            reason = getattr(exc, "code", type(exc).__name__)
            logger.warning("Could not split the question (%s), so it is used as it is", reason)

        return QueryPlan(original_query=cleaned, subqueries=[cleaned])


def _deduplicate_queries(queries: list[str], *, limit: int) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in queries:
        q = " ".join(item.split()).strip()
        key = q.casefold()
        if q and key not in seen:
            seen.add(key)
            result.append(q)
            if len(result) >= limit:
                break
    return result
