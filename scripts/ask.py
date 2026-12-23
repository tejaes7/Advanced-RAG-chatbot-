"""CLI entrypoint for querying the Advanced RAG pipeline."""

from __future__ import annotations

import argparse
import logging
import sys

from advanced_rag.config import get_settings
from advanced_rag.llm_utils import LLM_ERRORS, explain
from advanced_rag.pipeline import RAGPipeline
from advanced_rag.storage.pgvector_store import DatabaseUnavailable


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question against the indexed RAG corpus.")
    parser.add_argument("question", help="User question to answer.")
    parser.add_argument("--edition", default=None, help="Optional edition filter.")
    parser.add_argument("--source", default=None, help="Optional source filename filter.")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    pipeline = RAGPipeline.from_settings(settings)
    with pipeline.store:
        try:
            response = pipeline.ask(args.question, edition=args.edition, source=args.source)
        except LLM_ERRORS as exc:
            sys.exit(explain(exc))
        except DatabaseUnavailable as exc:
            sys.exit(str(exc))

    print("\n=== Sub-queries ===")
    for idx, sq in enumerate(response.subqueries_used, start=1):
        print(f"  {idx}. {sq}")

    print("\n=== Answer ===")
    print(response.answer)
    if response.insufficient_context:
        print("\n[Note: Insufficient context flagged]")

    print("\n=== Citations ===")
    if not response.citations:
        print("  (none)")
    for cit in response.citations:
        page = f"p.{cit.page_number}" if cit.page_number is not None else "n/a"
        print(f"  - [{cit.chunk_id}] {cit.source} (edition={cit.edition}, {page})")

    print("\n=== Time per step (ms) ===")
    print("  " + ", ".join(f"{step} {ms:.0f}" for step, ms in response.timings_ms.items()))


if __name__ == "__main__":
    main()
