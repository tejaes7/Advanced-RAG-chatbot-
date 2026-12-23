"""CLI entrypoint for ingesting a file or directory into pgvector."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from advanced_rag.config import get_settings
from advanced_rag.pipeline import RAGPipeline
from advanced_rag.storage.pgvector_store import DatabaseUnavailable


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into Advanced RAG pgvector store.")
    parser.add_argument("target", type=Path, help="Path to a document file or directory.")
    parser.add_argument("--edition", required=True, help="Document edition/version tag (e.g. v1, 2026.1).")
    args = parser.parse_args()
    if not args.target.exists():
        parser.error(f"{args.target} does not exist")

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    pipeline = RAGPipeline.from_settings(settings)
    try:
        pipeline.ensure_ready()
    except DatabaseUnavailable as exc:
        sys.exit(str(exc))

    if args.target.is_dir():
        results = pipeline.ingest_directory(args.target, edition=args.edition)
    else:
        results = [pipeline.ingest_file(args.target, edition=args.edition)]

    for r in results:
        print(f"  {r.source}: {'unchanged, skipped' if r.skipped else f'{r.chunks} chunks'}")
    print(f"Stored {sum(r.chunks for r in results)} chunks from {len(results)} file(s).")
    pipeline.store.close()


if __name__ == "__main__":
    main()
