"""Web page and API: upload documents, ask questions, get answers with their sources.

    uvicorn advanced_rag.api:app     page: http://127.0.0.1:8000     API: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from advanced_rag.ingestion.loaders import _EXTENSION_MAP
from advanced_rag.llm_utils import LLM_ERRORS, explain
from advanced_rag.pipeline import RAGPipeline
from advanced_rag.schemas import DocumentInfo, IngestResult, Passage, RAGResponse

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
STATIC = Path(__file__).parent / "static"
# The page may only load its own files. A second wall against scripts hidden in documents.
PAGE_HEADERS = {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:"}
EXAMPLE = Path(__file__).parents[2] / "README.md"  # the page offers it as a first document


class AskRequest(BaseModel):
    """One question, with optional filters."""

    question: str = Field(min_length=3, max_length=1000)
    edition: str | None = Field(default=None, max_length=100)
    source: str | None = Field(default=None, max_length=300)
    doc_ids: list[str] | None = Field(default=None, min_length=1, max_length=1000)


def create_app(build_pipeline: Callable[[], RAGPipeline] = RAGPipeline.from_settings) -> FastAPI:
    """Build the app. Tests pass in a pipeline made of fakes."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load the models once at startup, not on the first request.
        app.state.pipeline = build_pipeline()
        app.state.pipeline.ensure_ready()
        yield
        app.state.pipeline.store.close()

    app = FastAPI(title="Advanced RAG", version="0.2.0", lifespan=lifespan)

    def pipeline(request: Request) -> RAGPipeline:
        return request.app.state.pipeline

    # Plain "def" (not "async def") on purpose: search and embedding block, so FastAPI runs
    # these in worker threads and one slow question does not freeze everyone else.

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)

    @app.get("/example", include_in_schema=False)
    def example() -> FileResponse:
        if not EXAMPLE.is_file():
            raise HTTPException(404, "The example is not installed")
        return FileResponse(EXAMPLE, media_type="text/markdown")

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        try:
            with pipeline(request).store.pool.connection(timeout=3) as conn:
                conn.execute("SELECT 1")
        except (psycopg.Error, TimeoutError) as exc:
            raise HTTPException(503, "database is not reachable") from exc
        return {"status": "ok"}

    @app.get("/documents")
    def documents(request: Request) -> list[DocumentInfo]:
        return pipeline(request).store.list_documents()

    @app.get("/documents/{doc_id}")
    def read_document(request: Request, doc_id: str) -> list[Passage]:
        passages = pipeline(request).store.document_passages(doc_id)
        if not passages:
            raise HTTPException(404, "This document is not stored")
        return passages

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_document(request: Request, doc_id: str) -> None:
        if not pipeline(request).store.delete_document(doc_id):
            raise HTTPException(404, "This document is not stored")

    @app.post("/documents", status_code=201)
    def add_document(
        request: Request,
        file: Annotated[UploadFile, File()],
        edition: Annotated[str, Form(min_length=1, max_length=100)] = "v1",
    ) -> IngestResult:
        # Keep only the last part of the name: "../../x.pdf" must not leave the temp folder.
        name = Path((file.filename or "").replace("\\", "/")).name
        if Path(name).suffix.lower() not in _EXTENSION_MAP:
            raise HTTPException(415, f"Supported file types: {', '.join(sorted(_EXTENSION_MAP))}")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // 1024**2} MB")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"upload{Path(name).suffix.lower()}"
            path.write_bytes(data)
            try:
                return pipeline(request).ingest_file(path, edition=edition, source_name=name)
            except (ValueError, RuntimeError) as exc:
                logger.warning("Could not read %s: %s", name, exc)
                raise HTTPException(422, "This file has no readable text or is damaged") from exc

    @app.post("/ask")
    def ask(request: Request, body: AskRequest) -> RAGResponse:
        try:
            return pipeline(request).ask(
                body.question, edition=body.edition, source=body.source, doc_ids=body.doc_ids
            )
        except LLM_ERRORS as exc:
            logger.warning("Gemini failed: %s", exc)
            raise HTTPException(503, explain(exc)) from exc

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
