"""API tests: a fake pipeline, so no database, models or API key are needed."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from fastapi.testclient import TestClient
from google.genai.errors import APIError

from advanced_rag import api
from advanced_rag.schemas import IngestResult, RAGResponse


class FakePipeline:
    """Remembers what it was asked to do."""

    def __init__(self) -> None:
        self.files: list[tuple[str, str, bytes]] = []
        self.closed = False
        self.database_up = True
        self.store = SimpleNamespace(pool=self, close=self._close)

    def _close(self) -> None:
        self.closed = True

    def ensure_ready(self) -> None: ...

    def connection(self, timeout: float) -> object:
        if not self.database_up:
            raise psycopg.OperationalError("down")
        return nullcontext(SimpleNamespace(execute=lambda _sql: None))

    def ingest_file(self, path: Path, *, edition: str, source_name: str) -> IngestResult:
        data = path.read_bytes()
        if not data:
            raise ValueError("Document is empty: C:/secret/path")
        self.files.append((source_name, edition, data))
        return IngestResult(source=source_name, doc_id="d1", chunks=1)

    def ask(self, question: str, *, edition: str | None, source: str | None) -> RAGResponse:
        return RAGResponse(query=question, answer=f"edition={edition} source={source}")


@pytest.fixture
def fake() -> FakePipeline:
    return FakePipeline()


@pytest.fixture
def client(fake: FakePipeline) -> Iterator[TestClient]:
    with TestClient(api.create_app(lambda: fake)) as test_client:
        yield test_client
    assert fake.closed, "the database pool must be closed at shutdown"


def test_ask_passes_the_filters_on(client: TestClient) -> None:
    reply = client.post("/ask", json={"question": "What is RRF?", "edition": "v2"})
    assert reply.status_code == 200
    assert reply.json()["answer"] == "edition=v2 source=None"


def test_a_busy_language_model_is_a_clear_error(client: TestClient, fake: FakePipeline) -> None:
    def busy(*_args: object, **_kwargs: object) -> RAGResponse:
        raise APIError(429, {"error": {"code": 429, "message": "quota of project 1234 exceeded"}})

    fake.ask = busy
    reply = client.post("/ask", json={"question": "What is RRF?"})
    assert reply.status_code == 503
    assert "Try again" in reply.json()["detail"] and "1234" not in reply.text


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "x" * 1001}])
def test_bad_questions_are_refused(client: TestClient, body: dict[str, str]) -> None:
    assert client.post("/ask", json=body).status_code == 422


def test_upload_uses_only_the_file_name(client: TestClient, fake: FakePipeline) -> None:
    for sent in ("notes.txt", "../../notes.txt", "..\\..\\notes.txt"):
        reply = client.post("/documents", files={"file": (sent, b"hello")}, data={"edition": "v3"})
        assert reply.status_code == 201
    assert fake.files == [("notes.txt", "v3", b"hello")] * 3


def test_upload_limits(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.post("/documents", files={"file": ("a.exe", b"MZ")}).status_code == 415
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/documents", files={"file": ("a.txt", b"x" * 11)}).status_code == 413
    assert client.post("/documents", files={"file": ("a.txt", b"x" * 10)}).status_code == 201


def test_unreadable_file_does_not_leak_paths(client: TestClient) -> None:
    reply = client.post("/documents", files={"file": ("empty.txt", b"")})
    assert reply.status_code == 422
    assert "secret" not in reply.text


def test_health_reports_a_missing_database(client: TestClient, fake: FakePipeline) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    fake.database_up = False
    assert client.get("/health").status_code == 503
