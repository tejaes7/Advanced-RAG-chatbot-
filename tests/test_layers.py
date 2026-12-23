"""Unit tests for ingestion, RRF hybrid fusion, query decomposition, and grounded generation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest
from conftest import fake_token_count
from google.genai.errors import APIError
from httpx2 import ConnectError

from advanced_rag.generation.generator import AnswerGenerator, _GeneratedAnswer
from advanced_rag.ingestion.chunker import RecursiveTokenChunker
from advanced_rag.ingestion.loaders import DocumentLoader, sha256_hex
from advanced_rag.llm_utils import call_with_retries, explain
from advanced_rag.retrieval.hybrid_search import reciprocal_rank_fusion
from advanced_rag.retrieval.query_decomposer import QueryDecomposer, _DecomposedQueries
from advanced_rag.retrieval.reranker import FlashRankReranker
from advanced_rag.schemas import DocumentMetadata, LoadedSegment, RetrievedChunk


def _make_chunk(
    chunk_id: str,
    *,
    vector_score: float | None = None,
    fts_score: float | None = None,
    text: str = "sample passage",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        chunk_index=0,
        text=text,
        metadata=DocumentMetadata(
            source="guide.pdf",
            edition="v1",
            doc_type="pdf",
            page_number=1,
            content_hash=sha256_hex(text),
        ),
        vector_score=vector_score,
        fts_score=fts_score,
    )


def test_loader_extracts_html_and_rejects_unknown_extension(tmp_path: Path) -> None:
    html_file = tmp_path / "doc.html"
    html_file.write_text(
        "<html><head><title>RAG Guide</title></head>"
        "<body><nav>Home | Pricing</nav><main><p>Hybrid search combines BM25 and dense vectors.</p></main></body></html>",
        encoding="utf-8",
    )
    loader = DocumentLoader()
    segments = loader.load(html_file, edition="2026.1")
    assert len(segments) == 1
    assert segments[0].metadata.doc_type == "html"
    assert segments[0].metadata.edition == "2026.1"
    assert segments[0].metadata.section == "RAG Guide"
    assert "Hybrid search" in segments[0].text

    bad = tmp_path / "archive.zip"
    bad.write_bytes(b"PK")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        loader.load(bad, edition="2026.1")


def test_loader_pdf_native_and_ocr_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    native_pdf = tmp_path / "native.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "PostgreSQL pgvector supports HNSW indexes for cosine distance.")
    doc.save(native_pdf)
    doc.close()

    loader = DocumentLoader(min_pdf_chars_before_ocr=20)
    segments = loader.load(native_pdf, edition="v1")
    assert len(segments) == 1
    assert segments[0].metadata.ocr_used is False
    assert segments[0].metadata.page_number == 1

    blank_pdf = tmp_path / "scanned.pdf"
    doc2 = pymupdf.open()
    doc2.new_page()
    doc2.save(blank_pdf)
    doc2.close()

    monkeypatch.setattr(loader, "_ocr_pdf_page", lambda _page: "Recovered OCR text from scan")
    ocr_segments = loader.load(blank_pdf, edition="v1")
    assert len(ocr_segments) == 1
    assert ocr_segments[0].metadata.ocr_used is True
    assert "Recovered OCR text" in ocr_segments[0].text


def _chunker(size: int = 60, overlap: int = 15, limit: int = 512) -> RecursiveTokenChunker:
    return RecursiveTokenChunker(
        chunk_size=size,
        chunk_overlap=overlap,
        count_tokens=fake_token_count,
        max_tokens=limit,
        embedding_model="fake",
        embedding_dim=4,
    )


def _segment(text: str, section: str | None = None) -> LoadedSegment:
    return LoadedSegment(
        doc_id="doc1",
        text=text,
        metadata=DocumentMetadata(
            source="notes.txt", edition="v2", doc_type="text", section=section,
            content_hash=sha256_hex(text),
        ),
    )


def test_chunks_fit_the_limit_and_lose_no_words() -> None:
    words = [f"word{i}" for i in range(500)]
    text = " ".join(words)
    chunks = _chunker().chunk_segments([_segment(text, section="A Short Title")])
    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.token_count <= 60 for c in chunks)
    assert {w for c in chunks for w in c.text.split()} >= set(words)
    # Neighbouring chunks share words, so a sentence on the border is whole in one of them.
    for left, right in zip(chunks, chunks[1:], strict=False):
        assert set(left.text.split()) & set(right.text.split()) - {"A", "Short", "Title"}


def test_only_the_title_is_added_to_the_searchable_text() -> None:
    with_title = _chunker().chunk_segments([_segment("Body text here.", section="RAG Guide")])
    assert with_title[0].text == "RAG Guide\nBody text here."
    without = _chunker().chunk_segments([_segment("Body text here.")])
    assert without[0].text == "Body text here."


def test_chunker_refuses_chunks_the_model_cannot_read() -> None:
    with pytest.raises(ValueError, match="would be ignored"):
        _chunker(size=600, limit=512)
    with pytest.raises(ValueError, match="smaller"):
        _chunker(size=50, overlap=50)


def test_reciprocal_rank_fusion_merges_and_scores_correctly() -> None:
    vec_list = [
        _make_chunk("c1", vector_score=0.91),
        _make_chunk("c2", vector_score=0.84),
    ]
    fts_list = [
        _make_chunk("c2", fts_score=0.77),
        _make_chunk("c3", fts_score=0.52),
    ]
    fused = reciprocal_rank_fusion([vec_list, fts_list], rrf_k=60, top_k=2)

    assert [c.chunk_id for c in fused] == ["c2", "c1"]
    # c2 is rank 2 in vec_list and rank 1 in fts_list -> 1/62 + 1/61
    assert fused[0].rrf_score == pytest.approx((1 / 62) + (1 / 61))
    assert fused[0].vector_score == pytest.approx(0.84)
    assert fused[0].fts_score == pytest.approx(0.77)


def test_rank_fusion_weights_can_flip_the_order() -> None:
    by_meaning, by_words = [_make_chunk("m")], [_make_chunk("w")]
    first = [c.chunk_id for c in reciprocal_rank_fusion([by_meaning, by_words], weights=[2, 1])]
    assert first == ["m", "w"]
    second = [c.chunk_id for c in reciprocal_rank_fusion([by_meaning, by_words], weights=[1, 2])]
    assert second == ["w", "m"]
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion([by_meaning, by_words], weights=[1])


def test_reranker_scores_each_passage_alone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """In a group, the compressed model's scores shift with the neighbours (see reranker.py)."""
    group_sizes: list[int] = []

    class FakeRanker:
        def __init__(self, **_options: object) -> None:
            pass

        def rerank(self, request: object) -> list[dict[str, object]]:
            group_sizes.append(len(request.passages))
            return [{**p, "score": len(p["text"])} for p in request.passages]

    monkeypatch.setattr("advanced_rag.retrieval.reranker.Ranker", FakeRanker)
    reranker = FlashRankReranker(model_name="fake", cache_dir=tmp_path, top_k=2)
    chunks = [_make_chunk("a", text="x"), _make_chunk("b", text="xxx"), _make_chunk("c", text="xx")]
    assert [c.chunk_id for c in reranker.rerank("question", chunks)] == ["b", "c"]
    assert group_sizes == [1, 1, 1]
    assert reranker.rerank("question", []) == []


def test_query_decomposer_dedups_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_client = MagicMock()
    decomposer = QueryDecomposer(client=dummy_client, model="gemini-3.8-flash", max_subqueries=2)

    monkeypatch.setattr(
        "advanced_rag.retrieval.query_decomposer.generate_structured",
        lambda *_args, **_kwargs: _DecomposedQueries(
            subqueries=["What is RRF?", "what is rrf?", "How does HNSW work?", "Extra query"]
        ),
    )
    plan = decomposer.decompose("Explain RRF and HNSW")
    assert plan.subqueries == ["What is RRF?", "How does HNSW work?"]

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("API quota exhausted")

    monkeypatch.setattr("advanced_rag.retrieval.query_decomposer.generate_structured", _boom)
    fallback = decomposer.decompose("Explain RRF and HNSW")
    assert fallback.subqueries == ["Explain RRF and HNSW"]


def test_answer_generator_filters_hallucinated_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_client = MagicMock()
    generator = AnswerGenerator(client=dummy_client, model="gemini-3.8-flash")

    empty_resp = generator.generate(query="Test?", chunks=[], subqueries_used=["Test?"])
    assert empty_resp.insufficient_context is True
    assert empty_resp.citations == []

    real_chunk = _make_chunk("doc1:0", text="RRF combines multiple rankings cleanly.")
    monkeypatch.setattr(
        "advanced_rag.generation.generator.generate_structured",
        lambda *_args, **_kwargs: _GeneratedAnswer(
            answer="RRF fuses multiple ranked lists.",
            cited_chunk_ids=["doc1:0", "hallucinated_id"],
            insufficient_context=False,
        ),
    )
    resp = generator.generate(
        query="What is RRF?",
        chunks=[real_chunk],
        subqueries_used=["What is RRF?"],
    )
    assert [c.chunk_id for c in resp.citations] == ["doc1:0"]
    assert resp.citations[0].edition == "v1"
    assert resp.insufficient_context is False

    # Only an invented source: the answer must not look like a normal one.
    monkeypatch.setattr(
        "advanced_rag.generation.generator.generate_structured",
        lambda *_args, **_kwargs: _GeneratedAnswer(answer="Sure.", cited_chunk_ids=["made_up"]),
    )
    no_source = generator.generate(query="Test?", chunks=[real_chunk], subqueries_used=["Test?"])
    assert no_source.citations == [] and no_source.insufficient_context is True


def over_limit(quota: str) -> APIError:
    details = [{"violations": [{"quotaId": quota}]}, {"retryDelay": "39s"}]
    return APIError(429, {"error": {"code": 429, "details": details}})


def test_retries_wait_as_long_as_google_asks(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr("advanced_rag.llm_utils.time.sleep", waits.append)

    def replies(*items: object):
        queue = iter(items)

        def call() -> str:
            item = next(queue)
            if isinstance(item, Exception):
                raise item
            return str(item)

        return call

    assert call_with_retries(replies(over_limit("RequestsPerMinute"), "answer")) == "answer"
    assert len(waits) == 1 and 39 <= waits[0] < 40

    # The daily limit is used up: waiting 39 seconds will not help, so fail at once.
    with pytest.raises(APIError):
        call_with_retries(replies(over_limit("RequestsPerDay"), "never reached"))
    assert len(waits) == 1


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (over_limit("RequestsPerMinute"), "Try again in a minute"),
        (over_limit("RequestsPerDay"), "midnight"),
        (APIError(400, {"error": {"code": 400, "message": "API key not valid"}}), "GEMINI_API_KEY"),
        (ConnectError("no route"), "internet"),
    ],
)
def test_each_failure_is_explained_in_plain_words(error: Exception, words: str) -> None:
    assert words in explain(error)
