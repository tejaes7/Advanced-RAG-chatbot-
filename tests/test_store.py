"""Tests against a real PostgreSQL database: does the SQL do what we claim?"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from conftest import make_record
from pgvector import Vector
from psycopg_pool import ConnectionPool

from advanced_rag.storage import pgvector_store
from advanced_rag.storage.pgvector_store import DatabaseUnavailable, PgVectorStore

# Chosen so that English stemming and stop words do not change them.
DOCS = {
    "a": "postgres index postgres index postgres",
    "b": "postgres vector search",
    "c": "hnsw graph index for vector search with many many extra words here to make it long",
    "d": "banana bread recipe",
}


def _fill(store: PgVectorStore) -> None:
    records = [make_record(d, 0, t) for d, t in DOCS.items()]
    vectors = [[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0.2, 1, 0, 0], [0, 0, 0, 1]]
    store.upsert_document_chunks(records, vectors)


def _tokens(store: PgVectorStore, text: str) -> dict[str, int]:
    """Ask PostgreSQL how it splits a text, so the reference below uses the same words."""
    with store.pool.connection() as conn:
        rows = conn.execute(
            "SELECT lexeme, array_length(positions, 1) AS tf FROM unnest(to_tsvector('english', %s))",
            (text,),
        ).fetchall()
    return {r["lexeme"]: r["tf"] for r in rows}


def _reference_bm25(store: PgVectorStore, query: str, k1: float, b: float) -> dict[str, float]:
    """BM25 again, in plain Python, written from the formula and not from the SQL."""
    docs = {d: _tokens(store, t) for d, t in DOCS.items()}
    lengths = {d: sum(t.values()) for d, t in docs.items()}
    average = sum(lengths.values()) / len(lengths)
    scores: dict[str, float] = {}
    for word, query_count in _tokens(store, query).items():
        df = sum(word in t for t in docs.values())
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for doc, words in docs.items():
            if word in words:
                tf = words[word]
                norm = tf + k1 * (1 - b + b * lengths[doc] / average)
                scores[doc] = scores.get(doc, 0.0) + query_count * idf * tf * (k1 + 1) / norm
    return scores


@pytest.mark.parametrize("query", ["postgres index", "hnsw vector search", "index index graph"])
@pytest.mark.parametrize(("k1", "b"), [(1.2, 0.75), (0.9, 0.4), (2.0, 0.0)])
def test_sql_bm25_matches_plain_python(store: PgVectorStore, query: str, k1: float, b: float) -> None:
    _fill(store)
    store.bm25_k1, store.bm25_b = k1, b
    got = {c.doc_id: c.fts_score for c in store.search_fts(query, mode="bm25")}
    expected = _reference_bm25(store, query, k1, b)
    assert got.keys() == expected.keys()
    for doc, score in expected.items():
        assert got[doc] == pytest.approx(score, rel=1e-9)


def test_all_words_mode_misses_what_bm25_finds(store: PgVectorStore) -> None:
    """The bug that started this project: one unmatched word used to return nothing."""
    _fill(store)
    question = "which hnsw index settings does postgres recommend"
    assert store.search_fts(question, mode="all") == []
    assert {c.doc_id for c in store.search_fts(question, mode="bm25")} == {"a", "b", "c"}
    assert {c.doc_id for c in store.search_fts(question, mode="any")} == {"a", "b", "c"}


def test_vector_search_order_and_exact_mode_agree(store: PgVectorStore) -> None:
    _fill(store)
    fast = [c.doc_id for c in store.search_vector([1, 0, 0, 0], top_k=3)]
    exact = [c.doc_id for c in store.search_vector([1, 0, 0, 0], top_k=3, exact=True)]
    assert fast == exact
    assert exact == ["a", "b", "c"]


def test_filtered_vector_search_still_returns_enough_results(store: PgVectorStore) -> None:
    """300 chunks of the wrong edition sit closer to the query than the 5 right ones."""
    store._max_connections = 1  # one connection, so the settings below apply to every search
    wrong = [make_record(f"old{i}", 0, f"old text {i}", edition="v1") for i in range(300)]
    right = [make_record(f"new{i}", 0, f"new text {i}", edition="v2") for i in range(5)]
    store.upsert_document_chunks(wrong, [[1, i / 1e4, 0, 0] for i in range(300)])
    store.upsert_document_chunks(right, [[0.2, 1, i / 1e3, 0] for i in range(5)])
    plain = "SELECT 1 FROM rag_chunks WHERE edition = 'v2' ORDER BY embedding <=> %s LIMIT 5"
    with store.pool.connection() as conn:
        conn.execute("SET enable_seqscan = off")  # use the HNSW index even on a small table
        conn.execute("SET enable_sort = off")
        conn.execute("SET hnsw.ef_search = 10")
        conn.execute("SET hnsw.iterative_scan = off")
        without_setting = conn.execute(plain, (Vector([1, 0, 0, 0]),)).fetchall()
    assert without_setting == [], "expected the filter to remove every result"

    hits = store.search_vector([1, 0, 0, 0], top_k=5, edition="v2", ef_search=10)
    assert {c.doc_id for c in hits} == {f"new{i}" for i in range(5)}


def test_replacing_a_document_leaves_nothing_behind(store: PgVectorStore) -> None:
    store.upsert_document_chunks(
        [make_record("x", 0, "first version zebra"), make_record("x", 1, "second part")],
        [[1, 0, 0, 0], [0, 1, 0, 0]],
        fingerprints={"x": "1" * 64},
    )
    assert store.document_fingerprint("x") == "1" * 64
    store.upsert_document_chunks(
        [make_record("x", 0, "new version")], [[0, 0, 1, 0]], fingerprints={"x": "2" * 64}
    )
    assert store.document_fingerprint("x") == "2" * 64
    assert store.search_fts("zebra") == []
    assert len(store.search_vector([1, 0, 0, 0], top_k=10)) == 1
    with store.pool.connection() as conn:
        orphans = conn.execute(
            "SELECT count(*) AS n FROM rag_postings p LEFT JOIN rag_chunks c USING (chunk_id) "
            "WHERE c.chunk_id IS NULL"
        ).fetchone()
    assert orphans["n"] == 0


def test_failed_write_changes_nothing(store: PgVectorStore) -> None:
    _fill(store)
    twice = [make_record("a", 0, "new text"), make_record("a", 0, "same id again")]
    with pytest.raises(Exception, match="duplicate key"):
        store.upsert_document_chunks(twice, [[1, 0, 0, 0], [1, 0, 0, 0]])
    assert store.search_fts("postgres index")[0].text == DOCS["a"]


def test_question_text_cannot_inject_sql(store: PgVectorStore) -> None:
    _fill(store)
    for nasty in ["'; DROP TABLE rag_chunks; --", "a & | ! (", "%(k1)s %s", "\\", "the of and"]:
        for mode in ("bm25", "any", "all"):
            store.search_fts(nasty, mode=mode)
        store.search_vector([1, 0, 0, 0], source=nasty)
    assert len(store.search_vector([1, 0, 0, 0], top_k=10)) == len(DOCS)


def test_simultaneous_first_searches_share_one_pool(
    store: PgVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Found while running the evaluation: four threads each opened their own pool."""
    created: list[object] = []

    class SlowPool(ConnectionPool):
        def __init__(self, *args: object, **kwargs: object) -> None:
            created.append(self)
            time.sleep(0.05)  # keep the door open long enough for the other threads
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(pgvector_store, "ConnectionPool", SlowPool)
    store.close()
    with ThreadPoolExecutor(8) as threads:
        pools = list(threads.map(lambda _: store.pool, range(8)))
    assert len(created) == 1
    assert all(pool is pools[0] for pool in pools)


def test_search_works_after_the_database_dropped_the_connection(store: PgVectorStore) -> None:
    """Online databases that fall asleep do this. The next question must still work."""
    _fill(store)
    with store.pool.connection() as conn:
        pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
    with psycopg.connect(store._database_url) as other:
        other.execute("SELECT pg_terminate_backend(%s)", (pid,))
    assert store.search_fts("banana")[0].doc_id == "d"


def test_the_default_schema_sends_no_connection_options() -> None:
    """Poolers such as PgBouncer refuse them, and "public" needs none."""
    url = "postgresql://nobody@localhost/none"
    assert PgVectorStore(database_url=url, embedding_dim=4)._connect_options == {}
    assert "mine" in PgVectorStore(database_url=url, embedding_dim=4, schema="mine")._connect_options["options"]


def test_store_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="schema name"):
        PgVectorStore(database_url="postgresql://x", embedding_dim=4, schema="bad; drop")
    with pytest.raises(ValueError, match="positive"):
        PgVectorStore(database_url="postgresql://x", embedding_dim=0)
    with pytest.raises(ValueError, match="public"):
        PgVectorStore(database_url="postgresql://x", embedding_dim=4).drop_schema()


def test_a_missing_database_gives_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pgvector_store, "CONNECT_SECONDS", 1)
    nobody_there = PgVectorStore(database_url="postgresql://u:p@127.0.0.1:9/none", embedding_dim=4)
    with pytest.raises(DatabaseUnavailable, match="docker compose up -d"):
        nobody_there.ensure_schema()
    with pytest.raises(DatabaseUnavailable, match="docker compose up -d"):
        nobody_there.search_fts("anything")


def test_documents_are_listed_with_their_size(store: PgVectorStore) -> None:
    assert store.list_documents() == []
    records = [make_record("b", 0, "one"), make_record("a", 0, "two"), make_record("a", 1, "three")]
    records += [make_record("a", 2, "four", edition="v2")]
    for page, record in enumerate(records[1:3], start=1):
        record.metadata.page_number = page
    store.upsert_document_chunks(records, [[1, 0, 0, 0]] * 4)
    found = [(d.source, d.edition, d.chunks, d.pages) for d in store.list_documents()]
    assert found == [("a.txt", "v1", 2, 2), ("a.txt", "v2", 1, None), ("b.txt", "v1", 1, None)]


def test_search_can_be_limited_to_chosen_documents(store: PgVectorStore) -> None:
    _fill(store)
    by_meaning = store.search_vector([1, 0, 0, 0], top_k=10, doc_ids=["b", "d"])
    assert [c.doc_id for c in by_meaning] == ["b", "d"]
    assert [c.doc_id for c in store.search_fts("postgres vector", doc_ids=["b", "d"])] == ["b"]
    assert store.search_vector([1, 0, 0, 0], top_k=10, doc_ids=[]) == []


def test_a_document_can_be_read_in_order_and_removed(store: PgVectorStore) -> None:
    records = [make_record("a", 1, "second"), make_record("a", 0, "first"), make_record("b", 0, "other")]
    store.upsert_document_chunks(records, [[1, 0, 0, 0]] * 3, fingerprints={"a": "f" * 64})
    assert [p.text for p in store.document_passages("a")] == ["first", "second"]
    assert store.delete_document("a") and not store.delete_document("a")
    assert store.document_passages("a") == [] and store.document_fingerprint("a") is None
    assert store.search_fts("first second") == []
    assert [d.source for d in store.list_documents()] == ["b.txt"]
