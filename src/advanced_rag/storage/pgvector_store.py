"""PostgreSQL storage: pgvector finds similar meaning, an inverted index finds exact words.

Two indexes over the same chunks:

* ``rag_chunks.embedding``  HNSW index over dense vectors (meaning).
* ``rag_postings``          word -> chunk table, ranked with BM25 (exact words).

Why not PostgreSQL's built-in ``ts_rank``? It has no IDF, so a rare word ("HNSW") counts no more
than a common one ("index"). ``evals/run_retrieval.py`` measures how much that costs.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from typing import Literal

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

from advanced_rag.config import Settings
from advanced_rag.schemas import (
    ChunkRecord,
    DocumentInfo,
    DocumentMetadata,
    Passage,
    RetrievedChunk,
)

LexicalMode = Literal["bm25", "any", "all"]

# Without a limit, "localhost" can hang on Windows: it means two addresses, and the database
# library waits its full time limit (130 s) on the first one, even if nothing listens there.
CONNECT_SECONDS = 5


class DatabaseUnavailable(psycopg.OperationalError):
    """The database did not answer, or refused the login."""

    def __init__(self, reason: Exception) -> None:
        super().__init__(
            f"The database does not answer ({' '.join(str(reason).split())}). "
            "Start it with 'docker compose up -d', and check DATABASE_URL in .env."
        )

_COLUMNS = """
    r.chunk_id, r.doc_id, r.chunk_index, r.text, r.source, r.edition, r.doc_type,
    r.page_number, r.section, r.ocr_used, r.content_hash, r.ingested_at
"""

# Turn a question into "word1 | word2 | ..." so a chunk matching ANY word is a candidate.
_ANY_WORD_QUERY = "replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery"
# PostgreSQL's web-search syntax joins the words with AND, so a chunk must contain ALL of them.
_ALL_WORDS_QUERY = "websearch_to_tsquery('english', %(query)s)"


class PgVectorStore:
    """Chunks, vectors and postings in one database, always updated in one transaction."""

    def __init__(
        self,
        *,
        database_url: str,
        embedding_dim: int,
        schema: str = "public",
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        hnsw_ef_search: int = 100,
        max_connections: int = 4,
    ) -> None:
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema):
            raise ValueError(f"Invalid PostgreSQL schema name: {schema!r}")
        self._database_url = database_url
        self.embedding_dim = embedding_dim
        self.schema = schema
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.hnsw_ef_search = hnsw_ef_search
        self._max_connections = max_connections
        self._pool: ConnectionPool | None = None
        self._pool_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> PgVectorStore:
        """Create a store from application settings."""
        return cls(
            database_url=settings.database_url.get_secret_value(),
            embedding_dim=settings.embedding_dim,
            bm25_k1=settings.bm25_k1,
            bm25_b=settings.bm25_b,
            hnsw_ef_search=settings.hnsw_ef_search,
        )

    # ------------------------------------------------------------------ connections

    @property
    def _connect_options(self) -> dict[str, str]:
        """Use our own schema, if there is one.

        "public" is PostgreSQL's default, so nothing is sent for it: connection poolers such as
        PgBouncer, which online databases put in front, refuse this option.
        """
        return {} if self.schema == "public" else {"options": f"-c search_path={self.schema},public"}

    @property
    def pool(self) -> ConnectionPool:
        """Open the pool on first use: a new connection per query costs more than the search.

        The lock matters: without it, searches that start at the same moment each open a pool.
        """
        with self._pool_lock:
            if self._pool is None:
                pool = ConnectionPool(
                    self._database_url,
                    min_size=1,
                    max_size=self._max_connections,
                    kwargs={
                        "connect_timeout": CONNECT_SECONDS,
                        "row_factory": dict_row,
                        **self._connect_options,
                    },
                    configure=register_vector,
                    # An online database that falls asleep drops its connections. Test each one
                    # before use, and replace it if it is dead.
                    check=ConnectionPool.check_connection,
                    open=True,
                )
                try:
                    pool.wait(timeout=3 * CONNECT_SECONDS)
                except PoolTimeout as exc:
                    pool.close()
                    raise DatabaseUnavailable(exc) from exc
                self._pool = pool
            return self._pool

    def close(self) -> None:
        """Close the pool. Safe to call twice."""
        with self._pool_lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    def __enter__(self) -> PgVectorStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ schema

    def ensure_schema(self) -> None:
        """Create the extension, tables and indexes if they are missing.

        Uses a plain connection: ``register_vector`` fails until the extension exists, so the
        pool must not open first on an empty database.
        """
        ddl = f"""
        CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
        CREATE SCHEMA IF NOT EXISTS {self.schema};

        CREATE TABLE IF NOT EXISTS rag_documents (
            doc_id TEXT PRIMARY KEY,
            fingerprint CHAR(64) NOT NULL,
            chunk_count INTEGER NOT NULL,
            ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE IF NOT EXISTS rag_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            source TEXT NOT NULL,
            edition TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            page_number INTEGER,
            section TEXT,
            ocr_used BOOLEAN NOT NULL DEFAULT FALSE,
            content_hash CHAR(64) NOT NULL,
            embedding_model TEXT NOT NULL,
            embedding_dim INTEGER NOT NULL,
            embedding vector({int(self.embedding_dim)}) NOT NULL,
            fts_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
            doc_len INTEGER NOT NULL DEFAULT 0,
            ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        CREATE TABLE IF NOT EXISTS rag_postings (
            lexeme TEXT NOT NULL,
            chunk_id TEXT NOT NULL REFERENCES rag_chunks (chunk_id) ON DELETE CASCADE,
            tf INTEGER NOT NULL,
            PRIMARY KEY (lexeme, chunk_id)
        );

        CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw
            ON rag_chunks USING hnsw (embedding vector_cosine_ops);
        CREATE INDEX IF NOT EXISTS idx_rag_chunks_fts_gin ON rag_chunks USING gin (fts_tsv);
        CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_edition ON rag_chunks (doc_id, edition);
        CREATE INDEX IF NOT EXISTS idx_rag_chunks_source_edition ON rag_chunks (source, edition);
        CREATE INDEX IF NOT EXISTS idx_rag_postings_chunk ON rag_postings (chunk_id);
        """
        try:
            connection = psycopg.connect(
                self._database_url,
                connect_timeout=CONNECT_SECONDS,
                **self._connect_options,
            )
        except psycopg.OperationalError as exc:
            raise DatabaseUnavailable(exc) from exc
        with connection as conn:
            conn.execute(ddl)

    def drop_schema(self) -> None:
        """Delete everything in a non-public schema (tests and evaluation runs only)."""
        if self.schema == "public":
            raise ValueError("Refusing to drop the public schema")
        self.close()
        with psycopg.connect(self._database_url) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {self.schema} CASCADE")

    # ------------------------------------------------------------------ writing

    def document_fingerprint(self, doc_id: str) -> str | None:
        """Return the fingerprint stored for a document, or None if it was never ingested."""
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT fingerprint FROM rag_documents WHERE doc_id = %s", (doc_id,)
            ).fetchone()
        return str(row["fingerprint"]) if row else None

    def list_documents(self) -> list[DocumentInfo]:
        """Return every stored document with its number of chunks and pages, sorted by name."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, source, edition, doc_type, count(*) AS chunks,
                       nullif(count(DISTINCT page_number), 0) AS pages
                FROM rag_chunks GROUP BY doc_id, source, edition, doc_type
                ORDER BY source, edition
                """
            ).fetchall()
        return [DocumentInfo(**row) for row in rows]

    def document_passages(self, doc_id: str) -> list[Passage]:
        """Return the pieces of one document in reading order. Empty if it isn't stored."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT chunk_id, chunk_index, page_number, section, text "
                "FROM rag_chunks WHERE doc_id = %s ORDER BY chunk_index, chunk_id",
                (doc_id,),
            ).fetchall()
        return [Passage(**row) for row in rows]

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document with its chunks and postings. False if it isn't stored."""
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("DELETE FROM rag_documents WHERE doc_id = %s", (doc_id,))
            return conn.execute("DELETE FROM rag_chunks WHERE doc_id = %s", (doc_id,)).rowcount > 0

    def upsert_document_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
        *,
        fingerprints: dict[str, str] | None = None,
    ) -> int:
        """Replace all chunks of every document in the batch, or change nothing at all."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})"
            )
        if not chunks:
            return 0
        for chunk, vec in zip(chunks, embeddings, strict=True):
            if chunk.embedding_dim != self.embedding_dim or len(vec) != self.embedding_dim:
                raise ValueError(
                    f"Vector dimension mismatch for {chunk.chunk_id}: store expects "
                    f"{self.embedding_dim}, got chunk={chunk.embedding_dim}, vec={len(vec)}"
                )

        doc_ids = sorted({c.doc_id for c in chunks})
        rows = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "token_count": c.token_count,
                "embedding_model": c.embedding_model,
                "embedding_dim": c.embedding_dim,
                "embedding": Vector(vec),
                **c.metadata.model_dump(),
            }
            for c, vec in zip(chunks, embeddings, strict=True)
        ]
        insert_chunks = """
            INSERT INTO rag_chunks (
                chunk_id, doc_id, chunk_index, text, token_count, source, edition, doc_type,
                page_number, section, ocr_used, content_hash, embedding_model, embedding_dim,
                embedding, ingested_at
            ) VALUES (
                %(chunk_id)s, %(doc_id)s, %(chunk_index)s, %(text)s, %(token_count)s, %(source)s,
                %(edition)s, %(doc_type)s, %(page_number)s, %(section)s, %(ocr_used)s,
                %(content_hash)s, %(embedding_model)s, %(embedding_dim)s, %(embedding)s,
                %(ingested_at)s
            )
        """
        # One row per (word, chunk). tf = how often the word appears in that chunk.
        insert_postings = """
            INSERT INTO rag_postings (lexeme, chunk_id, tf)
            SELECT w.lexeme, c.chunk_id, coalesce(array_length(w.positions, 1), 1)
            FROM rag_chunks c, unnest(c.fts_tsv) AS w
            WHERE c.doc_id = ANY(%s)
        """
        set_lengths = """
            UPDATE rag_chunks c SET doc_len = s.len
            FROM (SELECT p.chunk_id, sum(p.tf) AS len
                  FROM rag_postings p JOIN rag_chunks k USING (chunk_id)
                  WHERE k.doc_id = ANY(%s) GROUP BY p.chunk_id) s
            WHERE c.chunk_id = s.chunk_id
        """
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM rag_chunks WHERE doc_id = ANY(%s)", (doc_ids,))
            cur.executemany(insert_chunks, rows)
            cur.execute(insert_postings, (doc_ids,))
            cur.execute(set_lengths, (doc_ids,))
            if fingerprints:
                cur.executemany(
                    """
                    INSERT INTO rag_documents (doc_id, fingerprint, chunk_count)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (doc_id) DO UPDATE SET fingerprint = EXCLUDED.fingerprint,
                        chunk_count = EXCLUDED.chunk_count, ingested_at = now()
                    """,
                    [(d, f, sum(c.doc_id == d for c in chunks)) for d, f in fingerprints.items()],
                )
        return len(rows)

    # ------------------------------------------------------------------ searching

    def search_vector(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 20,
        edition: str | None = None,
        source: str | None = None,
        doc_ids: Sequence[str] | None = None,
        exact: bool = False,
        ef_search: int | None = None,
    ) -> list[RetrievedChunk]:
        """Return the chunks closest in meaning (cosine similarity).

        ``exact=True`` compares with every chunk. The default uses the HNSW index, which is
        faster on large tables but can miss a true neighbour; ``evals/run_index.py`` measures that.
        """
        if len(query_embedding) != self.embedding_dim:
            raise ValueError(
                f"Query embedding dim {len(query_embedding)} != store dim {self.embedding_dim}"
            )
        where, params = _filters(edition=edition, source=source, doc_ids=doc_ids)
        params.update(vec=Vector(query_embedding), top_k=top_k)
        sql = f"""
            SELECT {_COLUMNS}, 1 - (r.embedding <=> %(vec)s) AS vector_score, NULL AS fts_score
            FROM rag_chunks r WHERE TRUE {where}
            ORDER BY r.embedding <=> %(vec)s LIMIT %(top_k)s
        """
        with self.pool.connection() as conn, conn.transaction():
            if exact:
                conn.execute("SET LOCAL enable_indexscan = off")
            else:
                # HNSW never returns more rows than ef_search, so it must be at least top_k.
                ef = min(max(ef_search or self.hnsw_ef_search, top_k), 1000)
                conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(ef),))
                # A filter is applied after the index scan. With this off, a filter that matches
                # few chunks can return nothing at all. On by default in pgvector 1.0; set here
                # so an older or differently configured server behaves the same.
                conn.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
            rows = conn.execute(sql, params).fetchall()
        return [_to_chunk(r) for r in rows]

    def search_fts(
        self,
        query_text: str,
        *,
        top_k: int = 20,
        edition: str | None = None,
        source: str | None = None,
        doc_ids: Sequence[str] | None = None,
        mode: LexicalMode = "bm25",
    ) -> list[RetrievedChunk]:
        """Return the chunks that share words with the question.

        * ``bm25``  any shared word counts; rare words count more (the default).
        * ``any``   any shared word counts; ranked by PostgreSQL's ``ts_rank_cd``.
        * ``all``   the chunk must contain every word. Kept only as a baseline.
        """
        cleaned = query_text.strip()
        if not cleaned:
            return []
        where, params = _filters(edition=edition, source=source, doc_ids=doc_ids)
        params.update(query=cleaned, top_k=top_k)
        if mode == "bm25":
            sql = self._bm25_sql(where)
            params.update(k1=self.bm25_k1, b=self.bm25_b)
        else:
            tsquery = _ALL_WORDS_QUERY if mode == "all" else _ANY_WORD_QUERY
            sql = f"""
                WITH q AS (SELECT {tsquery} AS tsq)
                SELECT {_COLUMNS}, NULL AS vector_score, ts_rank_cd(r.fts_tsv, q.tsq) AS fts_score
                FROM rag_chunks r, q WHERE r.fts_tsv @@ q.tsq {where}
                ORDER BY fts_score DESC, r.chunk_id LIMIT %(top_k)s
            """
        with self.pool.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_to_chunk(r) for r in rows]

    @staticmethod
    def _bm25_sql(where: str) -> str:
        """BM25 as plain SQL.

        score = sum over question words of  IDF(word) * tf*(k1+1) / (tf + k1*(1 - b + b*len/avg_len))
        IDF(word) = ln(1 + (N - df + 0.5) / (df + 0.5)):  a word found in few chunks is worth more.
        """
        return f"""
            WITH q AS (
                SELECT lexeme, coalesce(array_length(positions, 1), 1) AS qtf
                FROM unnest(to_tsvector('english', %(query)s))
            ),
            scope AS (SELECT r.chunk_id, r.doc_len FROM rag_chunks r WHERE TRUE {where}),
            stats AS (SELECT count(*)::float8 AS n, avg(doc_len)::float8 AS avg_len FROM scope),
            hits AS (
                SELECT p.lexeme, p.chunk_id, p.tf, q.qtf, s.doc_len
                FROM q JOIN rag_postings p USING (lexeme) JOIN scope s USING (chunk_id)
            ),
            df AS (SELECT lexeme, count(*)::float8 AS df FROM hits GROUP BY lexeme),
            scored AS (
                SELECT h.chunk_id, sum(
                    h.qtf * ln(1 + (st.n - d.df + 0.5) / (d.df + 0.5))
                    * h.tf * (%(k1)s::float8 + 1)
                    / (h.tf + %(k1)s::float8
                       * (1 - %(b)s::float8 + %(b)s::float8 * h.doc_len / st.avg_len))
                ) AS score
                FROM hits h JOIN df d USING (lexeme) CROSS JOIN stats st
                GROUP BY h.chunk_id
                ORDER BY score DESC, h.chunk_id LIMIT %(top_k)s
            )
            SELECT {_COLUMNS}, NULL AS vector_score, s.score AS fts_score
            FROM scored s JOIN rag_chunks r USING (chunk_id)
            ORDER BY s.score DESC, r.chunk_id
        """


def _filters(
    *, edition: str | None, source: str | None, doc_ids: Sequence[str] | None
) -> tuple[str, dict[str, object]]:
    """Build the optional WHERE conditions. Values always go in as parameters, never as text."""
    clauses: list[str] = []
    params: dict[str, object] = {}
    if edition:
        clauses.append("AND r.edition = %(edition)s")
        params["edition"] = edition
    if source:
        clauses.append("AND r.source = %(source)s")
        params["source"] = source
    if doc_ids is not None:
        clauses.append("AND r.doc_id = ANY(%(doc_ids)s)")
        params["doc_ids"] = list(doc_ids)
    return " ".join(clauses), params


def _to_chunk(row: dict[str, object]) -> RetrievedChunk:
    meta = {name: row[name] for name in DocumentMetadata.model_fields}
    return RetrievedChunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        chunk_index=row["chunk_index"],
        text=row["text"],
        metadata=DocumentMetadata(**meta),
        vector_score=row["vector_score"],
        fts_score=row["fts_score"],
    )
