"""Measure search quality on SciFact: 5,183 papers and 300 test questions marked by experts.

    python -m evals.run_retrieval

Needs the database (docker compose up -d) and data/beir/scifact (see README). Vectors are cached,
so the second run is much faster. Every setting is chosen on the TRAIN questions and then
reported once on the TEST questions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from advanced_rag.config import get_settings
from advanced_rag.embeddings.embedder import LocalEmbedder
from advanced_rag.retrieval.hybrid_search import reciprocal_rank_fusion
from advanced_rag.retrieval.reranker import FlashRankReranker
from advanced_rag.schemas import ChunkRecord, DocumentMetadata, RetrievedChunk
from advanced_rag.storage.pgvector_store import PgVectorStore
from evals.beir import Benchmark, load_beir
from evals.metrics import mrr_at_k, ndcg_at_k, paired_bootstrap, recall_at_k

ROOT = Path(__file__).resolve().parent.parent
MODEL, DIM = "BAAI/bge-small-en-v1.5", 384
# The model's authors suggest this prefix for search questions. We test whether it helps.
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
DEPTH = 100  # how many results each search returns before merging

FIRST = "First version: hybrid, all words must match"
MERGED = "Hybrid: vectors + BM25, tuned"

Rankings = dict[str, list[RetrievedChunk]]


# ---------------------------------------------------------------------- preparing the data


def plain_text(_doc_id: str, doc: dict[str, str]) -> str:
    """Title, then abstract. This is what the project indexes now."""
    return f"{doc['title']}\n{doc['text']}".strip()


def text_with_file_header(doc_id: str, doc: dict[str, str]) -> str:
    """The first version put a file-name header on every chunk. Kept to measure its effect."""
    return f"[Source: {doc_id}.txt | Edition: v1]\n{plain_text(doc_id, doc)}"


def cached_vectors(name: str, texts: Sequence[str], embed: Callable[[], np.ndarray]) -> np.ndarray:
    """Reuse saved vectors only if the model and every text are exactly the same."""
    digest = hashlib.sha256("\x00".join([MODEL, *texts]).encode("utf-8")).hexdigest()[:16]
    path = ROOT / ".cache" / "evals" / f"{name}-{digest}.npy"
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    vectors = embed()
    np.save(path, vectors)
    print(f"  embedded {len(texts)} texts ({name}) in {time.perf_counter() - start:.0f} s", flush=True)
    return vectors


def build_index(url: str, name: str, bench: Benchmark, embedder: LocalEmbedder, make_text) -> PgVectorStore:
    """Store the whole collection in its own schema. Each abstract is one chunk."""
    ids = list(bench.corpus)
    texts = [make_text(i, bench.corpus[i]) for i in ids]
    vectors = cached_vectors(
        f"docs-{name}", texts,
        lambda: np.array(embedder.embed_documents(texts), dtype=np.float32),
    )
    store = PgVectorStore(database_url=url, embedding_dim=DIM, schema=f"eval_{name}")
    store.ensure_schema()
    with store.pool.connection() as conn:
        done = conn.execute("SELECT count(*) AS n FROM rag_chunks").fetchone()["n"]
    if done != len(ids):
        records = [
            ChunkRecord(
                chunk_id=i, doc_id=i, chunk_index=0, text=t, token_count=1,
                embedding_model=MODEL, embedding_dim=DIM,
                metadata=DocumentMetadata(
                    source=f"{i}.txt", edition="v1", doc_type="text",
                    content_hash=hashlib.sha256(t.encode("utf-8")).hexdigest(),
                ),
            )
            for i, t in zip(ids, texts, strict=True)
        ]
        store.upsert_document_chunks(records, vectors.tolist())
        with store.pool.connection() as conn:
            conn.execute("ANALYZE rag_chunks")
            conn.execute("ANALYZE rag_postings")
    return store


def check_loaded(store: PgVectorStore, papers: int) -> None:
    """Stop if the benchmark is not in this database.

    Without this check, PostgreSQL silently searches your own documents instead, because tables
    that are missing in one schema are looked up in the next.
    """
    table = f"{store.schema}.rag_chunks"
    with store.pool.connection() as conn:
        exists = conn.execute("SELECT to_regclass(%s) AS name", (table,)).fetchone()["name"]
        found = conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] if exists else 0
    if found != papers:
        sys.exit(f"Only {found} of {papers} papers are loaded. Run 'python -m evals.run_retrieval' first.")


def query_vectors(bench: Benchmark, embedder: LocalEmbedder, split: str, prefix: str) -> dict[str, list[float]]:
    texts = [prefix + q for q in bench.queries.values()]
    name = f"queries-{split}-{'prefix' if prefix else 'plain'}"
    vectors = cached_vectors(
        name, texts, lambda: np.array(embedder.embed_documents(texts), dtype=np.float32)
    )
    return dict(zip(bench.queries, vectors.tolist(), strict=True))


# ---------------------------------------------------------------------- running searches


# One shared object per paper. Tuning keeps over a million results in memory, and without this
# each of them holds its own copy of the text (6 GB instead of well under 1).
_PAPERS: dict[tuple[str, str], RetrievedChunk] = {}


def run_all(bench: Benchmark, search: Callable[[str, str], list[RetrievedChunk]]) -> Rankings:
    """Run one search for every question, four at a time."""
    with ThreadPoolExecutor(4) as pool:
        results = pool.map(lambda item: search(*item), bench.queries.items())
        return {
            q: [_PAPERS.setdefault((c.chunk_id, c.text), c) for c in hits]
            for q, hits in zip(bench.queries, results, strict=True)
        }


def scores(bench: Benchmark, rankings: Rankings, metric=ndcg_at_k, k: int = 10) -> list[float]:
    return [
        metric([c.chunk_id for c in rankings[q]], bench.qrels[q], k) for q in bench.queries
    ]


def mean_ndcg(bench: Benchmark, rankings: Rankings) -> float:
    return statistics.fmean(scores(bench, rankings))


def fuse(a: Rankings, b: Rankings, *, rrf_k: int, weight_b: float, top_k: int = DEPTH) -> Rankings:
    return {
        q: reciprocal_rank_fusion([a[q], b[q]], rrf_k=rrf_k, top_k=top_k, weights=[1.0, weight_b])
        for q in a
    }


def latency_ms(calls: Sequence[Callable[[], object]]) -> dict[str, float]:
    """Run each call once, one after another, and report typical and slow times."""
    times = []
    for call in calls:
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1000)
    return {
        "p50": round(statistics.median(times), 1),
        "p95": round(statistics.quantiles(times, n=20)[18], 1),
    }


# ---------------------------------------------------------------------- the experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "beir" / "scifact")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "results" / "scifact_retrieval.json")
    parser.add_argument("--rerank-depth", type=int, default=15, help="results the re-ranker sees, as in the app")
    parser.add_argument("--rerank-train", type=int, default=200, help="train questions used to judge the re-ranker")
    args = parser.parse_args()
    url = os.environ.get("EVAL_DATABASE_URL") or get_settings().database_url.get_secret_value()

    train, test = load_beir(args.data, "train"), load_beir(args.data, "test")
    assert not set(train.queries) & set(test.queries), "a question is in both train and test"
    print(f"{len(test.corpus)} papers, {len(train.queries)} train and {len(test.queries)} test questions")

    embedder = LocalEmbedder(model_name=MODEL, expected_dim=DIM, cache_dir=ROOT / ".cache" / "fastembed")
    store = build_index(url, "plain", test, embedder, plain_text)
    old_store = build_index(url, "header", test, embedder, text_with_file_header)
    too_long = sum(embedder.count_tokens(plain_text(i, d)) > embedder.max_tokens for i, d in test.corpus.items())

    # ---- 1. choose settings on TRAIN
    print("tuning on the train questions", flush=True)
    chosen: dict[str, object] = {}
    tuning: dict[str, dict[str, float]] = {}

    by_prefix = {}
    for label, prefix in (("without prefix", ""), ("with prefix", BGE_PREFIX)):
        vecs = query_vectors(train, embedder, "train", prefix)
        by_prefix[label] = run_all(train, lambda q, _t, v=vecs: store.search_vector(v[q], top_k=DEPTH, exact=True))
    tuning["question prefix"] = {k: mean_ndcg(train, r) for k, r in by_prefix.items()}
    best_prefix = max(tuning["question prefix"], key=tuning["question prefix"].get)
    chosen["embedding_query_prefix"] = BGE_PREFIX if best_prefix == "with prefix" else ""

    by_bm25 = {}
    for k1 in (0.6, 0.9, 1.2, 1.6):
        for b in (0.4, 0.75, 0.9):
            with PgVectorStore(database_url=url, embedding_dim=DIM, schema=store.schema, bm25_k1=k1, bm25_b=b) as s:
                by_bm25[k1, b] = run_all(train, lambda _q, t, s=s: s.search_fts(t, top_k=DEPTH))
    tuning["bm25 k1, b"] = {f"{k1}, {b}": mean_ndcg(train, r) for (k1, b), r in by_bm25.items()}
    k1, b = max(by_bm25, key=lambda key: mean_ndcg(train, by_bm25[key]))
    chosen.update(bm25_k1=k1, bm25_b=b)

    fused = {
        (rrf_k, w): mean_ndcg(train, fuse(by_prefix[best_prefix], by_bm25[k1, b], rrf_k=rrf_k, weight_b=w))
        for rrf_k in (5, 10, 20, 60) for w in (0.25, 0.5, 0.75, 1.0, 1.5)
    }
    tuning["rrf k, keyword weight"] = {f"{key[0]}, {key[1]}": v for key, v in fused.items()}
    rrf_k, weight = max(fused, key=fused.get)
    chosen.update(rrf_k=rrf_k, weight_vector=1.0, weight_lexical=weight)

    # The re-ranker is slow, so it is judged on a fixed random sample of the train questions.
    reranker = FlashRankReranker(
        model_name="ms-marco-MiniLM-L-12-v2", cache_dir=ROOT / ".cache" / "flashrank", top_k=args.rerank_depth
    )

    def rerank_all(bench: Benchmark, base: Rankings) -> Rankings:
        return run_all(bench, lambda q, t: reranker.rerank(t, base[q][: args.rerank_depth]))

    picked = random.Random(0).sample(sorted(train.queries), min(args.rerank_train, len(train.queries)))
    sample = replace(train, queries={q: train.queries[q] for q in picked})
    merged = fuse(by_prefix[best_prefix], by_bm25[k1, b], rrf_k=rrf_k, weight_b=weight)
    without, with_it = scores(sample, merged), scores(sample, rerank_all(sample, merged))
    tuning["re-ranker"] = {"off": statistics.fmean(without), "on": statistics.fmean(with_it)}
    chosen["enable_reranking"] = tuning["re-ranker"]["on"] > tuning["re-ranker"]["off"]
    print("chosen:", chosen, flush=True)
    print("re-ranker on", len(picked), "train questions:", tuning["re-ranker"], flush=True)

    # ---- 2. report on TEST
    print("scoring on the test questions", flush=True)
    store.bm25_k1, store.bm25_b = k1, b
    plain_q = query_vectors(test, embedder, "test", "")
    best_q = query_vectors(test, embedder, "test", str(chosen["embedding_query_prefix"]))

    systems: dict[str, Rankings] = {}
    old_vector = run_all(test, lambda q, _t: old_store.search_vector(plain_q[q], top_k=20, exact=True))
    old_words = run_all(test, lambda _q, t: old_store.search_fts(t, top_k=20, mode="all"))
    systems[FIRST] = fuse(old_vector, old_words, rrf_k=60, weight_b=1.0)

    systems["Keywords only: all words must match"] = run_all(test, lambda _q, t: store.search_fts(t, top_k=DEPTH, mode="all"))
    systems["Keywords only: PostgreSQL ts_rank_cd"] = run_all(test, lambda _q, t: store.search_fts(t, top_k=DEPTH, mode="any"))
    systems["Keywords only: BM25 in SQL"] = run_all(test, lambda _q, t: store.search_fts(t, top_k=DEPTH, mode="bm25"))
    systems["Vectors only"] = run_all(test, lambda q, _t: store.search_vector(best_q[q], top_k=DEPTH, exact=True))
    systems["Hybrid: vectors + BM25, equal weights"] = fuse(
        systems["Vectors only"], systems["Keywords only: BM25 in SQL"], rrf_k=60, weight_b=1.0
    )
    systems[MERGED] = fuse(
        systems["Vectors only"], systems["Keywords only: BM25 in SQL"], rrf_k=rrf_k, weight_b=weight
    )

    for name in (FIRST, MERGED):
        systems[f"{name}, then re-ranked"] = rerank_all(test, systems[name])
        print("  re-ranked:", name, flush=True)

    # ---- 3. save
    ndcg = {name: scores(test, ranking) for name, ranking in systems.items()}
    report = [
        {
            "system": name,
            "ndcg@10": round(statistics.fmean(ndcg[name]), 4),
            "recall@5": round(statistics.fmean(scores(test, ranking, recall_at_k, 5)), 4),
            "recall@10": round(statistics.fmean(scores(test, ranking, recall_at_k)), 4),
            "mrr@10": round(statistics.fmean(scores(test, ranking, mrr_at_k)), 4),
            "questions_with_no_result": sum(not r for r in ranking.values()),
        }
        for name, ranking in systems.items()
    ]
    # The first version always used its re-ranker, so that is the honest "before".
    pairs = {
        "whole project: first version as it shipped -> now": (f"{FIRST}, then re-ranked", MERGED),
        "adding keywords: vectors only -> merged": ("Vectors only", MERGED),
        "adding the re-ranker: merged -> re-ranked": (MERGED, f"{MERGED}, then re-ranked"),
    }
    changes = {
        what: {k: round(v, 4) for k, v in paired_bootstrap(ndcg[a], ndcg[b_]).items()}
        for what, (a, b_) in pairs.items()
    }
    some = list(test.queries.items())[:100]
    timing = {
        "vector, exact": latency_ms([lambda q=q: store.search_vector(best_q[q], exact=True) for q, _ in some]),
        "vector, HNSW": latency_ms([lambda q=q: store.search_vector(best_q[q]) for q, _ in some]),
        "keywords, BM25": latency_ms([lambda t=t: store.search_fts(t) for _, t in some]),
        "embed the question": latency_ms([lambda t=t: embedder.embed_query(t) for _, t in some]),
        f"re-rank {args.rerank_depth}": latency_ms(
            [lambda q=q, t=t: reranker.rerank(t, systems[MERGED][q][: args.rerank_depth]) for q, t in some[:40]]
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "dataset": "BEIR SciFact", "papers": len(test.corpus),
        "train_questions": len(train.queries), "test_questions": len(test.queries),
        "papers_longer_than_the_model_reads": too_long,
        "chosen_on_train": chosen, "tuning_ndcg@10_on_train": tuning,
        "test_results": report, "ndcg_change_95%_range": changes, "latency_ms": timing,
    }, indent=2), encoding="utf-8")

    # Every question's score, so two systems can be compared later without running them again.
    args.out.with_name("scifact_per_question.json").write_text(
        json.dumps({n: dict(zip(test.queries, (round(v, 4) for v in s), strict=True)) for n, s in ndcg.items()}),
        encoding="utf-8",
    )
    width = max(len(r["system"]) for r in report)
    print(f"\n{'system':<{width}}  nDCG@10  Recall@5  Recall@10  MRR@10  empty")
    for r in report:
        print(f"{r['system']:<{width}}  {r['ndcg@10']:.4f}   {r['recall@5']:.4f}    {r['recall@10']:.4f}     "
              f"{r['mrr@10']:.4f}  {r['questions_with_no_result']}")
    for what, c in changes.items():
        print(f"{what}: {c['diff']:+.4f} (95% range {c['low']:+.4f} to {c['high']:+.4f})")
    print("\nlatency (ms):", json.dumps(timing))
    print("saved", args.out)
    store.close()
    old_store.close()


if __name__ == "__main__":
    main()
