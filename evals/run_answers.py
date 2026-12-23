"""Measure the written answers against the experts' own labels in SciFact.

    python -m evals.run_answers --per-label 20      (run evals.run_retrieval first)

SciFact claims come with a verdict from scientists: a paper SUPPORTS the claim, CONTRADICTS it, or
has no evidence either way. That gives three tests of the real answer step, prompt included:

  full pipeline   search all 5,183 papers, answer Yes or No, compare with the experts
  right paper     skip the search and hand over the experts' paper. The gap between this and the
                  full pipeline is what the search costs us
  no evidence     hand over a paper the experts found no evidence in. The only right answer is
                  "not enough information"

Every reply is saved, so a stopped run (for example at the daily API limit) continues where it was.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event, Lock

from advanced_rag.config import get_settings
from advanced_rag.embeddings.embedder import LocalEmbedder
from advanced_rag.generation.generator import AnswerGenerator
from advanced_rag.generation.prompts import RAG_SYSTEM_PROMPT
from advanced_rag.llm_utils import LLM_ERRORS, explain
from advanced_rag.retrieval.hybrid_search import HybridRetriever
from advanced_rag.retrieval.reranker import FlashRankReranker
from advanced_rag.schemas import DocumentMetadata, RetrievedChunk
from advanced_rag.storage.pgvector_store import PgVectorStore
from evals.beir import load_beir
from evals.run_retrieval import check_loaded

ROOT = Path(__file__).resolve().parent.parent
QUESTION = (
    'Do the documents show that this claim is true? Begin your answer with "Yes" or "No". '
    'Claim: "{claim}"'
)
RIGHT = {"SUPPORT": "yes", "CONTRADICT": "no", "NONE": "not enough"}


def expert_labels(folder: Path) -> dict[str, tuple[str, list[str]]]:
    """Claim id -> (label, papers that carry it). NONE = experts found no evidence."""
    labels: dict[str, tuple[str, list[str]]] = {}
    with (folder / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            evidence = row.get("metadata") or {}
            kinds = {e["label"] for items in evidence.values() for e in items}
            if len(kinds) <= 1:  # skip a claim if its papers disagree with each other
                labels[row["_id"]] = (kinds.pop() if kinds else "NONE", list(evidence))
    return labels


def as_chunk(doc_id: str, doc: dict[str, str]) -> RetrievedChunk:
    text = f"{doc['title']}\n{doc['text']}".strip()
    return RetrievedChunk(
        chunk_id=doc_id, doc_id=doc_id, chunk_index=0, text=text,
        metadata=DocumentMetadata(
            source=f"{doc_id}.txt", edition="v1", doc_type="text",
            content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        ),
    )


def verdict(answer: str, insufficient: bool) -> str:
    """Turn a written answer into yes / no / not enough / unclear."""
    if insufficient:
        return "not enough"
    first = answer.strip().lstrip("\"'*_ ").lower()
    return "yes" if first.startswith("yes") else "no" if first.startswith("no") else "unclear"


def wilson(right: int, total: int) -> tuple[float, float]:
    """95% range for a percentage. Unlike the simple formula, it works for small samples."""
    if total == 0:
        return 0.0, 0.0
    z, p = 1.96, right / total
    middle = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, middle - half), min(1.0, middle + half)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "beir" / "scifact")
    parser.add_argument("--per-label", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    settings = get_settings()
    generator = AnswerGenerator.from_settings(settings)
    generator.max_retries = 6  # each retry waits as long as Google asks

    bench = load_beir(args.data, "test")
    labels = expert_labels(args.data)

    # The same claims every time: a fixed random sample of each label.
    sample: dict[str, list[str]] = {}
    for label in RIGHT:
        ids = sorted(q for q in bench.queries if labels.get(q, ("", []))[0] == label)
        sample[label] = random.Random(0).sample(ids, min(args.per_label, len(ids)))

    # The same classes and default settings the app uses, pointed at the SciFact tables.
    url = os.environ.get("EVAL_DATABASE_URL") or settings.database_url.get_secret_value()
    embedder = LocalEmbedder.from_settings(settings)
    reranker = FlashRankReranker.from_settings(settings) if settings.enable_reranking else None
    found: dict[str, list[str]] = {}
    with PgVectorStore(
        database_url=url, embedding_dim=settings.embedding_dim, schema="eval_plain",
        bm25_k1=settings.bm25_k1, bm25_b=settings.bm25_b, hnsw_ef_search=settings.hnsw_ef_search,
    ) as store:
        check_loaded(store, len(bench.corpus))
        retriever = HybridRetriever.from_settings(settings, store=store, embedder=embedder)
        for q in sample["SUPPORT"] + sample["CONTRADICT"]:
            fused = retriever.retrieve([bench.queries[q]])
            hits = reranker.rerank(bench.queries[q], fused) if reranker else fused[: settings.top_k_context]
            found[q] = [c.chunk_id for c in hits]
    print(f"searched for {len(found)} claims, {settings.top_k_context} papers kept for each", flush=True)

    jobs: list[tuple[str, str, str, list[str]]] = []
    for label in ("SUPPORT", "CONTRADICT"):
        for q in sample[label]:
            jobs.append(("full pipeline", label, q, found[q]))
            jobs.append(("right paper", label, q, labels[q][1]))
    jobs += [("no evidence", "NONE", q, list(bench.qrels[q])) for q in sample["NONE"]]

    # A saved reply is reused only for the same model, prompt, claim and papers.
    saved_path = ROOT / ".cache" / "evals" / "answers.jsonl"
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    saved: dict[str, dict] = {}
    if saved_path.exists():
        for line in saved_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            saved[row["key"]] = row

    def key(q: str, papers: list[str]) -> str:
        parts = [settings.llm_model, RAG_SYSTEM_PROMPT, QUESTION, bench.queries[q], *papers]
        return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()

    lock, stop = Lock(), Event()

    def answer(q: str, papers: list[str]) -> None:
        if stop.is_set():
            raise RuntimeError("not tried, because an earlier call failed for good")
        k = key(q, papers)
        try:
            reply = generator.generate(
                query=QUESTION.format(claim=bench.queries[q]),
                chunks=[as_chunk(p, bench.corpus[p]) for p in papers],
                subqueries_used=[bench.queries[q]],
            )
        except LLM_ERRORS as exc:
            if "busy" not in explain(exc):  # a wrong key or the daily limit: the rest would fail too
                stop.set()
            raise RuntimeError(explain(exc)) from exc
        row = {
            "key": k, "claim_id": q, "claim": bench.queries[q], "papers": papers,
            "verdict": verdict(reply.answer, reply.insufficient_context),
            "cited": [c.chunk_id for c in reply.citations], "answer": reply.answer,
        }
        with lock, saved_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            saved[k] = row

    todo = {key(q, p): (q, p) for _, _, q, p in jobs if key(q, p) not in saved}
    print(f"{len(jobs)} answers needed, {len(todo)} new API calls with {settings.llm_model}", flush=True)
    failures: Counter[str] = Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(answer, q, p) for q, p in todo.values()]):
            if (exc := future.exception()) is not None:
                failures[f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"] += 1
    if failures:  # never report a score for half a test
        lines = "\n".join(f"  {count} x {message}" for message, count in failures.most_common(5))
        sys.exit(f"{failures.total()} answers are missing. Run this again to continue.\n{lines}")

    # ---- score
    report: dict[str, dict] = {}
    for setup in ("full pipeline", "right paper", "no evidence"):
        rows = [(label, saved.get(key(q, p)), q) for s, label, q, p in jobs if s == setup]
        done = [(label, r, q) for label, r, q in rows if r]
        right = sum(r["verdict"] == RIGHT[label] for label, r, _ in done)
        low, high = wilson(right, len(done))
        entry = {
            "answered": len(done), "planned": len(rows), "right": right,
            "accuracy": round(right / len(done), 3) if done else None,
            "range_95": [round(low, 3), round(high, 3)],
            "confusion": {
                label: dict(Counter(r["verdict"] for lab, r, _ in done if lab == label))
                for label in RIGHT if any(lab == label for lab, _, _ in done)
            },
        }
        if setup == "full pipeline":
            entry["expert_paper_was_in_the_results"] = sum(
                bool(set(labels[q][1]) & set(r["papers"])) for _, r, q in done
            )
            entry["cited_an_expert_paper"] = sum(bool(set(labels[q][1]) & set(r["cited"])) for _, r, q in done)
        report[setup] = entry
    out = ROOT / "evals" / "results" / "scifact_answers.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": settings.llm_model, "papers_per_claim": settings.top_k_context, **report}, indent=2),
                   encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
