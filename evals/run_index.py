"""How much accuracy does the HNSW index give up, and how much time does it save?

    python -m evals.run_index          (run evals.run_retrieval first: it fills the database)

"Recall" here means: of the 10 truly nearest papers, how many did the index find?
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

from advanced_rag.config import get_settings
from advanced_rag.embeddings.embedder import LocalEmbedder
from advanced_rag.storage.pgvector_store import PgVectorStore
from evals.beir import load_beir
from evals.run_retrieval import DIM, MODEL, check_loaded, query_vectors

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    url = os.environ.get("EVAL_DATABASE_URL") or get_settings().database_url.get_secret_value()
    bench = load_beir(ROOT / "data" / "beir" / "scifact", "test")
    embedder = LocalEmbedder(model_name=MODEL, expected_dim=DIM, cache_dir=ROOT / ".cache" / "fastembed")
    vectors = list(query_vectors(bench, embedder, "test", "").values())
    rows = []
    with PgVectorStore(database_url=url, embedding_dim=DIM, schema="eval_plain", max_connections=1) as store:
        check_loaded(store, len(bench.corpus))
        for vec in vectors[:30]:  # warm up, so the first setting is not measured on a cold cache
            store.search_vector(vec, top_k=10, exact=True)
            store.search_vector(vec, top_k=10)

        def run(**options: object) -> tuple[list[set[str]], list[float]]:
            found, times = [], []
            for vec in vectors:
                start = time.perf_counter()
                hits = store.search_vector(vec, top_k=10, **options)
                times.append((time.perf_counter() - start) * 1000)
                found.append({h.chunk_id for h in hits})
            return found, times

        truth, exact_times = run(exact=True)
        rows.append({"search": "exact (checks every paper)", "recall@10": 1.0,
                     "p50_ms": round(statistics.median(exact_times), 2)})
        for ef in (10, 20, 40, 100, 200, 400):
            found, times = run(ef_search=ef)
            recall = statistics.fmean(len(f & t) / len(t) for f, t in zip(found, truth, strict=True))
            rows.append({"search": f"HNSW, ef_search={ef}", "recall@10": round(recall, 4),
                         "p50_ms": round(statistics.median(times), 2)})
    out = ROOT / "evals" / "results" / "scifact_index.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"vectors": len(bench.corpus), "questions": len(vectors), "rows": rows}, indent=2),
                   encoding="utf-8")
    for r in rows:
        print(f"{r['search']:<28} recall@10 {r['recall@10']:.4f}   p50 {r['p50_ms']:.2f} ms")


if __name__ == "__main__":
    main()
