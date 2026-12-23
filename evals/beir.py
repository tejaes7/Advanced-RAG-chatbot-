"""Load a BEIR benchmark: documents, questions, and which documents experts marked as right."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Benchmark:
    """Documents by id, questions by id, and question -> {document: grade}."""

    corpus: dict[str, dict[str, str]]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def load_beir(folder: Path | str, split: str = "test") -> Benchmark:
    """Read one split. Only questions with at least one right document are kept."""
    root = Path(folder)
    qrels: dict[str, dict[str, int]] = {}
    with (root / "qrels" / f"{split}.tsv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    with (root / "corpus.jsonl").open(encoding="utf-8") as fh:
        docs = [json.loads(line) for line in fh]
    with (root / "queries.jsonl").open(encoding="utf-8") as fh:
        questions = [json.loads(line) for line in fh]
    return Benchmark(
        corpus={d["_id"]: {"title": d.get("title", ""), "text": d["text"]} for d in docs},
        queries={q["_id"]: q["text"] for q in questions if q["_id"] in qrels},
        qrels=qrels,
    )
