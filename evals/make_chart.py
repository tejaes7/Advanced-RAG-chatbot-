"""Draw evals/results/search_quality.png from the saved SciFact results.

    python -m evals.make_chart
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
ACCENT, GRAY, INK, SOFT_INK = "#257de0", "#c2c2c2", "#191919", "#666666"

DEFAULT = "Hybrid: vectors + BM25, tuned"

# Name in the results file -> label on the chart.
SYSTEMS = {
    DEFAULT: "Both searches, merged (default)",
    "Vectors only": "Meaning only",
    f"{DEFAULT}, then re-ranked": "Merged, then re-ranked",
    "First version: hybrid, all words must match, then re-ranked": "First version of this project",
    "Keywords only: BM25 in SQL": "Keywords only, BM25",
    "Keywords only: all words must match": "Keywords only, every word must match",
}


def main() -> None:
    data = json.loads((RESULTS / "scifact_retrieval.json").read_text(encoding="utf-8"))
    score = {r["system"]: r["ndcg@10"] for r in data["test_results"]}
    names = sorted(SYSTEMS, key=lambda name: score[name])  # barh draws from the bottom up
    values = [score[name] for name in names]

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=200)
    bars = ax.barh(
        [SYSTEMS[name] for name in names], values, height=0.5,
        color=[ACCENT if name == DEFAULT else GRAY for name in names],
    )
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=5, color=INK, fontsize=10)

    # Every bar carries its value, so the chart needs no number axis or grid lines.
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=10)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.set_title(
        "nDCG@10. 1 would mean that the right paper is always first.",
        x=0, ha="left", color=SOFT_INK, fontsize=9.5, pad=8,
    )
    fig.suptitle(
        f"Search quality on SciFact, {data['test_questions']} test questions",
        x=0.012, ha="left", color=INK, fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    out = RESULTS / "search_quality.png"
    fig.savefig(out, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
