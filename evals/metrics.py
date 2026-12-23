"""Search-quality metrics, written out so every number in the README can be checked by hand."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    """Reward right answers near the top: 1.0 means they could not be ranked any better."""
    gains = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    best = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return gains / best if best else 0.0


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    """Share of the right documents that appear in the first k results."""
    wanted = {d for d, g in relevant.items() if g > 0}
    return len(wanted & set(ranked[:k])) / len(wanted) if wanted else 0.0


def mrr_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int = 10) -> float:
    """1 / position of the first right document, or 0 if it is not in the first k."""
    for i, doc in enumerate(ranked[:k], start=1):
        if relevant.get(doc, 0) > 0:
            return 1.0 / i
    return 0.0


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, rounds: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Is system b really better than system a, or was it luck with these questions?

    Re-draw the questions with replacement many times and look at the spread of the average
    difference. If the 95% range includes 0, the difference could be luck.
    """
    if len(a) != len(b) or not a:
        raise ValueError("Both systems need a score for the same, non-empty set of questions")
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    n, rng = len(diffs), random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(rounds))
    return {
        "diff": sum(diffs) / n,
        "low": means[int(0.025 * rounds)],
        "high": means[int(0.975 * rounds) - 1],
    }
