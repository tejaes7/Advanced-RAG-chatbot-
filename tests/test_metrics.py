"""Check the metrics against answers worked out by hand."""

from __future__ import annotations

import math

import pytest
from evals.metrics import mrr_at_k, ndcg_at_k, paired_bootstrap, recall_at_k


def test_ndcg_by_hand() -> None:
    relevant = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "x"], relevant) == pytest.approx(1.0)
    # Right answers at positions 1 and 3: (1/log2(2) + 1/log2(4)) / (1/log2(2) + 1/log2(3))
    expected = (1 + 0.5) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "x", "b"], relevant) == pytest.approx(expected)
    assert ndcg_at_k(["x", "y"], relevant) == 0.0
    assert ndcg_at_k(["x"] * 10 + ["a"], relevant, k=10) == 0.0


def test_recall_and_mrr_by_hand() -> None:
    relevant = {"a": 1, "b": 1, "ignored": 0}
    assert recall_at_k(["a", "x"], relevant, k=2) == 0.5
    assert mrr_at_k(["x", "y", "b", "a"], relevant) == pytest.approx(1 / 3)
    assert mrr_at_k(["x"], relevant) == 0.0
    assert recall_at_k(["a"], {}, k=2) == 0.0


def test_bootstrap_knows_luck_from_a_real_gain() -> None:
    a = [0.5] * 100
    real = paired_bootstrap(a, [0.6] * 100, rounds=500)
    assert real["low"] > 0
    luck = paired_bootstrap(a, [0.4, 0.6] * 50, rounds=500)
    assert luck["low"] < 0 < luck["high"]
    with pytest.raises(ValueError, match="same"):
        paired_bootstrap([1.0], [1.0, 2.0])
