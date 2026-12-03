"""RRF fusion, grid search for role weights, and logistic-regression weights."""
import numpy as np
import pytest

from rrlir.retrieve.fusion import rrf
from rrlir.weights import grid_search_weights, logreg_weights


def test_rrf_hand_computed() -> None:
    r1 = {"q": {"a": 3.0, "b": 2.0, "c": 1.0}}  # ranks a=1, b=2, c=3
    r2 = {"q": {"c": 9.0, "a": 8.0}}           # ranks c=1, a=2
    fused = rrf([r1, r2], k_rrf=60, k=10)["q"]
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)
    assert list(fused) == ["a", "c", "b"]


def test_rrf_truncates_to_k() -> None:
    run = {"q": {"a": 2.0, "b": 1.0}}
    assert list(rrf([run], k=1)["q"]) == ["a"]


def test_grid_search_prefers_the_discriminative_role() -> None:
    labels = ["A", "B"]
    features = {"q1": {"d1": np.array([0.9, 0.1]), "d2": np.array([0.1, 0.9])}}
    presence = {"d1": np.array([True, True]), "d2": np.array([True, True])}
    qrels = {"q1": {"d1": 1}}
    best = grid_search_weights(features, presence, qrels, labels, ["A", "B"], step=0.5, objective="map")
    # A alone ranks d1 first (AP 1); B alone ranks d2 first. The first perfect combination in grid order wins.
    assert best["A"] > 0
    assert best["B"] == 0


def test_grid_search_rejects_bad_objective() -> None:
    with pytest.raises(ValueError):
        grid_search_weights({}, {}, {}, ["A"], ["A"], 0.5, objective="accuracy")


def test_logreg_weights_favour_informative_role() -> None:
    labels = ["A", "B"]
    rng = np.random.default_rng(0)
    features: dict[str, dict[str, np.ndarray]] = {}
    presence: dict[str, np.ndarray] = {}
    qrels: dict[str, dict[str, int]] = {}
    for q in range(4):
        qid = f"q{q}"
        features[qid] = {}
        qrels[qid] = {}
        for i in range(6):
            doc = f"{qid}_d{i}"
            rel = i < 2
            a = (0.8 if rel else 0.1) + 0.02 * rng.standard_normal()
            b = 0.5 + 0.02 * rng.standard_normal()  # uninformative
            features[qid][doc] = np.array([a, b])
            presence[doc] = np.array([True, True])
            if rel:
                qrels[qid][doc] = 1
    weights = logreg_weights(features, presence, qrels, labels, negatives_per_query=4, seed=1)
    assert weights["A"] > weights["B"]
    assert set(weights) == {"A", "B"}
    assert all(v >= 0 for v in weights.values())
