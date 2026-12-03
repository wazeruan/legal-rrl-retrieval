"""Learning role weights for role-aware retrieval on a development split.

Both learners take ``features[qid][doc_id]`` (per-role similarity, zero where absent)
and ``presence[doc_id]`` (bool per role), as produced by ``RoleAwareRetriever``.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np

from rrlir.eval.metrics import evaluate
from rrlir.retrieve.role_aware import MissingRole, role_aware_scores
from rrlir.types import Qrels, Run

OBJECTIVES = ("map", "mrr", "ndcg@10")


def _grid_levels(step: float) -> list[float]:
    if not 0 < step <= 1:
        raise ValueError("grid step must be in (0, 1]")
    n = round(1 / step)
    return [round(i * step, 6) for i in range(n + 1)]


def _stack(feats: Mapping[str, np.ndarray], presence: Mapping[str, np.ndarray]) -> tuple[list[str], np.ndarray, np.ndarray]:
    docs = sorted(feats)
    return (docs, np.stack([feats[d] for d in docs]), np.stack([presence[d] for d in docs]))


def grid_search_weights(
    features: Mapping[str, Mapping[str, np.ndarray]],
    presence: Mapping[str, np.ndarray],
    qrels: Qrels,
    labels: Sequence[str],
    roles_to_tune: Sequence[str],
    step: float,
    objective: str = "map",
    missing_role: MissingRole = "zero",
) -> dict[str, float]:
    """Exhaustive search over weights in {0, step, ..., 1} for ``roles_to_tune``.

    Roles not tuned get weight 0. The all-zero vector is skipped. The first
    combination in product order wins ties. Returns weights for the tuned roles.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if not roles_to_tune:
        raise ValueError("no roles to tune")
    judged = {q: _stack(features[q], presence) for q in sorted(qrels) if q in features}
    qrels_judged = {q: qrels[q] for q in judged}
    col = [list(labels).index(r) for r in roles_to_tune]
    levels = _grid_levels(step)
    best_value = -np.inf
    best: tuple[float, ...] = tuple(0.0 for _ in roles_to_tune)
    for combo in itertools.product(levels, repeat=len(roles_to_tune)):
        if not any(combo):
            continue
        w = np.zeros(len(labels))
        w[col] = combo
        run: Run = {}
        for q, (docs, feats, pres) in judged.items():
            scores = role_aware_scores(feats, pres, w, missing_role)
            run[q] = {d: float(s) for d, s in zip(docs, scores)}
        value = evaluate(run, qrels_judged, cutoffs=[10], ndcg_cutoff=10)["means"][objective]
        if value > best_value:
            best_value = value
            best = combo
    return {r: float(v) for r, v in zip(roles_to_tune, best)}


def logreg_weights(
    features: Mapping[str, Mapping[str, np.ndarray]],
    presence: Mapping[str, np.ndarray],
    qrels: Qrels,
    labels: Sequence[str],
    negatives_per_query: int = 20,
    seed: int = 13,
    l2: float = 1e-3,
    lr: float = 0.5,
    iters: int = 500,
) -> dict[str, float]:
    """L2-regularised logistic regression on per-role features; weights are the coefficients clipped at 0.

    Positives are relevant documents (grade >= 1). Negatives are sampled without replacement from the
    other documents of the same query, with a seeded generator. Documents are visited in sorted order.
    """
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for q in sorted(qrels):
        if q not in features:
            continue
        rel = {d for d, g in qrels[q].items() if g >= 1}
        pool = sorted(features[q])
        positives = [d for d in pool if d in rel]
        negatives = [d for d in pool if d not in rel]
        if not positives:
            continue
        take = min(negatives_per_query, len(negatives))
        chosen = rng.choice(len(negatives), size=take, replace=False) if take else []
        for d in positives:
            xs.append(np.where(presence[d], features[q][d], 0.0))
            ys.append(1.0)
        for j in chosen:
            d = negatives[int(j)]
            xs.append(np.where(presence[d], features[q][d], 0.0))
            ys.append(0.0)
    if not xs:
        raise ValueError("no positive examples for logistic regression")
    x = np.vstack(xs).astype(np.float64)
    y = np.array(ys)
    w = np.zeros(x.shape[1])
    for _ in range(iters):
        z = np.clip(x @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = x.T @ (p - y) / len(y) + l2 * w
        w -= lr * grad
    return {label: max(0.0, float(w[i])) for i, label in enumerate(labels)}
