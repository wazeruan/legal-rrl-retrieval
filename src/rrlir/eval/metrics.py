"""Ranking metrics over a Run and Qrels.

Relevant means graded relevance >= 1. Queries with no relevant document in qrels are skipped.
A query in qrels with no run entry ranks nothing and scores 0. Ranking sorts by score
descending, ties broken by doc_id ascending.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

from rrlir.types import Qrels, Run


def _ranked(scores: dict[str, float]) -> list[str]:
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def _judged(run: Run, qrels: Qrels) -> Iterator[tuple[str, list[str], dict[str, int]]]:
    for qid in sorted(qrels):
        rels = qrels[qid]
        if not any(g >= 1 for g in rels.values()):
            continue
        yield qid, _ranked(run.get(qid, {})), rels


def recall_at_k(run: Run, qrels: Qrels, k: int) -> dict[str, float]:
    """Fraction of relevant docs found in the top k, per query."""
    out: dict[str, float] = {}
    for qid, ranked, rels in _judged(run, qrels):
        n_rel = sum(1 for g in rels.values() if g >= 1)
        hits = sum(1 for d in ranked[:k] if rels.get(d, 0) >= 1)
        out[qid] = hits / n_rel
    return out


def average_precision(run: Run, qrels: Qrels) -> dict[str, float]:
    """AP per query: sum over relevant hits of precision@rank, divided by the number of relevant docs in qrels."""
    out: dict[str, float] = {}
    for qid, ranked, rels in _judged(run, qrels):
        n_rel = sum(1 for g in rels.values() if g >= 1)
        total = 0.0
        hits = 0
        for rank, doc in enumerate(ranked, start=1):
            if rels.get(doc, 0) >= 1:
                hits += 1
                total += hits / rank
        out[qid] = total / n_rel
    return out


def reciprocal_rank(run: Run, qrels: Qrels) -> dict[str, float]:
    """1 / rank of the first relevant document, 0 if none is retrieved."""
    out: dict[str, float] = {}
    for qid, ranked, rels in _judged(run, qrels):
        out[qid] = next((1.0 / rank for rank, d in enumerate(ranked, start=1) if rels.get(d, 0) >= 1), 0.0)
    return out


def _dcg(gains: Sequence[int], k: int) -> float:
    return sum((2 ** g - 1) / math.log2(rank + 1) for rank, g in enumerate(gains[:k], start=1))


def ndcg_at_k(run: Run, qrels: Qrels, k: int) -> dict[str, float]:
    """nDCG with graded gain 2^rel - 1 and discount 1/log2(rank+1). IDCG is built from the qrels."""
    out: dict[str, float] = {}
    for qid, ranked, rels in _judged(run, qrels):
        gains = [rels.get(d, 0) for d in ranked]
        ideal = sorted((g for g in rels.values() if g > 0), reverse=True)
        idcg = _dcg(ideal, k)
        out[qid] = _dcg(gains, k) / idcg if idcg > 0 else 0.0
    return out


def _mean(values: dict[str, float]) -> float:
    return sum(values.values()) / len(values) if values else 0.0


def evaluate(run: Run, qrels: Qrels, cutoffs: Sequence[int] = (10, 50, 100), ndcg_cutoff: int = 10) -> dict:
    """Compute MAP, MRR, recall@k for each cutoff and nDCG@ndcg_cutoff.

    Returns ``{"n_queries", "means": {name: value}, "per_query": {name: {qid: value}}}``.
    Metric names: ``map``, ``mrr``, ``recall@<k>``, ``ndcg@<ndcg_cutoff>``.
    """
    per: dict[str, dict[str, float]] = {
        "map": average_precision(run, qrels),
        "mrr": reciprocal_rank(run, qrels),
        f"ndcg@{ndcg_cutoff}": ndcg_at_k(run, qrels, ndcg_cutoff),
    }
    for c in sorted(set(cutoffs)):
        per[f"recall@{c}"] = recall_at_k(run, qrels, c)
    n_queries = len(per["map"])
    return {
        "n_queries": n_queries,
        "means": {name: _mean(vals) for name, vals in per.items()},
        "per_query": per,
    }
