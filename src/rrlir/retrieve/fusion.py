"""Reciprocal rank fusion of runs."""
from __future__ import annotations

from rrlir.types import Run


def rrf(runs: list[Run], k_rrf: int = 60, k: int = 100) -> Run:
    """Score(d) = sum over runs of 1 / (k_rrf + rank), rank starting at 1. Keeps the top k per query."""
    if k_rrf < 0:
        raise ValueError("k_rrf must be >= 0")
    qids = sorted({q for run in runs for q in run})
    fused: Run = {}
    for qid in qids:
        scores: dict[str, float] = {}
        for run in runs:
            ranked = sorted(run.get(qid, {}).items(), key=lambda kv: (-kv[1], kv[0]))
            for rank, (doc_id, _) in enumerate(ranked, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
        top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        fused[qid] = dict(top)
    return fused
