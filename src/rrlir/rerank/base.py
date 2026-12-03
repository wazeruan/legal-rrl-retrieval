"""Reranker interface and the score conventions shared by pointwise and listwise rerankers.

Output score convention (per query, written to run_final.trec, higher = better):

* Candidates in the first-stage top ``top_k`` get a score that is >= 0 (pointwise) or >= 1 (listwise).
* Candidates beyond ``top_k`` keep their first-stage order below all of them:
  score = ``-1 - rank * 1e-4`` where ``rank`` is the 1-based first-stage rank.
* Every first-stage candidate appears in the final run, so recall at deep cutoffs is unchanged.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable

from rrlir.config import RerankCfg
from rrlir.llm.base import LLMClient
from rrlir.rerank.repr import represent
from rrlir.types import Document, Run

log = logging.getLogger(__name__)


def first_stage_order(scores: dict[str, float]) -> list[str]:
    """Document ids by first-stage score, descending; ties by doc id (same order as write_run_trec)."""
    return sorted(scores, key=lambda d: (-scores[d], d))


def tail_score(rank: int) -> float:
    """Score for a candidate beyond ``top_k`` at 1-based first-stage ``rank``: below every reranked score."""
    return -1.0 - rank * 1e-4


def representations(docs: Iterable[str], corpus: dict[str, Document], cfg: RerankCfg) -> dict[str, str]:
    """Representation of each listed corpus document (computed once, shared by all queries)."""
    return {d: represent(corpus[d], cfg) for d in dict.fromkeys(docs)}


class Reranker(ABC):
    def __init__(self, client: LLMClient, cfg: RerankCfg):
        self.client = client
        self.cfg = cfg

    @abstractmethod
    def rerank(self, queries: dict[str, Document], run: Run,
               corpus: dict[str, Document]) -> tuple[Run, dict[str, int]]:
        """Rerank the first-stage ``run`` for each query. Returns (final run, counters)."""
