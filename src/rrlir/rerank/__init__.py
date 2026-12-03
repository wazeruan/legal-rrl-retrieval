"""LLM reranking stage: text representations, pointwise and listwise rerankers.

``build_reranker(cfg)`` builds the reranker named by ``cfg.mode``. The LLM client is built
from ``cfg.llm`` unless one is passed (tests and the pipeline pass their own).
"""
from __future__ import annotations

from rrlir.config import RerankCfg
from rrlir.llm import build_llm
from rrlir.llm.base import LLMClient
from rrlir.rerank.base import Reranker
from rrlir.rerank.listwise import ListwiseReranker
from rrlir.rerank.pointwise import PointwiseReranker
from rrlir.rerank.repr import allocate_budget, raw_repr, represent, role_repr

__all__ = [
    "ListwiseReranker", "PointwiseReranker", "Reranker", "allocate_budget",
    "build_reranker", "raw_repr", "represent", "role_repr",
]


def build_reranker(cfg: RerankCfg, client: LLMClient | None = None) -> Reranker:
    if client is None:
        client = build_llm(cfg.llm)
    if cfg.mode == "pointwise":
        return PointwiseReranker(client, cfg)
    if cfg.mode == "listwise":
        return ListwiseReranker(client, cfg)
    raise ValueError(f"unknown rerank mode: {cfg.mode}")
