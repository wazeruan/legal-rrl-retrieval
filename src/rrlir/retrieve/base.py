"""Retriever interface and shared ranking helper."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from rrlir.types import Document, Run


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, queries: dict[str, Document], k: int) -> Run:
        """Return top-k docs per query: {qid: {doc_id: score}}. A query's own doc_id is never returned."""


def top_k_run(doc_ids: Sequence[str], scores: np.ndarray, k: int, exclude: str | None = None) -> dict[str, float]:
    """Top-k documents by score (desc), ties broken by doc_id ascending, skipping ``exclude``."""
    order = sorted(range(len(doc_ids)), key=lambda i: (-float(scores[i]), doc_ids[i]))
    out: dict[str, float] = {}
    for i in order:
        if doc_ids[i] == exclude:
            continue
        out[doc_ids[i]] = float(scores[i])
        if len(out) >= k:
            break
    return out
