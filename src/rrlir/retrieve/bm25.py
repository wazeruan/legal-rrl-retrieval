"""BM25 over full document text (B1)."""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from rrlir.retrieve.base import Retriever, top_k_run
from rrlir.types import Document, Run

_TOKEN = re.compile(r"<[^<>\s]+>|\w+")


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens; placeholders such as ``<citation>`` are kept whole."""
    return _TOKEN.findall(text.lower())


class BM25Retriever(Retriever):
    """Okapi BM25 with the query being the full query document text."""

    def __init__(self, corpus: dict[str, Document], k1: float = 1.5, b: float = 0.75):
        self._doc_ids = sorted(corpus)
        self._bm25 = BM25Okapi([tokenize(corpus[d].text) for d in self._doc_ids], k1=k1, b=b)

    def retrieve(self, queries: dict[str, Document], k: int) -> Run:
        run: Run = {}
        for qid, query in queries.items():
            scores = np.asarray(self._bm25.get_scores(tokenize(query.text)), dtype=np.float64)
            run[qid] = top_k_run(self._doc_ids, scores, k, exclude=query.doc_id)
        return run
