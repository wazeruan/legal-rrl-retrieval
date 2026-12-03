"""Core data types shared by every stage of the pipeline.

Conventions
-----------
* A *query* in prior-case retrieval is itself a judgment, so queries and corpus
  documents share the ``Document`` type.
* ``Run`` maps query id -> {doc id -> score}; higher score = more relevant.
* ``Qrels`` maps query id -> {doc id -> graded relevance (int >= 1 is relevant)}.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]


@dataclass
class Document:
    doc_id: str
    text: str
    sentences: Optional[list[str]] = None  # filled by preprocessing (or given by the dataset)
    roles: Optional[list[str]] = None  # one label per sentence; gold if from the dataset, else predicted
    gold_roles: Optional[list[str]] = None  # gold labels kept separately for RRL evaluation
    meta: dict = field(default_factory=dict)


@dataclass
class Segment:
    """A run of consecutive same-role sentences (possibly a sub-chunk of a long run)."""

    doc_id: str
    seg_id: str  # unique within the whole index, e.g. f"{doc_id}::{k}"
    role: str
    text: str
    sent_start: int  # inclusive sentence index
    sent_end: int  # exclusive sentence index


@dataclass
class Dataset:
    name: str
    corpus: dict[str, Document]
    queries: dict[str, Document]
    qrels: Qrels
    # optional query-id splits, e.g. {"train": [...], "dev": [...], "test": [...]}
    splits: dict[str, list[str]] = field(default_factory=dict)

    def query_subset(self, split: Optional[str]) -> dict[str, Document]:
        """Queries of ``split``. ``None``/"all", or a dataset that declares no splits = every query.
        A split the dataset does not declare is an error, never a silent fallback to all queries
        (that would let weight learning see the evaluation queries)."""
        if split is None or not self.splits or (split == "all" and "all" not in self.splits):
            return self.queries
        if split not in self.splits:
            raise ValueError(f"dataset {self.name!r} has no query split {split!r}; available: {sorted(self.splits)}")
        keep = set(self.splits[split])
        return {q: d for q, d in self.queries.items() if q in keep}
