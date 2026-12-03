"""Taggers that need no model: gold labels from the dataset, and the all-NONE baseline."""
from __future__ import annotations

from rrlir.tagging.base import Tagger
from rrlir.types import Document


class GoldTagger(Tagger):
    """Returns the dataset's gold roles. Fails if a document has none."""

    def tag(self, doc: Document) -> list[str]:
        if doc.gold_roles is None:
            raise ValueError(f"document {doc.doc_id} has no gold roles; use another tagger backend")
        if doc.sentences is not None and len(doc.gold_roles) != len(doc.sentences):
            raise ValueError(f"document {doc.doc_id}: {len(doc.gold_roles)} gold roles for {len(doc.sentences)} sentences")
        return list(doc.gold_roles)


class NoneTagger(Tagger):
    """Labels every sentence NONE (ablation: no role information)."""

    def tag(self, doc: Document) -> list[str]:
        if doc.sentences is None:
            raise ValueError(f"document {doc.doc_id} has no sentences")
        return ["NONE"] * len(doc.sentences)
