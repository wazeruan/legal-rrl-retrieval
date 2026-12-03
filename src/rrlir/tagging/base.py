"""Tagger interface: assigns one rhetorical role per sentence."""
from __future__ import annotations

from abc import ABC, abstractmethod

from rrlir.types import Document


class Tagger(ABC):
    def __init__(self, labels: list[str]):
        self.labels = list(labels)

    @abstractmethod
    def tag(self, doc: Document) -> list[str]:
        """Return a list of labels, len == len(doc.sentences), each in self.labels."""

    def tag_many(self, docs: list[Document]) -> dict[str, list[str]]:
        from tqdm import tqdm

        return {d.doc_id: self.tag(d) for d in tqdm(docs, desc=f"tag[{type(self).__name__}]")}
