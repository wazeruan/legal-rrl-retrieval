"""Dense document-level retrieval (B2): one vector per document, cosine similarity."""
from __future__ import annotations

from rrlir.embed.base import Embedder
from rrlir.index.store import SegmentIndex
from rrlir.retrieve.base import Retriever, top_k_run
from rrlir.types import Document, Run


class DenseDocRetriever(Retriever):
    """Scores each document by cosine(query vector, doc vector).

    The query is embedded from its whole text (kind="query"). The index rows are
    documents, built by ``index.build.build_doc_index``.
    """

    def __init__(self, index: SegmentIndex, embedder: Embedder):
        self.index = index
        self.embedder = embedder

    def retrieve(self, queries: dict[str, Document], k: int) -> Run:
        run: Run = {}
        for qid, query in queries.items():
            qvec = self.embedder.encode([query.text], kind="query")[0]
            scores = self.index.vectors @ qvec
            run[qid] = top_k_run(self.index.doc_ids, scores, k, exclude=query.doc_id)
        return run
