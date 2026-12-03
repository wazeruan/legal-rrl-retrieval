"""Dense chunk-level retrieval (B3): score(q, d) = max over d's chunks of cosine(e_q, e_chunk)."""
from __future__ import annotations

from rrlir.embed.base import Embedder
from rrlir.index.store import SegmentIndex
from rrlir.retrieve.base import Retriever, top_k_run
from rrlir.types import Document, Run


class DenseChunkRetriever(Retriever):
    """Max-over-chunks cosine retrieval. The index is role-agnostic (see ``build_chunk_index``)."""

    def __init__(self, index: SegmentIndex, embedder: Embedder):
        self.index = index
        self.embedder = embedder

    def retrieve(self, queries: dict[str, Document], k: int) -> Run:
        run: Run = {}
        for qid, query in queries.items():
            qvec = self.embedder.encode([query.text], kind="query")[0]
            doc_scores = self.index.max_per_doc(self.index.vectors @ qvec)
            run[qid] = top_k_run(self.index.doc_ids, doc_scores, k, exclude=query.doc_id)
        return run
