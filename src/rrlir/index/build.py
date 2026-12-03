"""Builders for the three index types: doc vectors, role-agnostic chunks, role-aware segments."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from rrlir.embed.base import Embedder
from rrlir.index.store import SegmentIndex
from rrlir.segment import segment_document
from rrlir.types import Document, Segment

ANY_ROLE = "ANY"
DOC_ROLE = "DOC"


def embed_segments(segments: list[Segment], embedder: Embedder) -> SegmentIndex:
    """Embed each segment's text as a passage."""
    vectors = embedder.encode([s.text for s in segments], kind="passage")
    return SegmentIndex(vectors=vectors, segments=segments)


def build_role_index(
    corpus: dict[str, Document],
    embedder: Embedder,
    chunk_tokens: int,
    overlap_sentences: int,
    drop_roles: Iterable[str] = (),
) -> SegmentIndex:
    """Role-aware index: segments keep their (predicted or gold) role."""
    segments: list[Segment] = []
    for doc_id in sorted(corpus):
        doc = corpus[doc_id]
        if doc.roles is None or doc.sentences is None:
            raise ValueError(f"document {doc_id} needs sentences and roles (run the tag stage first)")
        segments.extend(segment_document(doc_id, doc.sentences, doc.roles, chunk_tokens,
                                         overlap_sentences, drop_roles))
    return embed_segments(segments, embedder)


def build_chunk_index(
    corpus: dict[str, Document],
    embedder: Embedder,
    chunk_tokens: int,
    overlap_sentences: int = 0,
    drop_roles: Iterable[str] = (),
) -> SegmentIndex:
    """Role-agnostic index (B3): sentences of kept roles are packed into fixed token windows."""
    drop = set(drop_roles)
    segments: list[Segment] = []
    for doc_id in sorted(corpus):
        doc = corpus[doc_id]
        if doc.sentences is None:
            raise ValueError(f"document {doc_id} has no sentences")
        if doc.roles is None:
            raise ValueError(f"document {doc_id} has no roles; drop_roles needs them")
        kept = [s for s, r in zip(doc.sentences, doc.roles) if r not in drop]
        segments.extend(segment_document(doc_id, kept, [ANY_ROLE] * len(kept), chunk_tokens,
                                         overlap_sentences))
    return embed_segments(segments, embedder)


def build_doc_index(
    corpus: dict[str, Document],
    embedder: Embedder,
    mode: str,
    chunk_tokens: int,
    max_seq_length: int,
) -> SegmentIndex:
    """One vector per document (B2).

    ``truncate``: embed the first ``max_seq_length`` whitespace tokens of the document.
    ``mean``: mean of the document's role-agnostic chunk embeddings, renormalised.
    """
    doc_ids = sorted(corpus)
    if mode == "truncate":
        texts = [" ".join(corpus[d].text.split()[:max_seq_length]) for d in doc_ids]
        vectors = embedder.encode(texts, kind="passage")
    elif mode == "mean":
        chunks = build_chunk_index(corpus, embedder, chunk_tokens)
        pos = {d: i for i, d in enumerate(doc_ids)}
        rows = np.array([pos[s.doc_id] for s in chunks.segments], dtype=np.int64)
        sums = np.zeros((len(doc_ids), embedder.dim), dtype=np.float64)
        np.add.at(sums, rows, chunks.vectors.astype(np.float64))
        norms = np.linalg.norm(sums, axis=1, keepdims=True)
        vectors = np.divide(sums, norms, out=np.zeros_like(sums), where=norms > 0)
    else:
        raise ValueError(f"unknown dense_doc mode: {mode}")
    segments = [
        Segment(doc_id=d, seg_id=f"{d}::0", role=DOC_ROLE, text="", sent_start=0,
                sent_end=len(corpus[d].sentences or []))
        for d in doc_ids
    ]
    return SegmentIndex(vectors=vectors, segments=segments)
