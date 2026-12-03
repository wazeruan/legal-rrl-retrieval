"""Sentence-level segmentation: consecutive same-role runs, packed into token-bounded chunks."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from rrlir.types import Segment


def segment_document(
    doc_id: str,
    sentences: Sequence[str],
    roles: Sequence[str],
    chunk_tokens: int = 256,
    overlap_sentences: int = 0,
    drop_roles: Iterable[str] = (),
) -> list[Segment]:
    """Split a document into role-homogeneous segments of at most ``chunk_tokens`` whitespace tokens.

    Consecutive sentences with the same role form a run. Each run is packed greedily
    into chunks at sentence boundaries; a sentence longer than ``chunk_tokens`` becomes
    its own chunk(s), cut into token pieces. With ``overlap_sentences > 0`` each chunk
    starts with the last k sentences of the previous chunk of the same run. Runs whose
    role is in ``drop_roles`` are omitted. ``seg_id`` numbering is consecutive over kept segments.
    """
    if len(roles) != len(sentences):
        raise ValueError(f"{len(roles)} roles for {len(sentences)} sentences in {doc_id}")
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be >= 1")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    drop = set(drop_roles)
    pieces: list[tuple[str, str, int, int]] = []  # (role, text, sent_start, sent_end)
    for role, start, end in _role_runs(roles):
        if role in drop:
            continue
        for text, lo, hi in _pack(sentences, start, end, chunk_tokens, overlap_sentences):
            pieces.append((role, text, lo, hi))
    return [
        Segment(doc_id=doc_id, seg_id=f"{doc_id}::{i}", role=role, text=text, sent_start=lo, sent_end=hi)
        for i, (role, text, lo, hi) in enumerate(pieces)
    ]


def _role_runs(roles: Sequence[str]) -> list[tuple[str, int, int]]:
    runs: list[tuple[str, int, int]] = []
    start = 0
    for i in range(1, len(roles) + 1):
        if i == len(roles) or roles[i] != roles[start]:
            runs.append((roles[start], start, i))
            start = i
    return runs


def _pack(
    sentences: Sequence[str], start: int, end: int, max_tokens: int, overlap: int
) -> list[tuple[str, int, int]]:
    """Greedy packing of sentences[start:end] into chunks. Returns (text, lo, hi) triples."""
    counts = [len(s.split()) for s in sentences[start:end]]

    def tokens(lo: int, hi: int) -> int:
        return sum(counts[lo - start:hi - start])

    out: list[tuple[str, int, int]] = []
    lo = start  # first sentence of the open chunk
    i = start
    while i < end:
        n = counts[i - start]
        if n > max_tokens:
            if lo < i:
                out.append(_emit(sentences, lo, i))
            out.extend((piece, i, i + 1) for piece in _split_tokens(sentences[i], max_tokens))
            lo = i + 1
            i += 1
            continue
        if i > lo and tokens(lo, i) + n > max_tokens:
            out.append(_emit(sentences, lo, i))
            lo = max(lo + 1, i - overlap)
            while lo < i and tokens(lo, i) + n > max_tokens:
                lo += 1
            continue
        i += 1
    if lo < end:
        out.append(_emit(sentences, lo, end))
    return out


def _emit(sentences: Sequence[str], lo: int, hi: int) -> tuple[str, int, int]:
    return " ".join(sentences[lo:hi]), lo, hi


def _split_tokens(text: str, max_tokens: int) -> list[str]:
    tokens = text.split()
    return [" ".join(tokens[k:k + max_tokens]) for k in range(0, len(tokens), max_tokens)]
