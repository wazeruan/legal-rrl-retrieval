"""Segmentation: role runs, token-bounded chunks, overlap, dropped roles, numbering."""
import pytest

from rrlir.segment import segment_document


def test_consecutive_same_role_sentences_merge() -> None:
    sents = ["a1", "a2", "b1", "b2", "b3", "a3"]
    roles = ["A", "A", "B", "B", "B", "A"]
    segs = segment_document("d", sents, roles, chunk_tokens=100)
    assert [(s.role, s.sent_start, s.sent_end, s.text) for s in segs] == [
        ("A", 0, 2, "a1 a2"),
        ("B", 2, 5, "b1 b2 b3"),
        ("A", 5, 6, "a3"),
    ]
    assert [s.seg_id for s in segs] == ["d::0", "d::1", "d::2"]


def test_chunk_boundaries_are_exact() -> None:
    # five sentences of 4 tokens each, 8-token chunks: two sentences per chunk
    sents = [" ".join(f"s{i}w{j}" for j in range(4)) for i in range(5)]
    segs = segment_document("d", sents, ["X"] * 5, chunk_tokens=8)
    assert [(s.sent_start, s.sent_end) for s in segs] == [(0, 2), (2, 4), (4, 5)]
    assert all(len(s.text.split()) <= 8 for s in segs)


def test_long_sentence_becomes_its_own_chunks() -> None:
    long_sent = " ".join(f"w{i}" for i in range(10))  # 10 tokens > chunk 4
    segs = segment_document("d", [long_sent, "short one"], ["A", "A"], chunk_tokens=4)
    assert [(s.sent_start, s.sent_end) for s in segs] == [(0, 1), (0, 1), (0, 1), (1, 2)]
    assert [s.text for s in segs[:3]] == ["w0 w1 w2 w3", "w4 w5 w6 w7", "w8 w9"]
    assert segs[3].text == "short one"


def test_overlap_repeats_last_sentence_within_run() -> None:
    # four sentences of 2 tokens, chunks of 4 tokens, overlap of one sentence
    sents = ["a b", "c d", "e f", "g h"]
    segs = segment_document("d", sents, ["X"] * 4, chunk_tokens=4, overlap_sentences=1)
    assert [(s.sent_start, s.sent_end) for s in segs] == [(0, 2), (1, 3), (2, 4)]


def test_overlap_does_not_cross_role_runs() -> None:
    segs = segment_document("d", ["a b", "c d", "e f"], ["A", "A", "B"], chunk_tokens=4, overlap_sentences=1)
    assert [(s.role, s.sent_start, s.sent_end) for s in segs] == [("A", 0, 2), ("B", 2, 3)]


def test_drop_roles_omits_segments_and_renumbers() -> None:
    sents = ["p1", "f1", "p2", "f2"]
    roles = ["PREAMBLE", "FAC", "PREAMBLE", "FAC"]
    segs = segment_document("d", sents, roles, chunk_tokens=100, drop_roles=["PREAMBLE"])
    assert [(s.seg_id, s.role, s.sent_start) for s in segs] == [("d::0", "FAC", 1), ("d::1", "FAC", 3)]


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        segment_document("d", ["one", "two"], ["A"])


def test_empty_document_gives_no_segments() -> None:
    assert segment_document("d", [], []) == []
