"""LegalEval RR json loader and IL-TUR label mapping, on a hand-written two-document fixture."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rrlir.data.legaleval_rr import ILTUR_RR_LABEL_MAP, load_iltur_rr_records, load_legaleval_rr


def _span(text: str, start: int, label: str, *, with_text: bool = True) -> dict:
    value = {"start": start, "end": start + len(text), "labels": [label]}
    if with_text:
        value["text"] = text
    return {"value": value}


FIXTURE = [
    {
        # results listed out of order on purpose; the first span has no "text" field
        "id": "doc-a",
        "data": {"text": "Court of X\n\nFacts follow. The appeal fails."},
        "annotations": [{"result": [
            _span("The appeal fails.", 26, "RPC"),
            _span("Court of X", 0, "Preamble"),
            _span("Facts follow.", 12, "Fact", with_text=False),
        ]}],
    },
    {
        "id": 7,
        "data": {"text": "Statute applies. Dissent noted. Nothing else."},
        "annotations": [{"result": [
            _span("Statute applies.", 0, "Statute"),
            _span("Dissent noted.", 17, "Dissent"),
            _span("Nothing else.", 32, "None"),
        ]}],
    },
]


@pytest.fixture()
def legaleval_path(tmp_path: Path) -> Path:
    path = tmp_path / "train.json"
    path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    return path


def test_legaleval_documents_sentences_and_roles(legaleval_path: Path) -> None:
    docs = load_legaleval_rr(legaleval_path)
    assert [d.doc_id for d in docs] == ["doc-a", "7"]

    a = docs[0]
    assert a.text == "Court of X\n\nFacts follow. The appeal fails."
    assert a.sentences == ["Court of X", "Facts follow.", "The appeal fails."]
    assert a.gold_roles == ["PREAMBLE", "FAC", "RPC"]
    assert a.roles == a.gold_roles

    b = docs[1]
    assert b.sentences == ["Statute applies.", "Dissent noted.", "Nothing else."]
    assert b.gold_roles == ["STA", "ANALYSIS", "NONE"]


def test_legaleval_spans_sorted_by_start_offset(legaleval_path: Path) -> None:
    starts = []
    for doc in load_legaleval_rr(legaleval_path):
        starts.append([doc.text.index(s) for s in doc.sentences])
    assert all(seq == sorted(seq) for seq in starts)


def test_legaleval_unknown_label_is_an_error(tmp_path: Path) -> None:
    bad = [{"id": 1, "data": {"text": "Hello there."},
            "annotations": [{"result": [_span("Hello there.", 0, "Bogus")]}]}]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Bogus"):
        load_legaleval_rr(path)


def test_iltur_label_map_choices() -> None:
    assert ILTUR_RR_LABEL_MAP["Dissent"] == "ANALYSIS"
    assert ILTUR_RR_LABEL_MAP["PrecedentOverruled"] == "PRE_NOT_RELIED"
    assert ILTUR_RR_LABEL_MAP["None"] == "NONE"
    assert ILTUR_RR_LABEL_MAP["Fact"] == "FAC"
    assert ILTUR_RR_LABEL_MAP["RulingByLowerCourt"] == "RLC"
    assert len(ILTUR_RR_LABEL_MAP) == 13


def test_iltur_records_mapped_to_project_labels() -> None:
    records = [
        {"id": "x1", "text": ["The appellant was tried.", "Issue is whether he is liable.", "Appeal dismissed."],
         "labels": ["Fact", "Issue", "RulingByPresentCourt"]},
        {"id": "x2", "text": ["Precedent overruled here."], "labels": ["PrecedentOverruled"]},
    ]
    docs = load_iltur_rr_records(records)
    assert docs[0].sentences == ["The appellant was tried.", "Issue is whether he is liable.", "Appeal dismissed."]
    assert docs[0].gold_roles == ["FAC", "ISSUE", "RPC"]
    assert docs[1].gold_roles == ["PRE_NOT_RELIED"]
    assert docs[0].doc_id == "x1"


def test_iltur_records_length_mismatch_is_an_error() -> None:
    with pytest.raises(ValueError, match="labels"):
        load_iltur_rr_records([{"id": "y", "text": ["One.", "Two."], "labels": ["Fact"]}])
