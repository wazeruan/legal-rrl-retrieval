"""Rhetorical-role data in the BUILD / LegalEval RR json layout, and IL-TUR rr records.

LegalEval json: a list of ``{"id", "data": {"text"}, "annotations": [{"result": [...]}]}``.
Each result is one sentence span ``{"value": {"start", "end", "text", "labels": [LABEL]}}``.
Spans are ordered by start offset. The first annotation is used.

Label mapping: IL-TUR names (``ILTUR_RR_LABEL_MAP``) and LegalEval's own names are both
accepted and mapped to the project's label set (``rrlir.config.DEFAULT_LABELS``).
Choices: ``Dissent`` is an opinion of a judge, so it maps to ANALYSIS (the court's
evaluation); ``PrecedentOverruled`` maps to PRE_NOT_RELIED (a precedent the court does not
rely on); ``None`` maps to NONE.
"""
from __future__ import annotations

import logging

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from rrlir.config import DEFAULT_LABELS
from rrlir.types import Document

ILTUR_RR_LABEL_MAP: dict[str, str] = {
    "Fact": "FAC",
    "Issue": "ISSUE",
    "ArgumentPetitioner": "ARG_PETITIONER",
    "ArgumentRespondent": "ARG_RESPONDENT",
    "Statute": "STA",
    "Dissent": "ANALYSIS",
    "PrecedentReliedUpon": "PRE_RELIED",
    "PrecedentNotReliedUpon": "PRE_NOT_RELIED",
    "PrecedentOverruled": "PRE_NOT_RELIED",
    "RulingByLowerCourt": "RLC",
    "RatioOfTheDecision": "RATIO",
    "RulingByPresentCourt": "RPC",
    "None": "NONE",
}
# LegalEval's own names for the labels that IL-TUR does not have
_LEGALEVAL_EXTRA_MAP: dict[str, str] = {"Preamble": "PREAMBLE", "Analysis": "ANALYSIS"}


log = logging.getLogger(__name__)

def _lookup(raw: str) -> str:
    """Map one raw label name to a project label (case-insensitive). Raises ValueError if unknown."""
    key = str(raw).strip()
    for table in (ILTUR_RR_LABEL_MAP, _LEGALEVAL_EXTRA_MAP):
        if key in table:
            return table[key]
    lowered = {k.lower(): v for k, v in {**ILTUR_RR_LABEL_MAP, **_LEGALEVAL_EXTRA_MAP}.items()}
    if key.lower() in lowered:
        return lowered[key.lower()]
    if key.upper() in DEFAULT_LABELS:
        return key.upper()
    raise ValueError(f"unknown rhetorical-role label {raw!r}")


def _span_text(value: Mapping[str, Any], text: str) -> str:
    raw = value.get("text")
    if raw is None:
        start, end = int(value["start"]), int(value["end"])
        raw = text[start:end]
    return str(raw).strip()


def _document(doc_id: str, text: str, sentences: list[str], labels: list[str]) -> Document:
    return Document(
        doc_id=doc_id,
        text=text,
        sentences=sentences,
        roles=list(labels),
        gold_roles=list(labels),
        meta={"source": "legaleval_rr"},
    )


def load_legaleval_rr(path: str | Path) -> list[Document]:
    """Read a BUILD/LegalEval RR json file into documents with sentences and gold roles."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a list of documents")
    docs = []
    for rec in records:
        doc_id = str(rec["id"])
        text = str(rec["data"]["text"])
        annotations = rec.get("annotations") or []
        if not annotations or not annotations[0].get("result"):
            log.warning("skipping document %s: no annotations", doc_id)
            continue
        spans = []
        for result in annotations[0].get("result", []):
            value = result["value"]
            labels = value.get("labels") or []
            if len(labels) != 1:
                raise ValueError(f"document {doc_id}: span at {value.get('start')} has {len(labels)} labels, need 1")
            spans.append((int(value["start"]), _span_text(value, text), _lookup(labels[0])))
        spans.sort(key=lambda s: s[0])  # stable: equal starts keep file order
        docs.append(_document(doc_id, text, [s[1] for s in spans], [s[2] for s in spans]))
    return docs


def load_iltur_rr_records(records: Iterable[Mapping[str, Any]]) -> list[Document]:
    """Documents from IL-TUR rr records ``{"id", "text": [sentence, ...], "labels": [label, ...]}``."""
    docs = []
    for rec in records:
        sentences = [str(s).strip() for s in rec["text"]]
        labels = [_lookup(x) for x in rec["labels"]]
        if len(labels) != len(sentences):
            raise ValueError(f"record {rec['id']}: {len(labels)} labels for {len(sentences)} sentences")
        docs.append(_document(str(rec["id"]), "\n".join(sentences), sentences, labels))
    return docs
