"""Deterministic offline LLM client for tests and the toy pipeline.

Routes on ``purpose`` and parses the formats in ``prompt_format.py``.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any

from ..config import DEFAULT_LABELS
from .base import LLMClient, LLMResponse
from .prompt_format import (
    LABELS_LINE_RE,
    LISTWISE_CANDIDATE_RE,
    POINTWISE_CANDIDATE_RE,
    PURPOSE_RERANK_LISTWISE,
    PURPOSE_RERANK_POINTWISE,
    PURPOSE_TAG,
    QUERY_RE,
    TARGET_LINE_RE,
)

FAIL_TEXT = "Sorry, I cannot comply"

_WORD_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be been but by for from had has have he her his i in is it its "
    "of on or our she that the their them they this to was we were which who will with "
    "would not no also than then there these those such any been being do does did".split()
)

_PREAMBLE_START_RE = re.compile(
    r"(IN THE\b|Hon'ble\b|Coram\b|JUDGMENT\b|Petitioner\b|Respondent\b)", re.I
)
_CITATION_RE = re.compile(r"\(\d{4}\)|\bAIR\b|\bSCC\b| v\. ")


def _words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def score_from_jaccard(j: float) -> int:
    if j >= 0.25:
        return 3
    if j >= 0.15:
        return 2
    if j >= 0.07:
        return 1
    return 0


def _is_all_caps(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 3 and all(c.isupper() for c in letters) and len(text) <= 150


def heuristic_label(text: str) -> str:
    """Keyword heuristic for one sentence. Checked in priority order."""
    t = text.strip()
    low = t.lower()

    def has(pattern: str) -> bool:
        return re.search(pattern, low) is not None

    if _PREAMBLE_START_RE.match(t) or _is_all_caps(t):
        return "PREAMBLE"
    if has(r"trial court|high court held|lower court"):
        return "RLC"
    if has(r"\b(petitioners?|appellants?)\b") and has(r"\b(contended|submitted)\b"):
        return "ARG_PETITIONER"
    if has(r"\b(respondents?|state)\b") and has(r"\b(contended|argued)\b"):
        return "ARG_RESPONDENT"
    if has(r"distinguished|not applicable|overruled"):
        return "PRE_NOT_RELIED"
    if has(r"\b(relied|followed)\b") and _CITATION_RE.search(t):
        return "PRE_RELIED"
    if has(r"\bissue\b|question for consideration|\bwhether\b"):
        return "ISSUE"
    if re.search(r"\bSection\b|\bSec\.|\bAct\b|\bArticle\b", t):
        return "STA"
    if has(r"dismissed|allowed|disposed|set aside|acquitted"):
        return "RPC"
    if has(r"we are of the view|principle|settled law|hold that"):
        return "RATIO"
    if has(r"complainant|deceased|on the night|was married|alleged|incident|\bfir\b"):
        return "FAC"
    if has(r"considered|evidence|perused|in our opinion"):
        return "ANALYSIS"
    return "NONE"


class MockLLM(LLMClient):
    """Offline client. ``fail_first_n``: first n calls return non-JSON text.
    ``wrap_in_prose``: wrap JSON in prose and a ```json fence."""

    model = "mock"

    def __init__(self, fail_first_n: int = 0, wrap_in_prose: bool = False):
        self.fail_first_n = fail_first_n
        self.wrap_in_prose = wrap_in_prose
        self.n_calls = 0
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, *, max_tokens: int | None = None,
                 temperature: float | None = None, purpose: str = "", **_: Any) -> LLMResponse:
        with self._lock:
            self.n_calls += 1
            failing = self.n_calls <= self.fail_first_n
        if failing:
            text = FAIL_TEXT
        else:
            text = self._render(self._route(purpose, user))
        return LLMResponse(
            text=text,
            input_tokens=len((system + " " + user).split()),
            output_tokens=len(text.split()),
            cached=False,
            model=self.model,
        )

    def _render(self, obj: dict) -> str:
        body = json.dumps(obj, ensure_ascii=False)
        if self.wrap_in_prose:
            return f"Here is my answer.\n\n```json\n{body}\n```\nLet me know if you need more."
        return body

    def _route(self, purpose: str, user: str) -> dict:
        if purpose == PURPOSE_TAG:
            return self._tag(user)
        if purpose == PURPOSE_RERANK_POINTWISE:
            return self._pointwise(user)
        if purpose == PURPOSE_RERANK_LISTWISE:
            return self._listwise(user)
        raise ValueError(f"MockLLM has no route for purpose {purpose!r}")

    @staticmethod
    def _tag(user: str) -> dict:
        m = LABELS_LINE_RE.search(user)
        allowed = [x.strip() for x in m.group(1).split(",") if x.strip()] if m else list(DEFAULT_LABELS)
        fallback = "NONE" if "NONE" in allowed else allowed[-1]
        labels = []
        for sid, sentence in TARGET_LINE_RE.findall(user):
            label = heuristic_label(sentence)
            if label not in allowed:
                label = fallback
            labels.append({"id": int(sid), "label": label})
        return {"labels": labels}

    @staticmethod
    def _pointwise(user: str) -> dict:
        q = QUERY_RE.search(user)
        c = POINTWISE_CANDIDATE_RE.search(user)
        if not q or not c:
            raise ValueError("rerank_pointwise prompt needs <query> and <candidate>")
        j = jaccard(_words(q.group(1)), _words(c.group(1)))
        return {"score": score_from_jaccard(j), "reason": "mock"}

    @staticmethod
    def _listwise(user: str) -> dict:
        q = QUERY_RE.search(user)
        if not q:
            raise ValueError("rerank_listwise prompt needs <query>")
        qw = _words(q.group(1))
        scored = []
        for cid, text in LISTWISE_CANDIDATE_RE.findall(user):
            is_int = cid.isdigit()
            key_val: int | str = int(cid) if is_int else cid
            scored.append((-jaccard(qw, _words(text)), 0 if is_int else 1, key_val))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        return {"ranking": [v for _, _, v in scored]}
