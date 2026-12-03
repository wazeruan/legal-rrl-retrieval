"""Prompt formats shared between the pipeline modules and ``MockLLM``.

``MockLLM`` parses these exact formats, so every module that builds an LLM
prompt for a given ``purpose`` must follow them. The ``format_*`` builders
below produce them.

purpose="tag"
    User prompt lines:
        LABELS: FAC, ISSUE, RPC, ...          (allowed labels, one line)
        [C] <context sentence>                 (context only, never labelled)
        [S<i>] <sentence>                      (target sentence, i = integer index)
    Expected reply: {"labels": [{"id": <i>, "label": "<LABEL>"}, ...]}
    one entry per [S<i>] line, label drawn from the LABELS line.

purpose="rerank_pointwise"
    User prompt contains <query>...</query> and <candidate>...</candidate>.
    Expected reply: {"score": <int 0-3>, "reason": "..."}

purpose="rerank_listwise"
    User prompt contains <query>...</query> and several
    <candidate id="N">...</candidate> blocks (N = candidate id, as given).
    Expected reply: {"ranking": [<ids, best first>]}

Sentences and candidate texts must not contain newlines (builders replace them
with spaces), so that each [S<i>] line is a single line.
"""
from __future__ import annotations

import re
from typing import Sequence

PURPOSE_TAG = "tag"
PURPOSE_RERANK_POINTWISE = "rerank_pointwise"
PURPOSE_RERANK_LISTWISE = "rerank_listwise"

LABELS_LINE_RE = re.compile(r"^LABELS:[ \t]*(.+)$", re.M)
TARGET_LINE_RE = re.compile(r"^\[S(\d+)\] (.*)$", re.M)
QUERY_RE = re.compile(r"<query>(.*?)</query>", re.S)
POINTWISE_CANDIDATE_RE = re.compile(r"<candidate>(.*?)</candidate>", re.S)
LISTWISE_CANDIDATE_RE = re.compile(r'<candidate id="([^"]+)">(.*?)</candidate>', re.S)


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def format_tag_prompt(targets: Sequence[tuple[int, str]], context: Sequence[str],
                      labels: Sequence[str], context_after: Sequence[str] = ()) -> str:
    """Build the user prompt for purpose="tag". ``targets`` = [(sentence_index, text)].

    ``context`` precedes the targets; ``context_after`` (optional, default none) follows them
    under its own header. Both are unlabelled ``[C]`` lines.
    """
    lines = [f"LABELS: {', '.join(labels)}", "", "Context (do not label):"]
    lines += [f"[C] {_one_line(c)}" for c in context]
    lines += ["", "Target sentences:"]
    lines += [f"[S{int(i)}] {_one_line(s)}" for i, s in targets]
    if context_after:
        lines += ["", "Context after (do not label):"]
        lines += [f"[C] {_one_line(c)}" for c in context_after]
    return "\n".join(lines)


def format_pointwise_prompt(query: str, candidate: str) -> str:
    """Build the user prompt for purpose="rerank_pointwise"."""
    return f"<query>{_one_line(query)}</query>\n<candidate>{_one_line(candidate)}</candidate>"


def format_listwise_prompt(query: str, candidates: Sequence[tuple[str, str]]) -> str:
    """Build the user prompt for purpose="rerank_listwise". ``candidates`` = [(id, text)]."""
    lines = [f"<query>{_one_line(query)}</query>"]
    lines += [f'<candidate id="{cid}">{_one_line(text)}</candidate>' for cid, text in candidates]
    return "\n".join(lines)
