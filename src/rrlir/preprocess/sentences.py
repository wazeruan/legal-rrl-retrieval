"""Legal-aware sentence splitting for judgment text.

``legal`` mode splits after ``. ? !`` (plus optional closing quotes or
brackets) followed by whitespace and a capital, digit, quote or bracket. It
does not split after abbreviations, initials, dotted acronyms, citations or
ellipses. ``naive`` mode is a plain split after ``. ? !`` and whitespace.
Blank lines always end a paragraph.
"""
from __future__ import annotations

import re
from typing import Literal

from rrlir.types import Document

Mode = Literal["legal", "naive"]

# Lower-cased tokens (without their final period) after which a period does not end a sentence.
# Single letters (initials such as "K.") and dotted acronyms ("A.I.R", "U.S") are handled by rules.
_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "jr", "sr", "st", "smt", "shri", "sri", "hon", "jj",
    "sec", "secs", "ss", "art", "arts", "cl", "para", "paras", "ord", "ch",
    "rr", "ex", "exh", "cr", "crl", "cri", "civ", "app", "supp", "pp", "rs", "co", "ltd",
    "pvt", "inc", "corp", "govt", "dept", "viz", "cf", "vs", "ors", "anr",
})
# "No."/"Nos." are abbreviations only before a number ("No. 5"), not in "the answer is no."
_NUMBER_ABBREVIATIONS = frozenset({"no", "nos"})
_SINGLE_LETTER = re.compile(r"[a-z]")
_DOTTED = re.compile(r"(?:[a-z]\.)+[a-z]")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_NAIVE_BOUNDARY = re.compile(r"(?<=[.?!])\s+")
# punctuation (an ellipsis is 2+ dots), closing quotes/brackets, whitespace, then a sentence start
_CANDIDATE = re.compile(r"(\.{2,}|[.?!])([\"'’”)\]]*)\s+(?=[A-Z0-9\"'‘“(\[<])")
# "(2004) 5 SCC 1." or "1995 AIR 12." right before the period: a citation, not a sentence end
_CITATION_TAIL = re.compile(
    r"(?:\(\d{4}\)|\b(?:19|20)\d{2})\s*\d*\s*"
    r"(?:S\.?\s?C\.?\s?C\.?|S\.?\s?C\.?\s?R\.?|A\.?\s?I\.?\s?R\.?|SC\b|Cr[il]\.?\s?L\.?\s?J|Crl\.?\s?L\.?\s?J)"
    r"[\w.\s]{0,20}$"
)


def _is_boundary(text: str, match: re.Match[str]) -> bool:
    """Decide whether a punctuation candidate found by ``_CANDIDATE`` ends a sentence."""
    punct = match.group(1)
    if punct.startswith(".."):
        return False
    if punct != ".":
        return True
    head = text[: match.start()]
    next_char = text[match.end(): match.end() + 1]
    # A citation followed by a capitalised word ("(2004) 5 SCC 1. The court") ends a sentence;
    # followed by a digit, bracket or quote it is part of a citation list.
    if _CITATION_TAIL.search(head[-80:]) and not next_char.isupper():
        return False
    words = head.split()
    if not words:
        return True
    token = words[-1].lstrip("([{\"'‘“").lower()
    if not token:
        return True
    if token in _NUMBER_ABBREVIATIONS:
        return not next_char.isdigit()
    if token in _ABBREVIATIONS or _SINGLE_LETTER.fullmatch(token) or _DOTTED.fullmatch(token):
        return False
    return True


def _split_legal(paragraph: str) -> list[str]:
    pieces: list[str] = []
    start = 0
    for match in _CANDIDATE.finditer(paragraph):
        if not _is_boundary(paragraph, match):
            continue
        end = match.start() + len(match.group(1)) + len(match.group(2))
        pieces.append(paragraph[start:end])
        start = match.end()
    pieces.append(paragraph[start:])
    return pieces


def split_sentences(text: str, mode: Mode = "legal", min_chars: int = 3) -> list[str]:
    """Split judgment text into sentences.

    Whitespace inside each sentence is collapsed to single spaces. Pieces shorter
    than ``min_chars`` characters are dropped.
    """
    if mode not in ("legal", "naive"):
        raise ValueError(f"unknown splitter mode: {mode!r}")
    sentences: list[str] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        pieces = _NAIVE_BOUNDARY.split(paragraph) if mode == "naive" else _split_legal(paragraph)
        for piece in pieces:
            sentence = " ".join(piece.split())
            if len(sentence) >= min_chars:
                sentences.append(sentence)
    return sentences


def prepare_document(doc: Document, mode: Mode = "legal", min_chars: int = 3) -> Document:
    """Fill ``doc.sentences`` by splitting ``doc.text`` unless sentences are already set."""
    if doc.sentences is None:
        doc.sentences = split_sentences(doc.text, mode, min_chars)
    return doc
