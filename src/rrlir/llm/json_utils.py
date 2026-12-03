"""Robust JSON extraction from LLM replies, and a validated completion helper."""
from __future__ import annotations

import inspect
import json
import logging
import re
from typing import Any, Callable

from .base import LLMClient, LLMResponse

log = logging.getLogger(__name__)

CORRECTIVE_NOTE = (
    "Your previous reply was not valid JSON matching the schema: {err}. Reply with JSON only."
)

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


class JSONParseError(ValueError):
    """No valid JSON object could be extracted or validated from an LLM reply."""


def _balanced_end(s: str, start: int) -> int | None:
    """Index of the '}' closing the '{' at ``start`` (string-aware), or None."""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _first_object(s: str) -> dict | None:
    start = s.find("{")
    while start != -1:
        end = _balanced_end(s, start)
        if end is not None:
            try:
                obj = json.loads(s[start:end + 1])
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                return obj
        start = s.find("{", start + 1)
    return None


def extract_json(text: str) -> dict:
    """Return the first balanced JSON object in ``text``.

    Fenced ```json blocks are tried first; then the whole text. Braces inside
    JSON strings are ignored when matching. Raises JSONParseError if none found.
    """
    if not isinstance(text, str):
        raise JSONParseError(f"reply is not text: {type(text).__name__}")
    for block in _FENCE_RE.findall(text):
        obj = _first_object(block)
        if obj is not None:
            return obj
    obj = _first_object(text)
    if obj is None:
        raise JSONParseError("no JSON object found in reply")
    return obj


def accepts_kw(fn: Callable[..., Any], name: str) -> bool:
    """True if ``fn`` takes keyword ``name`` explicitly or through ``**kwargs``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _evict(client: LLMClient, system: str, user: str, kw: dict) -> None:
    """Drop a cached bad reply so it is never replayed (no-op if no cache in the chain)."""
    evict = getattr(client, "evict", None)
    if callable(evict):
        evict(system, user, **{k: kw[k] for k in ("max_tokens", "temperature") if k in kw})


def complete_json(client: LLMClient, system: str, user: str, *,
                  validate: Callable[[dict], None], max_parse_retries: int = 2,
                  purpose: str = "", **kw: Any) -> dict:
    """Call the LLM until its reply is a JSON object that passes ``validate``.

    ``validate`` raises ValueError (or KeyError/TypeError) on schema problems.
    Retries append a corrective note to the user prompt and bypass the cache.
    Replies that fail are evicted from the cache. Raises JSONParseError after
    ``max_parse_retries`` retries.
    """
    supports_bypass = accepts_kw(client.complete, "bypass_cache")
    prompt_user = user
    last_err = ""
    attempts = max_parse_retries + 1
    for attempt in range(attempts):
        call_kw = dict(kw)
        if attempt > 0 and supports_bypass:
            call_kw["bypass_cache"] = True
        resp: LLMResponse = client.complete(system, prompt_user, purpose=purpose, **call_kw)
        try:
            obj = extract_json(resp.text)
            validate(obj)
            return obj
        except (ValueError, KeyError, TypeError) as e:
            last_err = str(e) or type(e).__name__
            _evict(client, system, prompt_user, kw)
            if attempt < attempts - 1:
                log.warning("complete_json(purpose=%r): attempt %d invalid (%s); retrying",
                            purpose, attempt + 1, last_err)
                prompt_user = user + "\n\n" + CORRECTIVE_NOTE.format(err=last_err)
    raise JSONParseError(
        f"no valid JSON after {attempts} attempt(s) (purpose={purpose!r}): {last_err}"
    )
