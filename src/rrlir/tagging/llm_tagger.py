"""LLM rhetorical-role tagger.

A document's sentences are split into consecutive windows of ``cfg.window`` target
sentences. Each window is one LLM call whose prompt also carries up to ``cfg.context``
unlabelled sentences on each side. The reply must give exactly one valid label per
target id; invalid replies are retried (``cfg.max_parse_retries``) and then replaced by
a fallback label. Whole-document results are cached on disk.

``estimate_tagging_cost`` and ``estimate_rerank_cost`` are pure dry-run helpers that
build the same prompt sizes without calling a model.
"""
from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tqdm import tqdm

from rrlir.config import LABEL_DESCRIPTIONS, LLMCfg, RerankCfg, TaggerCfg
from rrlir.llm import LLMClient, LLMResponse, UsageLogger, build_llm, complete_json, estimate_tokens, llm_model_key
from rrlir.llm.json_utils import JSONParseError, accepts_kw
from rrlir.llm.prompt_format import format_tag_prompt
from rrlir.tagging.base import Tagger
from rrlir.tagging.examples import select_examples
from rrlir.types import Document
from rrlir.utils.common import read_json, stable_hash, write_json

log = logging.getLogger(__name__)

PROMPT_VERSION = "tag-v1"
OUTPUT_TOKENS_PER_SENTENCE = 12  # estimate: JSON entry {"id": 123, "label": "ARG_RESPONDENT"}
RERANK_POINTWISE_OUTPUT_TOKENS = 40  # estimate: {"score": 3, "reason": "..."}
RERANK_LISTWISE_OUTPUT_TOKENS_PER_CANDIDATE = 4  # estimate: one id in the ranking
WORDS_TO_TOKENS = 1.3
PROMPT_OVERHEAD_TOKENS = 300


def build_system_prompt(labels: Sequence[str], examples: Sequence[tuple[str, str]] = ()) -> str:
    """System prompt for purpose="tag": task, allowed labels, JSON schema, optional examples."""
    label_lines = []
    for label in labels:
        desc = LABEL_DESCRIPTIONS.get(label)
        label_lines.append(f"- {label}: {desc}" if desc else f"- {label}")
    parts = [
        "You label the rhetorical role of each sentence in an Indian court judgment.",
        "Each target sentence (lines marked [S<id>]) gets exactly one role from the list below.",
        "Lines marked [C] are context only. They help you understand the target sentences, "
        "but they must never be labelled or appear in your reply.",
        "",
        "Allowed labels:",
        *label_lines,
        "",
        "Reply with JSON only, exactly in this schema:",
        '{"labels": [{"id": <integer>, "label": "<LABEL>"}]}',
        "Include one entry per target id, using the integer after S, and no other ids. "
        "Every label must be one of the allowed labels.",
    ]
    if examples:
        parts += ["", "Examples (sentence -> role):"]
        parts += [f'- "{sentence}" -> {label}' for sentence, label in examples]
    return "\n".join(parts)


def _windows(n: int, window: int, context: int) -> Iterator[tuple[int, int, list[int], list[int]]]:
    """Yield (start, end, context_before_ids, context_after_ids) for consecutive windows over n sentences."""
    for start in range(0, n, window):
        end = min(start + window, n)
        before = list(range(max(0, start - context), start))
        after = list(range(end, min(n, end + context)))
        yield start, end, before, after


def _window_prompt(sentences: Sequence[str], start: int, end: int, before: Sequence[int],
                   after: Sequence[int], labels: Sequence[str]) -> str:
    targets = [(i, sentences[i]) for i in range(start, end)]
    return format_tag_prompt(
        targets,
        [sentences[i] for i in before],
        labels,
        context_after=[sentences[i] for i in after],
    )


class _CountingClient(LLMClient):
    """Counts calls and forwards ``bypass_cache`` only when the inner client accepts it."""

    def __init__(self, inner: LLMClient, on_call: Callable[[], None]):
        self.inner = inner
        self._on_call = on_call
        self._takes_bypass = accepts_kw(inner.complete, "bypass_cache")

    def complete(self, system: str, user: str, *, max_tokens: int | None = None,
                 temperature: float | None = None, purpose: str = "",
                 bypass_cache: bool = False) -> LLMResponse:
        self._on_call()
        extra: dict[str, Any] = {"bypass_cache": True} if bypass_cache and self._takes_bypass else {}
        return self.inner.complete(system, user, max_tokens=max_tokens, temperature=temperature,
                                   purpose=purpose, **extra)

    def evict(self, system: str, user: str, *, max_tokens: int | None = None,
              temperature: float | None = None) -> bool:
        fn = getattr(self.inner, "evict", None)
        return bool(fn(system, user, max_tokens=max_tokens, temperature=temperature)) if callable(fn) else False


class LLMTagger(Tagger):
    """Tags documents with an LLM, one call per window of target sentences."""

    def __init__(self, labels: list[str], cfg: TaggerCfg, client: LLMClient | None = None):
        super().__init__(labels)
        if not self.labels:
            raise ValueError("LLMTagger needs at least one label")
        self.cfg = cfg
        self.client = client if client is not None else build_llm(cfg.llm)
        self._wrapped = _CountingClient(self.client, lambda: self._bump("llm_calls"))
        self._canonical = {label.upper(): label for label in self.labels}
        self.fallback_label = "NONE" if "NONE" in self.labels else self.labels[-1]
        self.examples = select_examples(self.labels, cfg.few_shot)
        self.system = build_system_prompt(self.labels, self.examples)
        self.model_key = llm_model_key(cfg.llm)
        self._usage = UsageLogger(cfg.llm.usage_log, cfg.llm.price_in_per_mtok, cfg.llm.price_out_per_mtok)
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {"windows": 0, "llm_calls": 0, "fallbacks": 0, "cached_docs": 0}

    # -- bookkeeping -------------------------------------------------------

    def _bump(self, key: str, by: int = 1) -> None:
        with self._lock:
            self.stats[key] += by

    def _doc_cache_path(self, sentences: Sequence[str]) -> Path:
        key = stable_hash({
            "sentences": list(sentences), "labels": self.labels, "model_key": self.model_key,
            "PROMPT_VERSION": PROMPT_VERSION, "window": self.cfg.window,
            "context": self.cfg.context, "few_shot": self.cfg.few_shot,
        })
        return Path(self.cfg.cache_dir) / f"{key}.json"

    def _read_doc_cache(self, path: Path, n: int) -> list[str] | None:
        if not path.exists():
            return None
        try:
            labels = read_json(path)["labels"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not isinstance(labels, list) or len(labels) != n or any(x not in self.labels for x in labels):
            return None
        return list(labels)

    # -- validation ----------------------------------------------------------

    def _parse(self, obj: Any, ids: Sequence[int]) -> dict[int, str]:
        """Check a reply covers ``ids`` exactly once with allowed labels. Raises ValueError."""
        if not isinstance(obj, dict) or not isinstance(obj.get("labels"), list):
            raise ValueError("reply must be an object with a 'labels' list")
        wanted = set(ids)
        seen: dict[int, str] = {}
        for entry in obj["labels"]:
            if not isinstance(entry, dict):
                raise ValueError("each entry of 'labels' must be an object")
            raw_id = entry.get("id")
            if isinstance(raw_id, bool):
                raise ValueError(f"invalid id {raw_id!r}")
            try:
                sid = int(raw_id)
            except (TypeError, ValueError):
                raise ValueError(f"invalid id {raw_id!r}") from None
            if sid not in wanted:
                raise ValueError(f"unexpected id {sid}")
            if sid in seen:
                raise ValueError(f"duplicate id {sid}")
            raw_label = entry.get("label")
            label = self._canonical.get(raw_label.strip().upper()) if isinstance(raw_label, str) else None
            if label is None:
                raise ValueError(f"label {entry.get('label')!r} is not allowed")
            seen[sid] = label
        missing = sorted(wanted - set(seen))
        if missing:
            raise ValueError(f"missing ids: {missing[:10]}")
        return seen

    # -- tagging -------------------------------------------------------------

    def _tag_window(self, sentences: Sequence[str], start: int, end: int,
                    before: Sequence[int], after: Sequence[int]) -> tuple[list[str], bool]:
        ids = list(range(start, end))
        user = _window_prompt(sentences, start, end, before, after, self.labels)
        try:
            obj = complete_json(
                self._wrapped, self.system, user,
                validate=lambda o: self._parse(o, ids),
                max_parse_retries=self.cfg.max_parse_retries, purpose="tag",
            )
        except JSONParseError as err:
            log.warning("tag window [S%d..S%d] failed (%s); using fallback %s",
                        start, end - 1, err, self.fallback_label)
            self._bump("fallbacks")
            return [self.fallback_label] * len(ids), True
        mapping = self._parse(obj, ids)
        return [mapping[i] for i in ids], False

    def tag(self, doc: Document) -> list[str]:
        sentences = doc.sentences
        if sentences is None:
            raise ValueError(f"document {doc.doc_id} has no sentences; run sentence splitting first")
        n = len(sentences)
        if n == 0:
            return []
        cache_path = self._doc_cache_path(sentences)
        cached = self._read_doc_cache(cache_path, n)
        if cached is not None:
            self._bump("cached_docs")
            return cached
        windows = list(_windows(n, self.cfg.window, self.cfg.context))
        self._bump("windows", len(windows))
        workers = max(1, self.cfg.llm.concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._tag_window, sentences, s, e, b, a) for s, e, b, a in windows]
            labels: list[str] = []
            any_fallback = False
            for fut in futures:
                window_labels, fell_back = fut.result()
                labels.extend(window_labels)
                any_fallback |= fell_back
        if not any_fallback:  # never cache fallback labels: a transient failure would be replayed forever
            write_json(cache_path, {"labels": labels})
        return labels

    def tag_many(self, docs: list[Document]) -> dict[str, list[str]]:
        out = {d.doc_id: self.tag(d) for d in tqdm(docs, desc="tag[llm]")}
        total = self._usage.summary()["total"]
        log.info("LLM usage (whole log %s): %d calls, %d cached, %d input tokens, %d output tokens, $%.4f",
                 self.cfg.llm.usage_log, total["calls"], total["cached_calls"],
                 total["input_tokens"], total["output_tokens"], total["cost_usd"])
        log.info("LLM tagger stats: %s", self.stats)
        return out


# -- dry-run estimates (pure: no client, no cache) --------------------------------

def estimate_tagging_cost(docs: Sequence[Document], labels: Sequence[str], cfg: TaggerCfg) -> dict[str, int]:
    """Calls and token estimates for tagging ``docs``, built from the same prompts as LLMTagger.

    Ignores the caches, so it is an upper bound. Documents must have ``sentences`` set.
    """
    system = build_system_prompt(labels, select_examples(labels, cfg.few_shot))
    system_tokens = estimate_tokens(system)
    calls = input_tokens = output_tokens = sentences = 0
    for doc in docs:
        if doc.sentences is None:
            raise ValueError(f"document {doc.doc_id} has no sentences; run sentence splitting first")
        n = len(doc.sentences)
        sentences += n
        for start, end, before, after in _windows(n, cfg.window, cfg.context):
            user = _window_prompt(doc.sentences, start, end, before, after, labels)
            calls += 1
            input_tokens += system_tokens + estimate_tokens(user)
            output_tokens += OUTPUT_TOKENS_PER_SENTENCE * (end - start)
    return {"documents": len(docs), "sentences": sentences, "calls": calls,
            "input_tokens": input_tokens, "output_tokens": output_tokens}


def estimate_rerank_cost(n_queries: int, cfg: RerankCfg) -> dict[str, int | str]:
    """Rough rerank call and token estimate (not the exact prompts; see the estimate-cost docs).

    Pointwise: one call per (query, candidate) of ``top_k`` candidates, input = query + candidate
    of ``token_budget`` words each. Listwise: sliding windows of ``listwise_window`` candidates
    with step ``listwise_step`` over ``top_k``, input = query + window candidates.
    """
    per_text = cfg.token_budget * WORDS_TO_TOKENS
    if cfg.mode == "pointwise":
        calls_per_query = cfg.top_k
        in_per_call = 2 * per_text + PROMPT_OVERHEAD_TOKENS
        out_per_call = RERANK_POINTWISE_OUTPUT_TOKENS
    else:
        w, step = cfg.listwise_window, cfg.listwise_step
        if cfg.top_k <= 0:
            calls_per_query = 0
        elif cfg.top_k <= w:
            calls_per_query = 1
        else:
            calls_per_query = 1 + math.ceil((cfg.top_k - w) / step)
        in_per_call = (1 + w) * per_text + PROMPT_OVERHEAD_TOKENS
        out_per_call = w * RERANK_LISTWISE_OUTPUT_TOKENS_PER_CANDIDATE
    calls = n_queries * calls_per_query
    return {"mode": cfg.mode, "calls": calls, "input_tokens": int(calls * in_per_call),
            "output_tokens": int(calls * out_per_call)}


def usd_cost(input_tokens: int, output_tokens: int, llm: LLMCfg) -> float:
    return (input_tokens * llm.price_in_per_mtok + output_tokens * llm.price_out_per_mtok) / 1_000_000
