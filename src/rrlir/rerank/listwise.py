"""Listwise LLM reranking with a RankGPT-style sliding window.

The top-k list is reordered from the bottom up: a window of ``listwise_window`` candidates
is ranked, then the window moves up by ``listwise_step`` until it reaches the top. Each
window's candidates are numbered 1..w in their current order, so the model sees the
ordering it is correcting. The last window is always the top ``w`` positions.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from rrlir.config import RerankCfg
from rrlir.llm.base import LLMClient
from rrlir.llm.json_utils import JSONParseError, complete_json
from rrlir.llm.prompt_format import PURPOSE_RERANK_LISTWISE, format_listwise_prompt
from rrlir.rerank.base import Reranker, first_stage_order, representations, tail_score
from rrlir.rerank.repr import represent
from rrlir.types import Document, Run

log = logging.getLogger(__name__)

MAX_PARSE_RETRIES = 2

SYSTEM_PROMPT = """You are a legal expert ranking prior cases for Indian court judgments.
You are given a QUERY case and several CANDIDATE judgments, each with a numeric id.
Rank the candidates from the one most likely to be cited by the query case to the least likely.
Use every id exactly once.

Reply with JSON only, exactly in this form: {"ranking": [<ids, best first>]}"""


def _norm_id(value: object) -> int | None:
    """Candidate id from a reply item (int, or string such as "3" or "[3]"); None if not an id."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        s = value.strip().strip("[]\"' ").strip()
        if s.isdigit():
            return int(s)
    return None


def repair_permutation(ranking: list, n: int) -> list[int]:
    """Turn a model's ranking of ids 1..n into a permutation of 0-based indices.

    Valid unique ids keep the order given. Unknown and duplicate ids are ignored. Ids the
    model left out are appended in their previous order (ascending id).
    """
    seen: list[int] = []
    for item in ranking:
        cid = _norm_id(item)
        if cid is not None and 1 <= cid <= n and cid not in seen:
            seen.append(cid)
    missing = [i for i in range(1, n + 1) if i not in seen]
    if missing:
        log.debug("listwise rerank: %d id(s) missing from reply, appended in previous order", len(missing))
    return [i - 1 for i in seen + missing]


def _validate(obj: dict) -> None:
    if not isinstance(obj.get("ranking"), list):
        raise ValueError('reply must contain a "ranking" list')


class ListwiseReranker(Reranker):
    """Final score from the final position p (0-based) in the top-k list: ``n - p`` with n = number of reranked candidates (min(top_k, run length)).

    Candidates beyond top_k keep their first-stage order below all reranked ones.
    """

    def __init__(self, client: LLMClient, cfg: RerankCfg):
        super().__init__(client, cfg)
        if cfg.listwise_window < 2:
            raise ValueError("listwise_window must be >= 2")
        if not 1 <= cfg.listwise_step <= cfg.listwise_window:
            raise ValueError("listwise_step must be between 1 and listwise_window")

    def _rank_window(self, query_text: str, ids: list[str], reps: dict[str, str]) -> tuple[list[str], bool]:
        """Reordered ids for one window, and whether the model reply had to be replaced by the previous order."""
        candidates = [(str(i), reps[d]) for i, d in enumerate(ids, start=1)]
        user = format_listwise_prompt(query_text, candidates)
        try:
            obj = complete_json(self.client, SYSTEM_PROMPT, user, validate=_validate,
                                max_parse_retries=MAX_PARSE_RETRIES, purpose=PURPOSE_RERANK_LISTWISE)
        except JSONParseError as e:
            log.warning("listwise rerank: no valid ranking for a window of %d, keeping its order (%s)", len(ids), e)
            return list(ids), True
        return [ids[i] for i in repair_permutation(obj["ranking"], len(ids))], False

    def _rerank_top(self, query_text: str, ids: list[str], reps: dict[str, str]) -> tuple[list[str], int, int]:
        """Sliding-window pass over ``ids``. Returns (new order, windows, failed windows)."""
        ordered = list(ids)
        w = min(self.cfg.listwise_window, len(ordered))
        step = self.cfg.listwise_step
        end = len(ordered)
        windows = failures = 0
        while True:
            start = max(0, end - w)
            new, failed = self._rank_window(query_text, ordered[start:end], reps)
            ordered[start:end] = new
            windows += 1
            failures += int(failed)
            if start == 0:
                break
            end = max(w, end - step)
        return ordered, windows, failures

    def rerank(self, queries: dict[str, Document], run: Run,
               corpus: dict[str, Document]) -> tuple[Run, dict[str, int]]:
        k = self.cfg.top_k
        orders = {q: first_stage_order(run[q]) for q in queries if q in run}
        top = {q: order[:k] for q, order in orders.items()}
        reps = representations((d for ids in top.values() for d in ids), corpus, self.cfg)
        q_reps = {q: represent(queries[q], self.cfg) for q in orders}

        def work(q: str) -> tuple[list[str], int, int]:
            if len(top[q]) < 2:
                return list(top[q]), 0, 0
            return self._rerank_top(q_reps[q], top[q], reps)

        workers = max(1, self.cfg.llm.concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(tqdm(pool.map(work, list(orders)), total=len(orders), desc="rerank listwise"))

        final: Run = {}
        windows = failures = 0
        for q, (ordered, n_win, n_fail) in zip(orders, results):
            windows += n_win
            failures += n_fail
            scores: dict[str, float] = {}
            for p, d in enumerate(ordered):
                scores[d] = float(len(ordered) - p)
            for rank, d in enumerate(orders[q], start=1):
                if rank > k:
                    scores[d] = tail_score(rank)
            final[q] = scores
        counters = {"n_queries": len(orders), "n_windows": windows, "parse_failures": failures}
        return final, counters
