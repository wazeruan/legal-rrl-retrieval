"""Pointwise LLM reranking: one call per (query, top-k candidate), graded relevance 0-3."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from rrlir.llm.json_utils import JSONParseError, complete_json
from rrlir.llm.prompt_format import PURPOSE_RERANK_POINTWISE, format_pointwise_prompt
from rrlir.rerank.base import Reranker, first_stage_order, representations, tail_score
from rrlir.rerank.repr import represent
from rrlir.types import Document, Run

log = logging.getLogger(__name__)

MAX_PARSE_RETRIES = 2
MAX_SCORE = 3

SYSTEM_PROMPT = """You are a legal expert judging prior-case relevance for Indian court judgments.
You are given a QUERY case and one CANDIDATE judgment. Decide whether the candidate is a prior case
relevant to the query case, that is, a case the court deciding the query case would likely cite.

Graded scale:
3 = highly relevant: the candidate decides the same legal issue on closely matching facts; a court would certainly cite it.
2 = relevant: the same or a closely related legal issue or statute, with partly similar facts; likely to be cited.
1 = marginally relevant: shares a topic, statute or procedural posture, but would not normally be cited for the issue.
0 = not relevant: a different legal issue and different facts, or only generic boilerplate in common.

Reply with JSON only, exactly in this form: {"score": <integer 0-3>, "reason": "<one short sentence>"}"""


def parse_score(obj: dict) -> int:
    """Validate the ``score`` field: an integer 0-3 (integral floats and digit strings accepted)."""
    value = obj.get("score")
    if isinstance(value, bool):
        raise ValueError("score must be an integer, not a boolean")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if not isinstance(value, int):
        raise ValueError(f"score must be an integer 0-{MAX_SCORE}, got {value!r}")
    if not 0 <= value <= MAX_SCORE:
        raise ValueError(f"score {value} outside 0-{MAX_SCORE}")
    return value


def _validate(obj: dict) -> None:
    parse_score(obj)


class PointwiseReranker(Reranker):
    """Score = LLM grade + 1e-3 * (1 - (rank - 1) / top_k).

    The tie-break term is below 1, so the grade decides; among equal grades the
    first-stage order is kept (rank 1 gets the largest bonus).
    """


    def _grade(self, query_text: str, cand_text: str) -> tuple[int, bool]:
        """(grade, failed). A reply that stays invalid after retries grades 0 and is counted as failed."""
        user = format_pointwise_prompt(query_text, cand_text)
        try:
            obj = complete_json(self.client, SYSTEM_PROMPT, user, validate=_validate,
                                max_parse_retries=MAX_PARSE_RETRIES, purpose=PURPOSE_RERANK_POINTWISE)
        except JSONParseError as e:
            log.warning("pointwise rerank: no valid score, using 0 (%s)", e)
            return 0, True
        return parse_score(obj), False

    def rerank(self, queries: dict[str, Document], run: Run,
               corpus: dict[str, Document]) -> tuple[Run, dict[str, int]]:
        k = self.cfg.top_k
        orders = {q: first_stage_order(run[q]) for q in queries if q in run}
        top = {q: order[:k] for q, order in orders.items()}
        reps = representations((d for ids in top.values() for d in ids), corpus, self.cfg)
        jobs = [(q, d) for q in orders for d in top[q]]
        q_reps = {q: represent(queries[q], self.cfg) for q in orders}

        workers = max(1, self.cfg.llm.concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(tqdm(
                pool.map(lambda job: self._grade(q_reps[job[0]], reps[job[1]]), jobs),
                total=len(jobs), desc="rerank pointwise",
            ))

        grades = {job: res for job, res in zip(jobs, results)}
        final: Run = {}
        failures = 0
        for q, order in orders.items():
            scores: dict[str, float] = {}
            for rank, d in enumerate(order, start=1):
                if rank <= k:
                    grade, failed = grades[(q, d)]
                    failures += int(failed)
                    scores[d] = grade + 1e-3 * (1 - (rank - 1) / k)
                else:
                    scores[d] = tail_score(rank)
            final[q] = scores
        counters = {"n_queries": len(orders), "n_pairs": len(jobs), "parse_failures": failures}
        return final, counters
