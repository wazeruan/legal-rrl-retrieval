"""Offline tests for the rerank stage: representations, both rerankers, and the toy e2e runs."""
from __future__ import annotations

import csv
import json
import threading
from pathlib import Path

import pytest

from rrlir.config import LLMCfg, RerankCfg, load_config
from rrlir.llm.base import LLMClient, LLMResponse
from rrlir.llm.prompt_format import LISTWISE_CANDIDATE_RE, POINTWISE_CANDIDATE_RE
from rrlir.pipeline import run_all
from rrlir.rerank import PointwiseReranker, build_reranker
from rrlir.rerank.listwise import ListwiseReranker, repair_permutation
from rrlir.rerank.repr import TAG_NAMES, allocate_budget, raw_repr, role_repr, role_tag
from rrlir.types import Document

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


# ----------------------------------------------------------------- helpers

class FakeClient(LLMClient):
    """Replies with ``reply(user_prompt)``; counts calls. Thread-safe."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, system, user, *, max_tokens=None, temperature=None, purpose="", **_):
        with self._lock:
            self.calls += 1
        return LLMResponse(text=self.reply(user), model="fake")


def _pointwise_cfg(top_k=3, **kw) -> RerankCfg:
    return RerankCfg(enabled=True, mode="pointwise", top_k=top_k, representation="raw",
                     token_budget=50, llm=LLMCfg(concurrency=2), **kw)


def _listwise_cfg(top_k=6, window=4, step=2, **kw) -> RerankCfg:
    return RerankCfg(enabled=True, mode="listwise", top_k=top_k, representation="raw",
                     token_budget=50, listwise_window=window, listwise_step=step,
                     llm=LLMCfg(concurrency=2), **kw)


def _docs(*ids: str) -> dict[str, Document]:
    return {d: Document(doc_id=d, text=f"doc {d}") for d in ids}


def _ranked_ids(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda d: (-scores[d], d))


# ----------------------------------------------------------------- representations

def test_allocate_budget_hand_example():
    # equal share 4: the first role needs 2 and is satisfied; its surplus 2 is shared by the others: 5, 5
    assert allocate_budget([2, 10, 10], 12) == [2, 5, 5]


def test_allocate_budget_leftover_goes_in_role_order():
    # share 3 each, remainder 1 goes to the first role
    assert allocate_budget([10, 10, 10], 10) == [4, 3, 3]


def test_allocate_budget_never_exceeds_need_or_budget():
    for budget in range(0, 30):
        for needs in ([1], [2, 9], [3, 1, 7, 20], [5, 5, 5, 5], [0, 4]):
            alloc = allocate_budget(needs, budget)
            assert sum(alloc) <= budget
            assert all(0 <= a <= n for a, n in zip(alloc, needs))


def test_allocate_budget_all_fit_gives_needs():
    assert allocate_budget([2, 3], 100) == [2, 3]


def test_role_repr_hand_example_and_budget():
    # FAC has 1 text token (need 2), ISSUE and RATIO have 9 each (need 10 each); budget 12 -> 2, 5, 5
    sentences = ["f1", "i1 i2 i3 i4 i5 i6 i7 i8 i9", "r1 r2 r3 r4 r5 r6 r7 r8 r9"]
    roles = ["FAC", "ISSUE", "RATIO"]
    text = role_repr(sentences, roles, ["FAC", "ISSUE", "RATIO"], 12)
    assert text == "[FACTS] f1\n[ISSUE] i1 i2 i3 i4\n[RATIO] r1 r2 r3 r4"
    assert len(text.split()) == 12


@pytest.mark.parametrize("budget", [0, 1, 3, 7, 20, 200])
def test_role_repr_never_exceeds_budget(budget):
    sentences = [f"s{i} " + " ".join(f"w{j}" for j in range(i % 5 + 2)) for i in range(12)]
    roles = ["FAC", "ANALYSIS", "FAC", "RATIO", "NONE", "ISSUE", "RATIO", "STA", "FAC", "PREAMBLE", "RPC", "ANALYSIS"]
    order = ["FAC", "ISSUE", "RATIO", "ANALYSIS", "STA", "RPC"]
    text = role_repr(sentences, roles, order, budget)
    assert len(text.split()) <= budget


def test_role_repr_tags_and_document_order_and_excluded_roles():
    sentences = ["a", "b", "c", "d"]
    roles = ["FAC", "NONE", "FAC", "RPC"]
    text = role_repr(sentences, roles, ["FAC", "RPC"], 100)
    assert text == "[FACTS] a c\n[RULING] d"  # NONE is not in role_order, so it is dropped


def test_role_repr_falls_back_to_raw_when_no_role_in_order():
    sentences = ["one two", "three four five"]
    text = role_repr(sentences, ["NONE", "PREAMBLE"], ["FAC", "ISSUE"], 3)
    assert text == "one two three"


def test_tag_names_cover_every_label_and_unknown_labels_pass_through():
    expected = {
        "FAC": "FACTS", "ISSUE": "ISSUE", "RATIO": "RATIO", "ANALYSIS": "ANALYSIS", "STA": "STATUTE",
        "PRE_RELIED": "PRECEDENT_RELIED", "PRE_NOT_RELIED": "PRECEDENT_NOT_RELIED", "RPC": "RULING",
        "RLC": "LOWER_COURT_RULING", "ARG_PETITIONER": "PETITIONER_ARGUMENT",
        "ARG_RESPONDENT": "RESPONDENT_ARGUMENT", "PREAMBLE": "PREAMBLE", "NONE": "OTHER",
    }
    assert TAG_NAMES == expected
    assert role_tag("FAC") == "FACTS"
    assert role_tag("XYZ") == "XYZ"


def test_raw_repr_truncates_and_joins_sentences_when_text_absent():
    doc = Document(doc_id="d", text="a b c d e")
    assert raw_repr(doc, 3) == "a b c"
    assert raw_repr(doc, 0) == ""
    assert raw_repr(doc, 100) == "a b c d e"
    no_text = Document(doc_id="d", text="", sentences=["x y.", "z w"])
    assert raw_repr(no_text, 3) == "x y. z"


# ----------------------------------------------------------------- pointwise

def test_pointwise_orders_by_grade_then_first_stage_and_keeps_tail_below():
    # first stage A>B>C>D>E with top_k=3: C gets grade 3, A and B grade 2 (tie keeps A first), D/E are beyond top_k
    grades = {"doc A": 2, "doc B": 2, "doc C": 3}

    def reply(user):
        cand = POINTWISE_CANDIDATE_RE.search(user).group(1)
        return json.dumps({"score": grades.get(cand, 0), "reason": "fake"})

    client = FakeClient(reply)
    run = {"q": {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6, "E": 0.5}}
    final, counters = PointwiseReranker(client, _pointwise_cfg(3)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs("A", "B", "C", "D", "E"))
    assert _ranked_ids(final["q"]) == ["C", "A", "B", "D", "E"]
    assert final["q"]["A"] == pytest.approx(2.001)
    assert final["q"]["B"] == pytest.approx(2.000667, abs=1e-6)
    assert final["q"]["C"] == pytest.approx(3.000333, abs=1e-6)
    assert final["q"]["D"] < final["q"]["B"] and final["q"]["E"] < final["q"]["D"]
    assert client.calls == 3  # only the top_k candidates are scored
    assert counters == {"n_queries": 1, "n_pairs": 3, "parse_failures": 0}


def test_pointwise_all_equal_grades_keep_first_stage_order():
    client = FakeClient(lambda user: json.dumps({"score": 1, "reason": ""}))
    run = {"q": {"A": 0.9, "B": 0.8, "C": 0.7}}
    final, _ = PointwiseReranker(client, _pointwise_cfg(3)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs("A", "B", "C"))
    assert _ranked_ids(final["q"]) == ["A", "B", "C"]


def test_pointwise_parse_failure_grades_zero_and_is_counted():
    def reply(user):
        cand = POINTWISE_CANDIDATE_RE.search(user).group(1)
        return "not json at all" if cand == "doc B" else json.dumps({"score": 2, "reason": ""})

    client = FakeClient(reply)
    run = {"q": {"A": 0.9, "B": 0.8, "C": 0.7}}
    final, counters = PointwiseReranker(client, _pointwise_cfg(3)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs("A", "B", "C"))
    assert counters["parse_failures"] == 1
    assert client.calls == 2 + 3  # B is retried max_parse_retries (2) times after its first reply
    assert final["q"]["B"] == pytest.approx(1e-3 * (1 - 1 / 3))
    assert _ranked_ids(final["q"]) == ["A", "C", "B"]


def test_pointwise_rejects_out_of_range_score_as_parse_failure():
    client = FakeClient(lambda user: json.dumps({"score": 9, "reason": ""}))
    run = {"q": {"A": 0.9}}
    _, counters = PointwiseReranker(client, _pointwise_cfg(3)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs("A"))
    assert counters["parse_failures"] == 1


# ----------------------------------------------------------------- listwise

def test_listwise_sliding_window_reversed_model_six_docs_window_four_step_two():
    # windows: positions 2..5 [C D E F] -> [F E D C]; then 0..3 [A B F E] -> [E F B A]
    # final order E F B A D C; scores are top_k - position
    def reply(user):
        ids = [cid for cid, _ in LISTWISE_CANDIDATE_RE.findall(user)]
        return json.dumps({"ranking": list(reversed(ids))})

    client = FakeClient(reply)
    run = {"q": {"A": 6, "B": 5, "C": 4, "D": 3, "E": 2, "F": 1}}
    final, counters = ListwiseReranker(client, _listwise_cfg(6, 4, 2)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs(*"ABCDEF"))
    assert _ranked_ids(final["q"]) == ["E", "F", "B", "A", "D", "C"]
    assert final["q"] == {"E": 6.0, "F": 5.0, "B": 4.0, "A": 3.0, "D": 2.0, "C": 1.0}
    assert counters == {"n_queries": 1, "n_windows": 2, "parse_failures": 0}


def test_listwise_window_covers_tail_when_step_leaves_no_gap():
    # 5 docs, window 4, step 3: windows [1:5] then [0:4]
    seen = []

    def reply(user):
        ids = [cid for cid, _ in LISTWISE_CANDIDATE_RE.findall(user)]
        seen.append(len(ids))
        return json.dumps({"ranking": ids})

    client = FakeClient(reply)
    run = {"q": {d: float(10 - i) for i, d in enumerate("ABCDE")}}
    final, counters = ListwiseReranker(client, _listwise_cfg(5, 4, 3)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs(*"ABCDE"))
    assert seen == [4, 4]
    assert counters["n_windows"] == 2
    assert _ranked_ids(final["q"]) == list("ABCDE")


def test_listwise_candidates_beyond_top_k_keep_order_below():
    def reply(user):
        ids = [cid for cid, _ in LISTWISE_CANDIDATE_RE.findall(user)]
        return json.dumps({"ranking": list(reversed(ids))})

    run = {"q": {d: float(10 - i) for i, d in enumerate("ABCDE")}}
    final, _ = ListwiseReranker(FakeClient(reply), _listwise_cfg(3, 3, 1)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs(*"ABCDE"))
    assert _ranked_ids(final["q"]) == ["C", "B", "A", "D", "E"]


def test_listwise_identity_model_keeps_order():
    def reply(user):
        ids = [cid for cid, _ in LISTWISE_CANDIDATE_RE.findall(user)]
        return json.dumps({"ranking": ids})

    run = {"q": {d: float(10 - i) for i, d in enumerate("ABCDEF")}}
    final, _ = ListwiseReranker(FakeClient(reply), _listwise_cfg(6, 4, 2)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs(*"ABCDEF"))
    assert _ranked_ids(final["q"]) == list("ABCDEF")


def test_listwise_unparseable_reply_keeps_window_order_and_is_counted():
    run = {"q": {d: float(10 - i) for i, d in enumerate("ABCDEF")}}
    client = FakeClient(lambda user: "I cannot rank these, sorry")
    final, counters = ListwiseReranker(client, _listwise_cfg(6, 4, 2)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs(*"ABCDEF"))
    assert _ranked_ids(final["q"]) == list("ABCDEF")
    assert counters["parse_failures"] == counters["n_windows"] == 2


def test_listwise_missing_ranking_list_is_a_parse_failure():
    run = {"q": {d: float(10 - i) for i, d in enumerate("ABCD")}}
    client = FakeClient(lambda user: json.dumps({"ranking": "3 1 2 4"}))
    _, counters = ListwiseReranker(client, _listwise_cfg(4, 4, 2)).rerank(
        {"q": Document(doc_id="q", text="query")}, run, _docs(*"ABCD"))
    assert counters["parse_failures"] == 1


@pytest.mark.parametrize(
    "ranking, n, expected",
    [
        ([3, 1], 4, [2, 0, 1, 3]),            # missing 2 and 4 appended in ascending order
        ([2, 2, 9, "1", 0], 3, [1, 0, 2]),     # duplicate, unknown and zero ids ignored; missing 3 appended
        (["[3]", " 2 "], 3, [2, 1, 0]),        # string ids are accepted
        ([], 3, [0, 1, 2]),                    # empty ranking keeps the previous order
        ([1, 2, 3], 3, [0, 1, 2]),             # identity
    ],
)
def test_repair_permutation(ranking, n, expected):
    assert repair_permutation(ranking, n) == expected


def test_listwise_rejects_bad_window_and_step():
    with pytest.raises(ValueError):
        ListwiseReranker(FakeClient(lambda u: "{}"), _listwise_cfg(4, 1, 1))
    with pytest.raises(ValueError):
        ListwiseReranker(FakeClient(lambda u: "{}"), _listwise_cfg(4, 3, 4))


def test_build_reranker_dispatches_on_mode():
    client = FakeClient(lambda u: "{}")
    assert isinstance(build_reranker(_pointwise_cfg(), client), PointwiseReranker)
    assert isinstance(build_reranker(_listwise_cfg(), client), ListwiseReranker)


# ----------------------------------------------------------------- end to end

def _e2e_overrides(tmp_path: Path) -> dict:
    return {
        "results_dir": str(tmp_path / "results"),
        "embedding": {"cache_dir": str(tmp_path / "emb_cache")},
        "rerank": {"llm": {"cache_dir": str(tmp_path / "llm_cache"),
                           "usage_log": str(tmp_path / "usage.jsonl")}},
    }


@pytest.mark.parametrize("name", [
    "toy_rerank_pointwise_raw", "toy_rerank_pointwise_roles", "toy_rerank_listwise_roles",
])
def test_toy_rerank_config_runs_and_second_run_is_cached(tmp_path: Path, name: str) -> None:
    overrides = {**_e2e_overrides(tmp_path), "output_dir": str(tmp_path / name)}
    cfg = load_config(CONFIG_DIR / f"{name}.yaml", overrides)
    out = cfg.out

    run_all(cfg)
    assert (out / "run_first_stage.trec").exists()
    assert (out / "run_final.trec").exists()
    stats1 = json.loads((out / "rerank_stats.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    assert stats1["calls"] > 0
    assert stats1["cached_calls"] == 0
    assert stats1["parse_failures"] == 0
    for value in metrics["means"].values():
        assert 0.0 <= value <= 1.0
    assert metrics["rerank"].startswith(("pointwise/", "listwise/"))
    assert 0.0 <= metrics["first_stage"]["map"] <= 1.0

    run_all(cfg)  # identical calls are served from the cache
    stats2 = json.loads((out / "rerank_stats.json").read_text())
    assert stats2["calls"] == stats1["calls"]
    assert stats2["cached_calls"] == stats2["calls"]
    assert stats2["cost_usd"] == 0.0

    with open(tmp_path / "results" / "results.csv", newline="", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["config"] == name)
    assert row["rerank"] == metrics["rerank"]
    assert float(row["map_first_stage"]) == pytest.approx(metrics["first_stage"]["map"], abs=1e-4)


def test_rerank_off_copies_first_stage_and_has_no_first_stage_column(tmp_path: Path) -> None:
    overrides = {**_e2e_overrides(tmp_path), "output_dir": str(tmp_path / "off"), "name": "toy_rerank_off"}
    cfg = load_config(CONFIG_DIR / "toy_ours1_role_aware.yaml", overrides)
    run_all(cfg)
    assert (cfg.out / "run_final.trec").read_text() == (cfg.out / "run_first_stage.trec").read_text()
    assert json.loads((cfg.out / "metrics.json").read_text())["rerank"] == "off"
