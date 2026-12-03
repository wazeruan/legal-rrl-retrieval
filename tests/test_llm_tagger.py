"""Offline tests for the LLM rhetorical-role tagger. Every client is a MockLLM or a fake; no network."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from typer.testing import CliRunner

from rrlir.cli import app
from rrlir.config import DEFAULT_LABELS, DatasetCfg, LLMCfg, RerankCfg, TaggerCfg, load_config
from rrlir.data.base import load_dataset
from rrlir.llm import LLMClient, LLMResponse, MockLLM
from rrlir.pipeline import run_all
from rrlir.preprocess.sentences import prepare_document
from rrlir.tagging import build_tagger
from rrlir.tagging.llm_tagger import (
    LLMTagger,
    build_system_prompt,
    estimate_rerank_cost,
    estimate_tagging_cost,
)
from rrlir.types import Document

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
LABELS = ["PREAMBLE", "FAC", "ISSUE", "RPC", "NONE"]
TAG_ID_RE = re.compile(r"^\[S(\d+)\] ", re.M)
CONTEXT_ID_RE = re.compile(r"^\[C\] Sentence (\d+) ", re.M)


def _doc(n: int, doc_id: str = "d1") -> Document:
    sentences = [f"Sentence {i:02d} of the judgment is recorded here." for i in range(n)]
    return Document(doc_id=doc_id, text=" ".join(sentences), sentences=sentences)


def _cfg(tmp_path: Path, **tagger_kw) -> TaggerCfg:
    base = dict(
        window=8, context=2, few_shot=0,
        cache_dir=str(tmp_path / "tags"),
        llm=LLMCfg(provider="mock", cache_dir=str(tmp_path / "llm"),
                   usage_log=str(tmp_path / "usage.jsonl")),
    )
    base.update(tagger_kw)
    return TaggerCfg(**base)


class RecordingClient(LLMClient):
    """Wraps another client and records every user prompt it receives."""

    def __init__(self, inner: LLMClient):
        self.inner = inner
        self.users: list[str] = []

    def complete(self, system, user, *, max_tokens=None, temperature=None, purpose="", **_):
        self.users.append(user)
        return self.inner.complete(system, user, max_tokens=max_tokens, temperature=temperature, purpose=purpose)


class GarbageClient(LLMClient):
    def __init__(self):
        self.calls = 0

    def complete(self, system, user, *, max_tokens=None, temperature=None, purpose="", **_):
        self.calls += 1
        return LLMResponse(text="I am not able to produce JSON today.")


class DropLastOnceClient(LLMClient):
    """First reply omits the last target id; later replies are complete."""

    def __init__(self):
        self.inner = MockLLM()
        self.calls = 0

    def complete(self, system, user, *, max_tokens=None, temperature=None, purpose="", **_):
        self.calls += 1
        resp = self.inner.complete(system, user, purpose=purpose)
        if self.calls == 1:
            obj = json.loads(resp.text)
            obj["labels"] = obj["labels"][:-1]
            return LLMResponse(text=json.dumps(obj))
        return resp


class CustomLabelClient(LLMClient):
    """Valid replies for LABELS FACT, LAW, NONE: alternate by sentence id."""

    def complete(self, system, user, *, max_tokens=None, temperature=None, purpose="", **_):
        ids = [int(i) for i in TAG_ID_RE.findall(user)]
        out = [{"id": i, "label": "FACT" if i % 2 == 0 else "LAW"} for i in ids]
        return LLMResponse(text=json.dumps({"labels": out}))


# --- windowing and prompts ----------------------------------------------------

def test_windowing_three_calls_with_edge_context(tmp_path):
    client = RecordingClient(MockLLM())
    tagger = LLMTagger(LABELS, _cfg(tmp_path), client=client)
    labels = tagger.tag(_doc(20))
    assert len(labels) == 20
    assert len(client.users) == 3

    expected_targets = [range(0, 8), range(8, 16), range(16, 20)]
    expected_before = [[], [6, 7], [14, 15]]
    expected_after = [[8, 9], [16, 17], []]
    for user, targets, before, after in zip(client.users, expected_targets, expected_before, expected_after):
        assert [int(i) for i in TAG_ID_RE.findall(user)] == list(targets)
        head, _, tail = user.partition("Target sentences:")
        assert [int(i) for i in CONTEXT_ID_RE.findall(head)] == before
        ctx_after = tail.partition("Context after (do not label):")[2]
        assert [int(i) for i in CONTEXT_ID_RE.findall(ctx_after)] == after
        # context lines are never target lines
        assert "[S" not in head and "[S" not in ctx_after  # context blocks hold no target lines


def test_system_prompt_lists_labels_and_schema(tmp_path):
    tagger = LLMTagger(LABELS, _cfg(tmp_path, few_shot=3), client=MockLLM())
    system = tagger.system
    assert "{\"labels\": [{\"id\": <integer>, \"label\": \"<LABEL>\"}]}" in system
    assert "FAC: Facts of the case" in system
    assert "never be labelled" in system
    assert "Examples (sentence -> role):" in system


def test_few_shot_uses_only_active_labels():
    from rrlir.tagging.examples import EXAMPLES, select_examples

    assert select_examples(LABELS, 0) == []
    picked = select_examples(["FACT", "LAW", "NONE"], 4)
    assert picked and all(label in {"FACT", "LAW", "NONE"} for _, label in picked)
    assert len(select_examples(LABELS, 4)) == 4
    assert {lab for _, lab in EXAMPLES} >= set(DEFAULT_LABELS)


# --- output contract -------------------------------------------------------------

def test_output_length_labels_and_determinism(tmp_path):
    doc = _doc(20)
    first = LLMTagger(LABELS, _cfg(tmp_path / "a"), client=MockLLM()).tag(doc)
    second = LLMTagger(LABELS, _cfg(tmp_path / "b"), client=MockLLM()).tag(doc)
    assert len(first) == len(doc.sentences)
    assert set(first) <= set(LABELS)
    assert first == second


def test_document_cache_makes_zero_client_calls(tmp_path):
    cfg = _cfg(tmp_path)
    doc = _doc(20)
    LLMTagger(LABELS, cfg, client=MockLLM()).tag(doc)

    counting = RecordingClient(MockLLM())
    tagger = LLMTagger(LABELS, cfg, client=counting)
    again = tagger.tag(doc)
    assert counting.users == []
    assert tagger.stats["cached_docs"] == 1
    assert tagger.stats["llm_calls"] == 0
    assert len(again) == 20


# --- retries, fallbacks, validation ----------------------------------------------

def test_parse_retry_recovers_from_one_failure(tmp_path):
    tagger = LLMTagger(LABELS, _cfg(tmp_path), client=MockLLM(fail_first_n=1))
    labels = tagger.tag(_doc(20))
    assert set(labels) <= set(LABELS)
    assert tagger.stats["fallbacks"] == 0
    assert tagger.stats["llm_calls"] == 4  # 3 windows, one retried


def test_garbage_client_falls_back_per_window(tmp_path):
    client = GarbageClient()
    cfg = _cfg(tmp_path, max_parse_retries=2)
    tagger = LLMTagger(LABELS, cfg, client=client)
    labels = tagger.tag(_doc(20))
    assert labels == ["NONE"] * 20
    assert tagger.stats["windows"] == 3
    assert tagger.stats["fallbacks"] == 3
    assert client.calls == 3 * (cfg.max_parse_retries + 1)


def test_missing_id_triggers_retry(tmp_path):
    client = DropLastOnceClient()
    tagger = LLMTagger(LABELS, _cfg(tmp_path), client=client)
    labels = tagger.tag(_doc(5))
    assert len(labels) == 5 and set(labels) <= set(LABELS)
    assert client.calls == 2  # one window: incomplete reply, then complete reply
    assert tagger.stats["fallbacks"] == 0


def test_custom_label_set_end_to_end(tmp_path):
    custom = ["FACT", "LAW", "NONE"]
    tagger = LLMTagger(custom, _cfg(tmp_path), client=CustomLabelClient())
    labels = tagger.tag(_doc(12))
    assert labels == ["FACT" if i % 2 == 0 else "LAW" for i in range(12)]
    assert "- FACT\n" in tagger.system  # no description known: listed by name only
    assert "- NONE: Anything else" in tagger.system


def test_build_tagger_llm_backend(tmp_path):
    from rrlir.config import Config

    cfg = Config(name="x", output_dir=str(tmp_path / "out"), tagger={"backend": "llm",
                 "cache_dir": str(tmp_path / "tags"), "llm": {"provider": "mock",
                 "cache_dir": str(tmp_path / "llm"), "usage_log": str(tmp_path / "u.jsonl")}})
    assert isinstance(build_tagger(cfg), LLMTagger)


# --- cost estimates -----------------------------------------------------------------

def test_estimate_tagging_cost_on_toy_dataset():
    ds = load_dataset(DatasetCfg(name="toy"))
    docs = [*ds.corpus.values(), *ds.queries.values()]
    for doc in docs:
        prepare_document(doc)
    tcfg = TaggerCfg(window=8, context=2, few_shot=4)
    est = estimate_tagging_cost(docs, LABELS, tcfg)
    expected_calls = sum(math.ceil(len(d.sentences) / 8) for d in docs)
    total_sentences = sum(len(d.sentences) for d in docs)
    assert est["calls"] == expected_calls
    assert est["sentences"] == total_sentences
    assert est["output_tokens"] == 12 * total_sentences
    assert est["input_tokens"] > est["calls"] * 100


def test_estimate_rerank_cost_pointwise_and_listwise():
    pw = estimate_rerank_cost(10, RerankCfg(enabled=True, mode="pointwise", top_k=50, token_budget=768))
    assert pw["calls"] == 500
    per_call = 2 * 768 * 1.3 + 300
    assert abs(pw["input_tokens"] - int(500 * per_call)) <= 1
    lw = estimate_rerank_cost(10, RerankCfg(enabled=True, mode="listwise", top_k=50,
                                            listwise_window=10, listwise_step=5))
    assert lw["calls"] == 10 * (1 + math.ceil(40 / 5))  # 9 windows per query


# --- wiring and end to end ----------------------------------------------------------

def test_cli_estimate_cost_is_dry_run(tmp_path):
    result = CliRunner().invoke(app, [
        "estimate-cost", str(CONFIG_DIR / "toy_llmtag_mock_ours1.yaml"),
        "--set", f"tagger.llm.usage_log={tmp_path / 'u.jsonl'}",
        "--set", f"tagger.llm.cache_dir={tmp_path / 'llm'}",
    ])
    assert result.exit_code == 0, result.output
    assert "tagging:" in result.output and "total:" in result.output
    assert not (tmp_path / "u.jsonl").exists()  # no LLM call was made


def test_e2e_mock_llm_tagger_pipeline(tmp_path):
    cfg = load_config(CONFIG_DIR / "toy_llmtag_mock_ours1.yaml", {
        "output_dir": str(tmp_path / "out"),
        "results_dir": str(tmp_path / "res"),
        "embedding": {"cache_dir": str(tmp_path / "emb")},
        "tagger": {"cache_dir": str(tmp_path / "tags"),
                   "llm": {"cache_dir": str(tmp_path / "llm"), "usage_log": str(tmp_path / "usage.jsonl")}},
    })
    run_all(cfg)
    tags = json.loads((tmp_path / "out" / "tags.json").read_text())
    assert tags and all(set(v) <= set(cfg.labels) for v in tags.values())
    rrl = json.loads((tmp_path / "out" / "rrl.json").read_text())
    assert 0.0 <= rrl["macro_f1"] <= 1.0
    assert isinstance(rrl["macro_f1"], float)


# --- regression tests for verifier findings ---------------------------------

def test_null_label_is_rejected_not_mapped_to_none(tmp_path):
    import pytest

    from rrlir.tagging.llm_tagger import LLMTagger as _T

    tagger = _T(["FAC", "NONE"], _regression_cfg(tmp_path))
    with pytest.raises(ValueError):
        tagger._parse({"labels": [{"id": 0, "label": None}]}, [0])


def test_fallback_labels_are_not_cached(tmp_path):
    from rrlir.llm.base import LLMClient, LLMResponse
    from rrlir.tagging.llm_tagger import LLMTagger as _T
    from rrlir.types import Document as _D

    class Garbage(LLMClient):
        calls = 0

        def complete(self, system, user, **kw):
            Garbage.calls += 1
            return LLMResponse(text="not json")

    cfg = _regression_cfg(tmp_path)
    doc = _D("d", "x", sentences=["The facts are these.", "The appeal is dismissed."])
    _T(["FAC", "NONE"], cfg, client=Garbage()).tag(doc)
    first = Garbage.calls
    _T(["FAC", "NONE"], cfg, client=Garbage()).tag(doc)
    assert Garbage.calls == 2 * first  # second run calls the LLM again


def test_temperature_changes_cache_namespace():
    from rrlir.config import LLMCfg
    from rrlir.llm import llm_model_key

    assert llm_model_key(LLMCfg(temperature=0.0)) != llm_model_key(LLMCfg(temperature=0.7))


def test_bypass_cache_reaches_cache_through_logging_wrapper(tmp_path):
    from rrlir.config import LLMCfg
    from rrlir.llm import build_llm
    from rrlir.llm.json_utils import accepts_kw

    client = build_llm(LLMCfg(cache_dir=str(tmp_path / "c"), usage_log=str(tmp_path / "u.jsonl")))
    assert accepts_kw(client.complete, "bypass_cache")


def _regression_cfg(tmp_path):
    from rrlir.config import LLMCfg, TaggerCfg

    return TaggerCfg(backend="llm", window=4, context=1, max_parse_retries=1,
                     cache_dir=str(tmp_path / "tags"),
                     llm=LLMCfg(cache_dir=str(tmp_path / "llm"), usage_log=str(tmp_path / "u.jsonl")))
