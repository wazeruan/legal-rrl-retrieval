"""Offline tests for the LLM layer. No network calls are made."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import openai
from rrlir.config import LLMCfg
from rrlir.llm import (
    AnthropicClient,
    CachedLLM,
    JSONParseError,
    LoggedLLM,
    MockLLM,
    OpenAICompatClient,
    UsageLogger,
    build_llm,
    complete_json,
    estimate_tokens,
    extract_json,
)
from rrlir.llm.base import LLMResponse
from rrlir.llm.mock import heuristic_label
from rrlir.llm.prompt_format import (
    format_listwise_prompt,
    format_pointwise_prompt,
    format_tag_prompt,
)

LABELS = ["PREAMBLE", "FAC", "ISSUE", "RPC", "NONE"]
SENTENCES = [
    (0, "IN THE SUPREME COURT OF INDIA"),
    (1, "The complainant alleged that the incident happened on the night of the fire."),
    (2, "Whether the appeal deserves to be allowed is the issue here."),
    (3, "The appeal is dismissed."),
    (4, "Some random noise line about nothing in particular."),
]


def _tag_prompt(labels=LABELS):
    return format_tag_prompt(SENTENCES, ["Earlier context."], labels)


# --- mock -------------------------------------------------------------------

def test_mock_tag_covers_every_id_and_only_allowed_labels():
    resp = MockLLM().complete("sys", _tag_prompt(), purpose="tag")
    labels = json.loads(resp.text)["labels"]
    assert [x["id"] for x in labels] == [i for i, _ in SENTENCES]
    assert all(x["label"] in LABELS for x in labels)
    by_id = {x["id"]: x["label"] for x in labels}
    assert by_id[0] == "PREAMBLE"
    assert by_id[1] == "FAC"
    assert by_id[2] == "ISSUE"
    assert by_id[3] == "RPC"


def test_mock_tag_fallback_when_label_not_allowed():
    allowed = ["FAC", "NONE"]
    resp = MockLLM().complete("sys", _tag_prompt(allowed), purpose="tag")
    labels = json.loads(resp.text)["labels"]
    assert {x["label"] for x in labels} <= set(allowed)
    # PREAMBLE is not allowed, so it falls back to NONE
    assert labels[0]["label"] == "NONE"


def test_mock_tag_fallback_to_last_label_without_none():
    allowed = ["FAC", "RPC"]
    labels = json.loads(MockLLM().complete("s", _tag_prompt(allowed), purpose="tag").text)["labels"]
    assert {x["label"] for x in labels} <= set(allowed)
    assert labels[-1]["label"] == "RPC"  # sentence 4 is NONE-like -> last allowed label


def test_heuristic_examples():
    assert heuristic_label("The petitioner submitted that the rule applies.") == "ARG_PETITIONER"
    assert heuristic_label("The State argued the contrary.") == "ARG_RESPONDENT"
    assert heuristic_label("Section 302 of the IPC applies.") == "STA"
    assert heuristic_label("The court relied on Smith v. Jones (2001) 3 SCC 1.") == "PRE_RELIED"
    assert heuristic_label("The decision in X was distinguished.") == "PRE_NOT_RELIED"
    assert heuristic_label("The trial court held the accused guilty.") == "RLC"


def test_mock_pointwise_score_and_reason():
    prompt = format_pointwise_prompt("murder conviction appeal evidence",
                                     "murder conviction appeal evidence")
    out = json.loads(MockLLM().complete("s", prompt, purpose="rerank_pointwise").text)
    assert out == {"score": 3, "reason": "mock"}
    prompt = format_pointwise_prompt("murder conviction", "tax refund policy")
    assert json.loads(MockLLM().complete("s", prompt, purpose="rerank_pointwise").text)["score"] == 0


def test_mock_listwise_ranking_by_overlap_then_id():
    prompt = format_listwise_prompt(
        "murder conviction appeal",
        [(3, "tax refund policy"), (1, "murder conviction appeal evidence"),
         (2, "murder conviction appeal evidence"), (4, "murder")],
    )
    out = json.loads(MockLLM().complete("s", prompt, purpose="rerank_listwise").text)
    assert out == {"ranking": [1, 2, 4, 3]}


def test_mock_fail_first_n_and_prose_wrap():
    m = MockLLM(fail_first_n=1, wrap_in_prose=True)
    assert m.complete("s", _tag_prompt(), purpose="tag").text == "Sorry, I cannot comply"
    text = m.complete("s", _tag_prompt(), purpose="tag").text
    assert "```json" in text
    assert extract_json(text)["labels"]


def test_mock_token_counts_are_whitespace_counts():
    resp = MockLLM().complete("one two", "three four five", purpose="tag")
    assert resp.input_tokens == 5
    assert resp.output_tokens == len(resp.text.split())


# --- extract_json / complete_json ------------------------------------------------

def test_extract_json_fenced_and_prose_wrapped():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here: {"a": [1, 2]} hope it helps') == {"a": [1, 2]}


def test_extract_json_nested_braces_and_string_braces():
    text = 'noise {x} then {"outer": {"inner": {"k": "v"}}, "s": "a } b { c"}'
    assert extract_json(text) == {"outer": {"inner": {"k": "v"}}, "s": "a } b { c"}


def test_extract_json_failures_raise():
    with pytest.raises(JSONParseError):
        extract_json("Sorry, I cannot comply")
    with pytest.raises(JSONParseError):
        extract_json('{"a": 1')


def test_complete_json_recovers_and_bad_reply_is_not_cached(tmp_path):
    llm = build_llm(
        LLMCfg(provider="mock", cache_dir=str(tmp_path / "cache"),
               usage_log=str(tmp_path / "usage.jsonl")),
        client=MockLLM(fail_first_n=1),
    )

    def validate(obj):
        if not isinstance(obj.get("labels"), list):
            raise ValueError("missing labels list")

    obj = complete_json(llm, "sys", _tag_prompt(), validate=validate, purpose="tag")
    assert len(obj["labels"]) == len(SENTENCES)

    # The bad reply was evicted: the original prompt is now a fresh call, not a replay.
    again = llm.complete("sys", _tag_prompt(), purpose="tag")
    assert again.text != "Sorry, I cannot comply"
    assert again.cached is False
    third = llm.complete("sys", _tag_prompt(), purpose="tag")
    assert third.cached is True and third.text == again.text


def test_complete_json_raises_after_retries(tmp_path):
    llm = build_llm(
        LLMCfg(provider="mock", cache_dir=str(tmp_path / "c"), usage_log=str(tmp_path / "u.jsonl")),
        client=MockLLM(fail_first_n=10),
    )
    with pytest.raises(JSONParseError):
        complete_json(llm, "s", _tag_prompt(), validate=lambda o: None,
                      max_parse_retries=2, purpose="tag")


# --- cache -----------------------------------------------------------------------

def test_cache_hit_returns_cached_identical_text(tmp_path):
    inner = MockLLM()
    cache = CachedLLM(inner, tmp_path / "cache", "mock:test")
    first = cache.complete("s", _tag_prompt(), purpose="tag")
    second = cache.complete("s", _tag_prompt(), purpose="tag")
    assert first.cached is False and second.cached is True
    assert second.text == first.text
    assert second.input_tokens == first.input_tokens
    assert inner.n_calls == 1
    files = list((tmp_path / "cache").rglob("*.json"))
    assert len(files) == 1 and files[0].parent.name == files[0].stem[:2]


def test_cache_bypass_forces_fresh_call_and_overwrites(tmp_path):
    inner = MockLLM()
    cache = CachedLLM(inner, tmp_path / "cache", "mock:test")
    cache.complete("s", "a b c", purpose="tag")
    fresh = cache.complete("s", "a b c", purpose="tag", bypass_cache=True)
    assert fresh.cached is False and inner.n_calls == 2


def test_cache_key_includes_model_key(tmp_path):
    a = CachedLLM(MockLLM(), tmp_path / "c", "model-a")
    b = CachedLLM(MockLLM(), tmp_path / "c", "model-b")
    assert a.key("s", "u") != b.key("s", "u")


# --- usage -----------------------------------------------------------------------

def test_usage_log_lines_summary_and_cost(tmp_path):
    logger = UsageLogger(tmp_path / "usage.jsonl", price_in_per_mtok=2.0, price_out_per_mtok=10.0)
    fresh = LLMResponse(text="x", input_tokens=1_000_000, output_tokens=500_000, cached=False, model="m")
    cached = LLMResponse(text="x", input_tokens=1_000, output_tokens=1_000, cached=True, model="m")
    logger.log(fresh, "tag")
    logger.log(cached, "tag")
    logger.log(fresh, "rerank")

    lines = (tmp_path / "usage.jsonl").read_text().splitlines()
    assert len(lines) == 3
    rec = json.loads(lines[0])
    assert set(rec) == {"ts", "model", "purpose", "input_tokens", "output_tokens", "cached", "cost_usd"}
    assert rec["cost_usd"] == pytest.approx(2.0 + 5.0)
    assert json.loads(lines[1])["cost_usd"] == 0.0

    s = logger.summary()
    tag = s["by_purpose"]["tag"]
    assert tag["calls"] == 2 and tag["cached_calls"] == 1
    assert tag["input_tokens"] == 1_001_000 and tag["output_tokens"] == 501_000
    assert tag["cost_usd"] == pytest.approx(7.0)
    assert s["by_purpose"]["rerank"]["calls"] == 1
    assert s["total"]["calls"] == 3
    assert s["total"]["cost_usd"] == pytest.approx(14.0)


def test_logged_llm_end_to_end_cache_and_usage(tmp_path):
    llm = build_llm(LLMCfg(provider="mock", cache_dir=str(tmp_path / "c"),
                           usage_log=str(tmp_path / "u.jsonl"), price_in_per_mtok=1.0))
    assert isinstance(llm, LoggedLLM)
    llm.complete("s", "a b", purpose="tag")
    llm.complete("s", "a b", purpose="tag", bypass_cache=True)
    llm.complete("s", "c d", purpose="tag")
    recs = UsageLogger(tmp_path / "u.jsonl").records()
    assert [r["cached"] for r in recs] == [False, False, False]
    llm.complete("s", "c d", purpose="tag")
    assert UsageLogger(tmp_path / "u.jsonl").records()[-1]["cached"] is True


def test_estimate_tokens_rough():
    assert estimate_tokens("x" * 400) == 100


# --- provider clients ------------------------------------------------------------

def test_anthropic_client_requires_env(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AnthropicClient("claude-haiku-5-5")


def test_openai_client_requires_env_without_base_url(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAICompatClient("gpt-x")


class _FakeOpenAI:
    instances: list["_FakeOpenAI"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls: list[dict] = []
        _FakeOpenAI.instances.append(self)
        outer = self

        class _Completions:
            def create(self, **kw):
                outer.calls.append(kw)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content='{"score": 2}'))],
                    usage=SimpleNamespace(prompt_tokens=11, completion_tokens=3),
                )

        self.chat = SimpleNamespace(completions=_Completions())


def test_openai_client_with_base_url_and_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _FakeOpenAI.instances = []
    client = OpenAICompatClient("local-model", base_url="http://localhost:8000/v1")
    resp = client.complete("sys", "usr", max_tokens=50, temperature=0.0, purpose="rerank")
    fake = _FakeOpenAI.instances[0]
    assert fake.kwargs["base_url"] == "http://localhost:8000/v1"
    assert fake.kwargs["api_key"] == "EMPTY"
    assert fake.calls[0]["messages"] == [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "usr"},
    ]
    assert resp.text == '{"score": 2}'
    assert (resp.input_tokens, resp.output_tokens) == (11, 3)


def test_openai_client_uses_env_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-from-env")
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
    _FakeOpenAI.instances = []
    OpenAICompatClient("gpt-x")
    assert _FakeOpenAI.instances[0].kwargs["api_key"] == "test-key-from-env"
