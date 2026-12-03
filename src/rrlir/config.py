"""Experiment configuration. One YAML file = one experiment.

Every field has a default, so a config only needs to override what it changes.
Load with ``load_config(path)``; ``${name}`` in ``output_dir`` is substituted.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_LABELS = [
    "PREAMBLE", "FAC", "RLC", "ISSUE", "ARG_PETITIONER", "ARG_RESPONDENT", "ANALYSIS",
    "STA", "PRE_RELIED", "PRE_NOT_RELIED", "RATIO", "RPC", "NONE",
]

LABEL_DESCRIPTIONS = {
    "PREAMBLE": "Header: court, parties, judges, counsel, case numbers, before the judgment proper",
    "FAC": "Facts of the case: events leading to the dispute",
    "RLC": "Ruling or reasoning of a lower court or tribunal",
    "ISSUE": "Legal questions or points the court must decide",
    "ARG_PETITIONER": "Arguments made by the petitioner/appellant/plaintiff side",
    "ARG_RESPONDENT": "Arguments made by the respondent/defendant/state side",
    "ANALYSIS": "The court's discussion and evaluation of facts, evidence, arguments and law",
    "STA": "Text of, or reference to, statutes, sections, rules",
    "PRE_RELIED": "Precedents the court relies on or follows",
    "PRE_NOT_RELIED": "Precedents cited but distinguished, overruled or not relied on",
    "RATIO": "Ratio decidendi: the principle/reasoning on which the decision rests",
    "RPC": "Final ruling/disposition by the present court",
    "NONE": "Anything else (headings, page markers, noise)",
}


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetCfg(_Base):
    name: Literal["toy", "aila2019", "ilpcr", "coliee", "trec"] = "toy"
    path: Optional[str] = None  # root dir of the dataset on disk (not needed for toy)
    split: str = "test"  # which query split to evaluate on ("all" = every query)
    max_docs: Optional[int] = None  # debug: truncate corpus


class PreprocessCfg(_Base):
    splitter: Literal["legal", "naive"] = "legal"
    min_sentence_chars: int = 3


class LLMCfg(_Base):
    provider: Literal["anthropic", "openai", "mock"] = "mock"
    model: str = "claude-haiku-5-5"
    base_url: Optional[str] = None  # for openai-compatible servers (vLLM, Ollama)
    api_key_env: Optional[str] = None  # env var holding the key; default per provider
    temperature: float = 0.0
    max_tokens: int = 1024
    max_retries: int = 3  # API-level retries (rate limits, 5xx)
    cache_dir: str = "runs/_cache/llm"
    usage_log: str = "runs/_cache/llm_usage.jsonl"
    price_in_per_mtok: float = 0.0  # USD per million input tokens, for cost logging
    price_out_per_mtok: float = 0.0
    concurrency: int = 4


class SupervisedTaggerCfg(_Base):
    encoder: str = "law-ai/InLegalBERT"
    tiny_random_encoder: bool = False  # tests: random tiny BERT, no download
    context: Literal["bilstm", "transformer"] = "bilstm"
    hidden: int = 256
    max_sentence_tokens: int = 128
    epochs: int = 5
    lr: float = 2e-5
    head_lr: float = 1e-3
    batch_docs: int = 1
    freeze_encoder: bool = False
    train_path: Optional[str] = None  # LegalEval RR train json
    dev_path: Optional[str] = None
    checkpoint: str = "runs/_models/rr_tagger.pt"
    device: str = "auto"


class TaggerCfg(_Base):
    backend: Literal["none", "gold", "llm", "supervised"] = "gold"
    window: int = 12  # sentences labelled per LLM call
    context: int = 4  # extra context sentences on each side (not labelled)
    few_shot: int = 0  # number of in-prompt examples (from built-in examples)
    max_parse_retries: int = 2
    cache_dir: str = "runs/_cache/tags"
    llm: LLMCfg = Field(default_factory=LLMCfg)
    supervised: SupervisedTaggerCfg = Field(default_factory=SupervisedTaggerCfg)


class SegmentationCfg(_Base):
    chunk_tokens: int = 256  # max whitespace tokens per segment chunk
    overlap_sentences: int = 0


class EmbeddingCfg(_Base):
    backend: Literal["hashing", "sentence_transformers"] = "hashing"
    model: str = "BAAI/bge-m3"
    dim: int = 512  # hashing backend only
    batch_size: int = 16
    max_seq_length: Optional[int] = 512
    query_prefix: str = ""  # e.g. "query: " for e5
    passage_prefix: str = ""  # e.g. "passage: " for e5
    device: str = "auto"
    cache_dir: str = "runs/_cache/emb"


class WeightLearningCfg(_Base):
    method: Literal["none", "grid", "logreg"] = "none"
    split: str = "dev"
    grid_step: float = 0.25
    grid_roles: Optional[list[str]] = None  # roles to tune; others fixed at 0 (None = all with nonzero init)
    objective: Literal["map", "ndcg@10", "mrr"] = "map"
    negatives_per_query: int = 20  # logreg


class FusionCfg(_Base):
    components: list[Literal["bm25", "dense_doc", "dense_chunk", "role_aware"]] = ["bm25", "role_aware"]
    k_rrf: int = 60


class RetrievalCfg(_Base):
    method: Literal["bm25", "dense_doc", "dense_chunk", "role_aware", "hybrid"] = "role_aware"
    k: int = 100
    dense_doc_mode: Literal["truncate", "mean"] = "mean"
    # roles dropped before indexing (Ours-2). Applies to dense_chunk and role_aware.
    drop_roles: list[str] = []
    # Ours-1. Roles absent from this dict get weight 0.
    role_weights: dict[str, float] = {
        "FAC": 1.0, "ISSUE": 1.0, "RATIO": 1.0, "ANALYSIS": 0.5, "STA": 0.5,
        "PRE_RELIED": 0.5, "RPC": 0.5,
    }
    missing_role: Literal["zero", "renormalize"] = "zero"
    # how the query (itself a judgment) is turned into vectors
    query_mode: Literal["whole", "roles", "role_matched"] = "roles"
    query_roles: list[str] = ["FAC", "ISSUE"]  # used by query_mode=roles
    learn_weights: WeightLearningCfg = Field(default_factory=WeightLearningCfg)
    fusion: FusionCfg = Field(default_factory=FusionCfg)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75


class RerankCfg(_Base):
    enabled: bool = False
    mode: Literal["pointwise", "listwise"] = "pointwise"
    top_k: int = 50
    representation: Literal["raw", "roles"] = "roles"
    token_budget: int = 768  # per candidate (and per query) representation, whitespace tokens
    role_order: list[str] = ["FAC", "ISSUE", "RATIO", "ANALYSIS", "STA", "PRE_RELIED", "RPC"]
    listwise_window: int = 10
    listwise_step: int = 5
    llm: LLMCfg = Field(default_factory=LLMCfg)


class EvalCfg(_Base):
    cutoffs: list[int] = [10, 50, 100]
    ndcg_cutoff: int = 10


class Config(_Base):
    name: str = "experiment"
    seed: int = 13
    output_dir: str = "runs/${name}"
    results_dir: str = "runs/_results"  # shared results table across configs
    labels: list[str] = Field(default_factory=lambda: list(DEFAULT_LABELS))
    dataset: DatasetCfg = Field(default_factory=DatasetCfg)
    preprocess: PreprocessCfg = Field(default_factory=PreprocessCfg)
    tagger: TaggerCfg = Field(default_factory=TaggerCfg)
    segmentation: SegmentationCfg = Field(default_factory=SegmentationCfg)
    embedding: EmbeddingCfg = Field(default_factory=EmbeddingCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    rerank: RerankCfg = Field(default_factory=RerankCfg)
    eval: EvalCfg = Field(default_factory=EvalCfg)

    @model_validator(mode="after")
    def _check(self) -> "Config":
        self.output_dir = self.output_dir.replace("${name}", self.name)
        labels = set(self.labels)
        bad = [r for r in list(self.retrieval.role_weights) + self.retrieval.drop_roles
               + self.retrieval.query_roles + self.rerank.role_order if r not in labels]
        if bad:
            raise ValueError(f"roles not in label set: {sorted(set(bad))}")
        return self

    @property
    def out(self) -> Path:
        return Path(self.output_dir)


def load_config(path: str | Path, overrides: Optional[dict] = None) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if overrides:
        raw = _deep_merge(raw, overrides)
    return Config.model_validate(raw)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def parse_overrides(pairs: list[str]) -> dict:
    """``["retrieval.k=50", "rerank.enabled=true"]`` -> nested dict (values YAML-parsed)."""
    out: dict = {}
    for p in pairs:
        key, _, val = p.partition("=")
        cur = out
        parts = key.split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return out
