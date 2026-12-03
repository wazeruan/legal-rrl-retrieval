"""Tagger factory."""
from __future__ import annotations

from rrlir.config import Config
from rrlir.tagging.base import Tagger
from rrlir.tagging.gold import GoldTagger, NoneTagger


def build_tagger(cfg: Config) -> Tagger:
    """Build the tagger for ``cfg.tagger.backend``. LLM and supervised taggers arrive in later milestones."""
    backend = cfg.tagger.backend
    if backend == "gold":
        return GoldTagger(cfg.labels)
    if backend == "none":
        return NoneTagger(cfg.labels)
    if backend == "llm":
        raise NotImplementedError("milestone 2")
    if backend == "supervised":
        raise NotImplementedError("milestone 4")
    raise ValueError(f"unknown tagger backend: {backend}")
