"""Tagger factory."""
from __future__ import annotations

import logging
from pathlib import Path

from rrlir.config import Config
from rrlir.tagging.base import Tagger
from rrlir.tagging.gold import GoldTagger, NoneTagger
from rrlir.tagging.llm_tagger import LLMTagger

log = logging.getLogger(__name__)


def build_tagger(cfg: Config) -> Tagger:
    """Build the tagger for ``cfg.tagger.backend``.

    The supervised backend loads ``tagger.supervised.checkpoint``. A missing checkpoint is an
    error, except for the tiny random encoder (offline tests and toy runs), which is trained
    on the fly from the configured data. Real encoders must be trained with ``rrlir train-tagger``.
    """
    backend = cfg.tagger.backend
    if backend == "gold":
        return GoldTagger(cfg.labels)
    if backend == "none":
        return NoneTagger(cfg.labels)
    if backend == "llm":
        return LLMTagger(cfg.labels, cfg.tagger)
    if backend == "supervised":
        from rrlir.tagging.supervised.train import SupervisedTagger, train_from_config

        s = cfg.tagger.supervised
        if s.tiny_random_encoder and not Path(s.checkpoint).exists():
            log.info("tiny-encoder checkpoint %s missing; training it now", s.checkpoint)
            train_from_config(cfg)
        return SupervisedTagger(cfg.labels, s)
    raise ValueError(f"unknown tagger backend: {backend}")
