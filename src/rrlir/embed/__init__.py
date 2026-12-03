"""Embedder factory."""
from __future__ import annotations

from rrlir.config import EmbeddingCfg
from rrlir.embed.base import Embedder
from rrlir.embed.cache import CachedEmbedder
from rrlir.embed.hashing import HashingEmbedder


def build_embedder(cfg: EmbeddingCfg) -> Embedder:
    """Build the configured embedder wrapped in the disk cache."""
    if cfg.backend == "hashing":
        inner: Embedder = HashingEmbedder(dim=cfg.dim, seed=0)
        model_key = f"hashing|dim={cfg.dim}"
    elif cfg.backend == "sentence_transformers":
        from rrlir.embed.st_embedder import SentenceTransformerEmbedder

        inner = SentenceTransformerEmbedder(
            model=cfg.model,
            batch_size=cfg.batch_size,
            max_seq_length=cfg.max_seq_length,
            query_prefix=cfg.query_prefix,
            passage_prefix=cfg.passage_prefix,
            device=cfg.device,
        )
        model_key = f"st|{cfg.model}|max={cfg.max_seq_length}|q={cfg.query_prefix}|p={cfg.passage_prefix}"
    else:
        raise ValueError(f"unknown embedding backend: {cfg.backend}")
    return CachedEmbedder(inner, cfg.cache_dir, model_key)
