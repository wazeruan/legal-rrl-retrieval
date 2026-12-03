"""Sentence-Transformers embedder (lazy import; used for bge-m3 and similar models)."""
from __future__ import annotations

from typing import Literal

import numpy as np

from rrlir.embed.base import Embedder


def resolve_device(device: str) -> str:
    """Map ``auto`` to the best available device (mps, cuda, then cpu)."""
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class SentenceTransformerEmbedder(Embedder):
    """Dense embeddings from a sentence-transformers model, L2-normalised."""

    def __init__(
        self,
        model: str,
        batch_size: int = 16,
        max_seq_length: int | None = None,
        query_prefix: str = "",
        passage_prefix: str = "",
        device: str = "auto",
    ):
        from sentence_transformers import SentenceTransformer

        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self._model = SentenceTransformer(model, device=resolve_device(device))
        if max_seq_length is not None:
            self._model.max_seq_length = max_seq_length
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], kind: Literal["query", "passage"] = "passage") -> np.ndarray:
        """Embed texts with the query or passage prefix applied."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefix = self.query_prefix if kind == "query" else self.passage_prefix
        vectors = self._model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > self.batch_size,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32).reshape(len(texts), self.dim)
