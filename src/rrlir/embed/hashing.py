"""Deterministic offline embedder based on signed feature hashing."""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from typing import Literal

import numpy as np

from rrlir.embed.base import Embedder

_TOKEN = re.compile(r"<[^<>\s]+>|\w+")


class HashingEmbedder(Embedder):
    """Lower-cased word unigrams and bigrams, signed feature hashing, sublinear tf, L2 norm.

    Uses ``zlib.crc32`` (stable across processes, unlike ``hash()``). Empty text maps to the zero vector.
    """

    def __init__(self, dim: int = 512, seed: int = 0):
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim
        self.seed = seed

    def encode(self, texts: list[str], kind: Literal["query", "passage"] = "passage") -> np.ndarray:
        """Embed texts; ``kind`` is accepted for interface compatibility and has no effect."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            out[row] = self._vector(text)
        return out

    def _vector(self, text: str) -> np.ndarray:
        tokens = _TOKEN.findall(text.lower())
        vec = np.zeros(self.dim, dtype=np.float64)
        if not tokens:
            return vec.astype(np.float32)
        feats = Counter(f"u|{t}" for t in tokens)
        feats.update(f"b|{a} {b}" for a, b in zip(tokens, tokens[1:]))
        for feat, count in feats.items():
            weight = 1.0 + math.log(count)
            index = zlib.crc32(f"{self.seed}|{feat}".encode("utf-8")) % self.dim
            sign = 1.0 if zlib.crc32(f"{self.seed}|sign|{feat}".encode("utf-8")) & 1 else -1.0
            vec[index] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.astype(np.float32)
