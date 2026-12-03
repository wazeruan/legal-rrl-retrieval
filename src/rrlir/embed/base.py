"""Embedder interface. Returned vectors are L2-normalised float32, shape (n, dim)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np


class Embedder(ABC):
    dim: int

    @abstractmethod
    def encode(self, texts: list[str], kind: Literal["query", "passage"] = "passage") -> np.ndarray:
        ...
