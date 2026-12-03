"""Disk cache for per-text embeddings, stored in a SQLite file."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
import sqlite3
from typing import Literal

import numpy as np

from rrlir.embed.base import Embedder
from rrlir.utils.common import stable_hash

_BATCH = 500  # SQLite host-parameter limit safety margin


class CachedEmbedder(Embedder):
    """Wraps an embedder; vectors are keyed by ``stable_hash((model_key, kind, text))``."""

    def __init__(self, inner: Embedder, cache_dir: str | Path, model_key: str):
        self.inner = inner
        self.dim = inner.dim
        self.model_key = model_key
        path = Path(cache_dir)
        path.mkdir(parents=True, exist_ok=True)
        self._db = path / "embeddings.sqlite"
        with closing(sqlite3.connect(self._db)) as con, con:
            con.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")

    def encode(self, texts: list[str], kind: Literal["query", "passage"] = "passage") -> np.ndarray:
        """Return cached vectors, embedding and storing only the texts not yet cached."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [stable_hash((self.model_key, kind, t)) for t in texts]
        found = self._lookup(set(keys))
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts):
            if key not in found and key not in missing:
                missing[key] = text
        if missing:
            new_keys = list(missing)
            vectors = self.inner.encode([missing[k] for k in new_keys], kind=kind)
            for key, vec in zip(new_keys, vectors):
                found[key] = np.asarray(vec, dtype=np.float32)
            self._store(zip(new_keys, vectors))
        return np.stack([found[k] for k in keys]).astype(np.float32)

    def _lookup(self, keys: set[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        ordered = sorted(keys)
        with closing(sqlite3.connect(self._db)) as con:
            for start in range(0, len(ordered), _BATCH):
                chunk = ordered[start:start + _BATCH]
                marks = ",".join("?" * len(chunk))
                rows = con.execute(f"SELECT key, vec FROM emb WHERE key IN ({marks})", chunk)
                for key, blob in rows:
                    out[key] = np.frombuffer(blob, dtype=np.float32).copy()
        return out

    def _store(self, items: Iterable[tuple[str, np.ndarray]]) -> None:
        rows = [(key, np.asarray(vec, dtype=np.float32).tobytes()) for key, vec in items]
        with closing(sqlite3.connect(self._db)) as con, con:
            con.executemany("INSERT OR REPLACE INTO emb (key, vec) VALUES (?, ?)", rows)
