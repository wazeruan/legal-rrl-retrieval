"""On-disk response cache wrapping any LLMClient."""
from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from ..utils.common import stable_hash
from .base import LLMClient, LLMResponse

log = logging.getLogger(__name__)


class CachedLLM(LLMClient):
    """Key = stable_hash({model_key, system, user, max_tokens, temperature}).

    One JSON file per key at ``cache_dir/<key[:2]>/<key>.json``. Writes are atomic
    (temp file + os.replace), so concurrent writers of the same key are safe.
    """

    def __init__(self, inner: LLMClient, cache_dir: str | Path, model_key: str):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.model_key = model_key
        self._lock = threading.Lock()  # guards hit/miss counters only
        self.hits = 0
        self.misses = 0

    def key(self, system: str, user: str, *, max_tokens: int | None = None,
            temperature: float | None = None) -> str:
        return stable_hash({
            "model_key": self.model_key, "system": system, "user": user,
            "max_tokens": max_tokens, "temperature": temperature,
        })

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _read(self, path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None
        return data if isinstance(data, dict) and "text" in data else None

    def _write(self, path: Path, resp: LLMResponse) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        payload = {
            "text": resp.text, "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens, "model": resp.model,
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def complete(self, system: str, user: str, *, max_tokens: int | None = None,
                 temperature: float | None = None, purpose: str = "",
                 bypass_cache: bool = False, **_: Any) -> LLMResponse:
        key = self.key(system, user, max_tokens=max_tokens, temperature=temperature)
        path = self._path(key)
        if not bypass_cache:
            stored = self._read(path)
            if stored is not None:
                with self._lock:
                    self.hits += 1
                return LLMResponse(
                    text=stored["text"],
                    input_tokens=int(stored.get("input_tokens", 0)),
                    output_tokens=int(stored.get("output_tokens", 0)),
                    cached=True,
                    model=str(stored.get("model", "")),
                )
        resp = self.inner.complete(system, user, max_tokens=max_tokens,
                                   temperature=temperature, purpose=purpose)
        with self._lock:
            self.misses += 1
        self._write(path, resp)
        return resp

    def evict(self, system: str, user: str, *, max_tokens: int | None = None,
              temperature: float | None = None) -> bool:
        """Remove the cached entry for these arguments. Returns True if one was removed."""
        path = self._path(self.key(system, user, max_tokens=max_tokens, temperature=temperature))
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
