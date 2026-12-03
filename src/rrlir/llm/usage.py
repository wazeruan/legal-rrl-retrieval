"""Token and cost accounting: JSONL usage log plus a logged wrapper client."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base import LLMClient, LLMResponse


def _empty_stats() -> dict[str, Any]:
    return {"calls": 0, "cached_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


class UsageLogger:
    """Appends one JSON line per call to ``path``; ``summary()`` reads them back."""

    def __init__(self, path: str | Path, price_in_per_mtok: float = 0.0,
                 price_out_per_mtok: float = 0.0):
        self.path = Path(path)
        self.price_in_per_mtok = price_in_per_mtok
        self.price_out_per_mtok = price_out_per_mtok
        self._lock = threading.Lock()

    def cost(self, input_tokens: int, output_tokens: int, cached: bool = False) -> float:
        if cached:
            return 0.0
        return (input_tokens * self.price_in_per_mtok
                + output_tokens * self.price_out_per_mtok) / 1_000_000

    def log(self, resp: LLMResponse, purpose: str = "") -> dict[str, Any]:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": resp.model,
            "purpose": purpose,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cached": bool(resp.cached),
            "cost_usd": self.cost(resp.input_tokens, resp.output_tokens, resp.cached),
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
        return rec

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # tolerate a truncated last line
        return out

    def summary(self) -> dict[str, Any]:
        """``{"by_purpose": {purpose: stats}, "total": stats}`` over the whole log file."""
        by_purpose: dict[str, dict[str, Any]] = {}
        total = _empty_stats()
        for rec in self.records():
            stats = by_purpose.setdefault(rec.get("purpose", ""), _empty_stats())
            for s in (stats, total):
                s["calls"] += 1
                s["cached_calls"] += 1 if rec.get("cached") else 0
                s["input_tokens"] += int(rec.get("input_tokens", 0))
                s["output_tokens"] += int(rec.get("output_tokens", 0))
                s["cost_usd"] += float(rec.get("cost_usd", 0.0))
        return {"by_purpose": by_purpose, "total": total}


class LoggedLLM(LLMClient):
    """Wraps a client and logs every response to a UsageLogger."""

    def __init__(self, inner: LLMClient, logger: UsageLogger):
        self.inner = inner
        self.logger = logger

    def complete(self, system: str, user: str, *, max_tokens: int | None = None,
                 temperature: float | None = None, purpose: str = "", **kw: Any) -> LLMResponse:
        resp = self.inner.complete(system, user, max_tokens=max_tokens,
                                   temperature=temperature, purpose=purpose, **kw)
        self.logger.log(resp, purpose)
        return resp

    def evict(self, system: str, user: str, *, max_tokens: int | None = None,
              temperature: float | None = None) -> bool:
        fn = getattr(self.inner, "evict", None)
        return bool(fn(system, user, max_tokens=max_tokens, temperature=temperature)) if callable(fn) else False
