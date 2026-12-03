"""LLM client interface. Concrete clients: anthropic, openai-compatible, mock."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    model: str = ""


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system: str, user: str, *, max_tokens: int | None = None,
                 temperature: float | None = None, purpose: str = "") -> LLMResponse:
        """Single-turn completion. ``purpose`` is a free tag for usage logging (e.g. 'tag', 'rerank')."""


def require_env(name: str, provider: str) -> str:
    """Return the API key stored in env var ``name``; never accept keys as literals."""
    import os

    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"{provider} API key not found: set the environment variable {name} "
            f"(keys are read from the environment only)"
        )
    return value
