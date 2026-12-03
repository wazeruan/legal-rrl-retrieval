"""Anthropic Messages API client. Key is read from an env var only."""
from __future__ import annotations

from typing import Any

from .base import LLMClient, LLMResponse, require_env


class AnthropicClient(LLMClient):
    def __init__(self, model: str, api_key_env: str = "ANTHROPIC_API_KEY", max_retries: int = 3,
                 temperature: float = 0.0, max_tokens: int = 1024):
        self.model = model
        self.api_key_env = api_key_env
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        api_key = require_env(api_key_env, "Anthropic")
        import anthropic  # optional extra; imported lazily

        self._client = anthropic.Anthropic(api_key=api_key, max_retries=max_retries)

    def complete(self, system: str, user: str, *, max_tokens: int | None = None,
                 temperature: float | None = None, purpose: str = "", **_: Any) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        text = "".join(
            getattr(block, "text", "") or ""
            for block in resp.content
            if getattr(block, "type", None) == "text"
        )
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=text,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            cached=False,
            model=self.model,
        )
