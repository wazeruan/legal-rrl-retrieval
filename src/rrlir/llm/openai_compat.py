"""OpenAI-compatible chat client (OpenAI, vLLM, Ollama, ...)."""
from __future__ import annotations

import os
from typing import Any

from .base import LLMClient, LLMResponse, require_env


class OpenAICompatClient(LLMClient):
    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY",
                 max_retries: int = 3, temperature: float = 0.0, max_tokens: int = 1024):
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        if os.environ.get(api_key_env):
            api_key = require_env(api_key_env, "OpenAI")
        elif base_url:
            api_key = "EMPTY"  # local servers (vLLM, Ollama) need no key
        else:
            api_key = require_env(api_key_env, "OpenAI")  # raises with the env var name
        import openai  # optional extra; imported lazily

        self._client = openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=max_retries)

    def complete(self, system: str, user: str, *, max_tokens: int | None = None,
                 temperature: float | None = None, purpose: str = "", **_: Any) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            temperature=self.temperature if temperature is None else temperature,
        )
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=text,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            cached=False,
            model=self.model,
        )
