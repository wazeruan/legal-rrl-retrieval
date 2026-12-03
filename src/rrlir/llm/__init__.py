"""LLM access layer: provider clients, on-disk cache, usage logging, JSON helpers.

``build_llm(cfg)`` composes  provider client -> CachedLLM -> LoggedLLM.
"""
from __future__ import annotations

from ..config import LLMCfg
from .anthropic_client import AnthropicClient
from .base import LLMClient, LLMResponse
from .cache import CachedLLM
from .json_utils import JSONParseError, complete_json, extract_json
from .mock import MockLLM
from .openai_compat import OpenAICompatClient
from .usage import LoggedLLM, UsageLogger

__all__ = [
    "AnthropicClient", "CachedLLM", "JSONParseError", "LLMClient", "LLMResponse",
    "LoggedLLM", "MockLLM", "OpenAICompatClient", "UsageLogger", "build_llm",
    "complete_json", "estimate_tokens", "extract_json", "llm_model_key",
]


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token). For dry-run cost estimates only."""
    return len(text) // 4


def llm_model_key(cfg: LLMCfg) -> str:
    """Cache namespace for ``cfg``: provider, model, endpoint and the default sampling settings.

    Calls that leave temperature/max_tokens unset use the client defaults, so those
    defaults must be part of the key or changing them would replay stale replies.
    """
    return f"{cfg.provider}:{cfg.model}:{cfg.base_url}:t={cfg.temperature}:max={cfg.max_tokens}"


def build_llm(cfg: LLMCfg, *, client: LLMClient | None = None) -> LLMClient:
    """Build the client chain for ``cfg``.

    ``client`` overrides the provider client (used by tests to inject e.g. a
    MockLLM with ``fail_first_n``); the cache and usage wrappers still apply.
    """
    if client is not None:
        inner = client
    elif cfg.provider == "anthropic":
        inner = AnthropicClient(
            cfg.model, api_key_env=cfg.api_key_env or "ANTHROPIC_API_KEY",
            max_retries=cfg.max_retries, temperature=cfg.temperature, max_tokens=cfg.max_tokens,
        )
    elif cfg.provider == "openai":
        inner = OpenAICompatClient(
            cfg.model, base_url=cfg.base_url, api_key_env=cfg.api_key_env or "OPENAI_API_KEY",
            max_retries=cfg.max_retries, temperature=cfg.temperature, max_tokens=cfg.max_tokens,
        )
    elif cfg.provider == "mock":
        inner = MockLLM()
    else:
        raise ValueError(f"unknown LLM provider: {cfg.provider!r}")
    model_key = llm_model_key(cfg)
    cached = CachedLLM(inner, cfg.cache_dir, model_key)
    logger = UsageLogger(cfg.usage_log, cfg.price_in_per_mtok, cfg.price_out_per_mtok)
    return LoggedLLM(cached, logger)
