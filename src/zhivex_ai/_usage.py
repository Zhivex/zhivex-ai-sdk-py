"""Shared helpers for the optional cache and reasoning breakdown of TokenUsage."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .types import TokenUsage

USAGE_DETAIL_FIELDS = ("cached_input_tokens", "cache_write_input_tokens", "reasoning_tokens")


def token_count(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _details(usage: Mapping[str, Any], *keys: str) -> Mapping[str, Any]:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, Mapping):
            return value
    return {}


def usage_details(usage: TokenUsage | Mapping[str, Any] | None) -> dict[str, int]:
    """Return the breakdown fields that are present."""
    if usage is None:
        return {}
    get = usage.get if isinstance(usage, Mapping) else lambda name: getattr(usage, name, None)
    return {name: value for name in USAGE_DETAIL_FIELDS if (value := get(name)) is not None}


def merge_usage_details(usages: Iterable[TokenUsage]) -> dict[str, int]:
    # Providers such as Gemini omit zero counts, so a missing value adds nothing.
    merged: dict[str, int] = {}
    for usage in usages:
        for name, value in usage_details(usage).items():
            merged[name] = merged.get(name, 0) + value
    return merged


def add_tokens(base: int | None, *extra: int | None) -> int | None:
    present = [value for value in extra if value is not None]
    if base is not None and token_count(base) is None:
        return base
    if not present:
        return base
    return (base or 0) + sum(present)


def with_openai_usage_details(result: TokenUsage, usage: Mapping[str, Any]) -> TokenUsage:
    """Attach the breakdown reported by Responses and chat-completions payloads."""
    inputs = _details(usage, "input_tokens_details", "prompt_tokens_details")
    outputs = _details(usage, "output_tokens_details", "completion_tokens_details")
    result.cached_input_tokens = token_count(
        inputs.get("cached_tokens"), usage.get("prompt_cache_hit_tokens"), usage.get("cached_tokens"),
    )
    result.cache_write_input_tokens = token_count(
        inputs.get("cache_write_tokens"), inputs.get("cache_creation_input_tokens"),
    )
    reasoning = result.reasoning_tokens = token_count(outputs.get("reasoning_tokens"))
    # Some compatible servers count reasoning only in total_tokens.
    if (
        reasoning
        and isinstance(result.input_tokens, int)
        and isinstance(result.output_tokens, int)
        and result.total_tokens == result.input_tokens + result.output_tokens + reasoning
    ):
        result.output_tokens += reasoning
    return result
