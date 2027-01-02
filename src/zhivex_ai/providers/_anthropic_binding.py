"""Anthropic thinking.block_binding controls and faithful replay of tool blocks."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, Literal, TypeGuard

from ..errors import ValidationError

BINDING_BETA = "thinking-binding-controls-2026-08-01"
PrefixMismatchBehavior = Literal["error", "drop_block"]
_VERSION = re.compile(r"claude-([a-z]+)-(\d+)(?:-(\d{1,2}))?(?:[-@]|$)")
_THINKING_OFF = ("disabled", "between_tools")


def validate_binding(behavior: Any) -> PrefixMismatchBehavior:
    if behavior not in ("error", "drop_block"):
        raise ValidationError('Anthropic prefix_mismatch_behavior must be "error" or "drop_block".')
    return behavior


def has_preserved_thinking(model_id: str) -> bool:
    """Fable and Mythos 5.1+, and Opus, Sonnet and Haiku 5.5+, bind thinking to its prefix."""
    match = _VERSION.match(model_id.strip().lower())
    if match is None:
        return False
    version = (int(match[2]), int(match[3] or 0))
    return version >= ((5, 1) if match[1] in ("fable", "mythos") else (5, 5))


def has_binding(thinking: Any) -> TypeGuard[dict[str, Any]]:
    return isinstance(thinking, dict) and thinking.get("block_binding") is not None


def split_binding(options: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    """Separate block_binding so it combines with portable reasoning."""
    thinking = options.get("thinking")
    if not has_binding(thinking):
        return options, None
    rest = {key: value for key, value in thinking.items() if key != "block_binding"}
    remaining = {key: value for key, value in options.items() if key != "thinking"}
    if rest:
        remaining["thinking"] = rest
    return remaining, deepcopy(thinking["block_binding"])


def bind_thinking(thinking: dict[str, Any] | None, binding: Any, default: str | None) -> dict[str, Any] | None:
    if binding is None:
        if default is None or (thinking is not None and thinking.get("type") != "adaptive"):
            return thinking
        binding = {"prefix_mismatch_behavior": default}
    if not isinstance(binding, dict):
        raise ValidationError("Anthropic thinking.block_binding must be an object.")
    if binding.get("prefix_mismatch_behavior") is not None:
        validate_binding(binding["prefix_mismatch_behavior"])
    thinking = thinking or {"type": "adaptive"}
    if thinking.get("type") in _THINKING_OFF:
        raise ValidationError(f'Anthropic thinking.block_binding cannot be combined with thinking.type="{thinking["type"]}".')
    return {**thinking, "block_binding": binding}


def tool_block_extras(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep the fields of a tool block that the prefix check and MCP replay depend on."""
    raw = metadata.get("anthropic_raw_block")
    if not isinstance(raw, dict):
        return {}
    extras: dict[str, Any] = {}
    if raw.get("type") == "mcp_tool_use" and raw.get("server_name") is not None:
        extras["server_name"] = raw["server_name"]
    caller = raw.get("caller")
    if isinstance(caller, dict) and caller.get("type") != "direct":
        extras["caller"] = deepcopy(caller)
    return extras
