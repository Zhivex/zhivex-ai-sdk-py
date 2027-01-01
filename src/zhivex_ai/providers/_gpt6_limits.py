"""Documented output limits and reasoning efforts for published GPT-6 models."""

from __future__ import annotations

import re
from typing import Any

from ..errors import UnsupportedFeatureError, ValidationError

GPT6_CYBER_V1 = "gpt-6-cyber"
GPT6_MAX_OUTPUT_TOKENS = 128_000

_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_EFFORTS_WITH_NONE = ("none", *_EFFORTS)
_SNAPSHOT = re.compile(r"-\d{4}-\d{2}-\d{2}$")

# Azure deployments of the GPT-6 and 6.1 generation that predate the 6.2 profiles.
AZURE_EARLY_GPT6 = {
    "gpt-6-sol": _EFFORTS_WITH_NONE,
    "gpt-6-luna": _EFFORTS_WITH_NONE,
    "gpt-6.1-sol": _EFFORTS,
    "gpt-6.1-terra": _EFFORTS_WITH_NONE,
}
_OPENAI_LIMITED = frozenset({
    *AZURE_EARLY_GPT6, "gpt-6-astra", GPT6_CYBER_V1, "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.2-cyber", "gpt-6.3-astra",
})


def is_gpt6_cyber_v1(model_id: str) -> bool:
    return model_id.strip().lower() == GPT6_CYBER_V1


def validate_output_limit(model_id: str, limit: Any) -> None:
    if isinstance(limit, int) and limit > GPT6_MAX_OUTPUT_TOKENS:
        raise ValidationError(f"{model_id} max_tokens cannot exceed {GPT6_MAX_OUTPUT_TOKENS}.")


def validate_gpt6_output_limit(body: dict[str, Any]) -> None:
    model_id = _SNAPSHOT.sub("", str(body.get("model") or "").strip().lower())
    if model_id not in _OPENAI_LIMITED:
        return
    reasoning = body.get("reasoning")
    multi_agent = body.get("multi_agent")
    # Multi-agent and persistent runs span several samples, so the provider decides their limit.
    if (isinstance(multi_agent, dict) and multi_agent.get("enabled")) or (
        isinstance(reasoning, dict) and reasoning.get("experimental")
    ):
        return
    validate_output_limit(model_id, body.get("max_output_tokens"))


def validate_azure_early_gpt6(body: dict[str, Any]) -> None:
    model_id = body.get("model")
    efforts = AZURE_EARLY_GPT6.get(model_id) if isinstance(model_id, str) else None
    if efforts is None:
        return
    reasoning = body.get("reasoning")
    if reasoning is None:
        reasoning = {}
    if not isinstance(reasoning, dict):
        raise ValidationError("GPT-6 reasoning must be an object.")
    effort = reasoning.get("effort")
    if effort is not None and effort not in efforts:
        raise UnsupportedFeatureError(f"{model_id} reasoning effort must be one of: {', '.join(efforts)}.")
    validate_gpt6_output_limit(body)


def with_encrypted_reasoning(body: dict[str, Any]) -> dict[str, Any]:
    """Ask for replayable reasoning unless the server keeps the conversation."""
    include = body.get("include", [])
    if {"previous_response_id", "conversation"} & body.keys() or not isinstance(include, list):
        return body
    return {**body, "include": list(dict.fromkeys([*include, "reasoning.encrypted_content"]))}
