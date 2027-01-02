"""Per-family request contracts for Amazon Bedrock model IDs."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Literal

from ..errors import UnsupportedFeatureError, ValidationError
from ..types import AgentCapabilities, ModelCapabilities, ReasoningConfig

ApiMode = Literal["auto", "converse", "responses", "chat-completions"]
API_MODES = ("auto", "converse", "responses", "chat-completions")
Family = Literal["generic", "claude", "gpt", "kimi", "ergo", "nova"]

CONVERSE_CAPABILITIES = ModelCapabilities(
    streaming=True,
    tools=True,
    structured_output=False,
    json_mode=False,
    tool_choice=True,
    parallel_tool_calls=False,
    vision=True,
    files=False,
    audio_input=False,
    audio_output=False,
    embeddings=False,
    reasoning=False,
    web_search=False,
    agent_capabilities=AgentCapabilities(
        support_tier="tier-b",
        tool_choice_none=True,
    ),
)

REALTIME_CAPABILITIES = ModelCapabilities(
    streaming=False,
    tools=False,
    structured_output=False,
    json_mode=False,
    tool_choice=False,
    parallel_tool_calls=False,
    vision=False,
    files=False,
    audio_input=True,
    audio_output=True,
    embeddings=False,
    reasoning=False,
    web_search=False,
    agent_capabilities=AgentCapabilities(
        support_tier="tier-c",
        tool_choice_none=False,
    ),
    realtime=True,
    realtime_audio_input=True,
    realtime_audio_output=True,
    realtime_tools=True,
    realtime_browser_tokens=False,
)

EFFORTS = ("low", "medium", "high", "xhigh", "max")
ALL_EFFORTS = ("none", "minimal", *EFFORTS)

_ARN = re.compile(r"^arn:[^:]*:bedrock:[^/]*:(?:foundation-model|inference-profile)/([^/]+)$")
_PROFILE = re.compile(r"^(?:global|us|us-gov|eu|apac|jp|au|in|ca)\.")
_CLAUDE = re.compile(r"anthropic\.claude-([a-z]+)-(\d+)(?:-(\d{1,2}))?(?:[-:]|$)")
_GPT = re.compile(r"openai\.gpt-(\d+)(?:\.(\d+))?(-.+)?$")
_KIMI = re.compile(r"moonshotai\.kimi-k(\d+)(?:\.(\d+))?(-.+)?$")
_GPT_CAN_DISABLE = {"openai.gpt-6-luna", "openai.gpt-6-sol", "openai.gpt-6-cyber", "openai.gpt-6.1-terra"}


def base_model_id(model_id: str) -> str:
    """Strip an ARN and a cross-Region inference profile prefix."""
    value = model_id.strip().lower()
    match = _ARN.match(value)
    return _PROFILE.sub("", match[1] if match else value)


@dataclass(frozen=True)
class BedrockProfile:
    model: str
    family: Family = "generic"
    efforts: tuple[str, ...] = ()
    structured: bool = False
    streams_structured: bool = True
    vision: bool = True
    budget: bool = False
    # Claude-specific contract.
    off: str | None = None
    off_capped: bool = False
    auto_tool_choice_only: bool = False
    fixed_sampling: bool = False
    later: bool = False

    @property
    def label(self) -> str:
        return f'Bedrock model "{self.model}"'

    @property
    def recommended_api(self) -> str:
        return {"kimi": "chat-completions", "gpt": "responses", "ergo": "responses"}.get(self.family, "converse")

    @property
    def replays_reasoning(self) -> bool:
        # Converse fails when Kimi reasoning is sent back.
        return self.family in ("claude", "gpt")


def _claude(model: str, line: str, version: tuple[int, int]) -> BedrockProfile:
    frontier = line in ("fable", "mythos")
    if version < (4, 0):
        return BedrockProfile(model)
    if version < (4, 6):
        return BedrockProfile(model, "claude", efforts=("none",), budget=True, off="disabled", structured=version >= (4, 5))
    later = version > ((5, 2) if frontier else (5, 5))
    off: str | None = None
    capped = False
    if frontier or later or (line, version) == ("opus", (5, 5)):
        pass
    elif (line, version) == ("sonnet", (5, 5)):
        off, capped = "between_tools", True
    elif version < (5, 0) or (line, version) == ("sonnet", (5, 0)):
        off = "disabled"
    elif (line, version) in (("opus", (5, 0)), ("haiku", (5, 5))):
        off, capped = "disabled", True
    efforts = ("low", "medium", "high", "max") if version == (4, 6) else EFFORTS
    forced_off = (later and line != "haiku") or (frontier and version >= (5, 1)) or (
        line in ("opus", "sonnet") and version == (5, 5))
    return BedrockProfile(
        model, "claude", efforts=("none", *efforts) if off else efforts, structured=True,
        budget=version == (4, 6), off=off, off_capped=capped, auto_tool_choice_only=forced_off,
        fixed_sampling=version >= (4, 7), later=later,
    )


def bedrock_profile(model_id: str) -> BedrockProfile:
    model = base_model_id(model_id)
    if match := _CLAUDE.match(model):
        return _claude(model, match[1], (int(match[2]), int(match[3] or 0)))
    if match := _GPT.match(model):
        version = (int(match[1]), int(match[2] or 0))
        if version >= (5, 6):
            disable = model in _GPT_CAN_DISABLE or version < (6, 0)
            return BedrockProfile(
                model, "gpt", efforts=("none", *EFFORTS) if disable else EFFORTS, structured=True,
                streams_structured=model == "openai.gpt-6.2-sol", vision=model != "openai.gpt-6.2-cyber",
                later=version >= (6, 2),
            )
    if match := _KIMI.match(model):
        if int(match[1]) >= 3:
            efforts = ("none", *EFFORTS) if model in ("moonshotai.kimi-k3", "moonshotai.kimi-k3.1") else EFFORTS
            return BedrockProfile(model, "kimi", efforts=efforts, structured=True)
    if model.startswith("amazon.ergo-"):
        return BedrockProfile(model, "ergo", efforts=EFFORTS, structured=True, vision=False)
    if model.startswith("amazon.nova-2-lite"):
        return BedrockProfile(model, "nova", efforts=("none", "low", "medium", "high"))
    return BedrockProfile(model)


def bedrock_capabilities(profile: BedrockProfile, api: str = "converse") -> ModelCapabilities:
    if api != "converse":
        return replace(
            CONVERSE_CAPABILITIES, reasoning=True, structured_output=True, json_mode=True,
            parallel_tool_calls=True, vision=profile.vision, files=api == "responses" and profile.family == "gpt",
        )
    if profile.family == "generic":
        return CONVERSE_CAPABILITIES
    return replace(
        CONVERSE_CAPABILITIES, structured_output=profile.structured, json_mode=profile.structured,
        vision=profile.vision,
        # AWS names reasoning_config for Ergo on Converse without documenting its shape.
        reasoning=profile.family != "ergo",
    )


def check_effort(profile: BedrockProfile, effort: Any) -> None:
    allowed = profile.efforts or ALL_EFFORTS
    if effort is not None and effort not in allowed:
        raise UnsupportedFeatureError(
            f"{profile.label} does not support reasoning effort {effort!r} (supported: {', '.join(allowed)})."
        )


def effort_only(profile: BedrockProfile, reasoning: ReasoningConfig | None) -> str | None:
    if reasoning is None:
        return None
    if reasoning.budget_tokens is not None:
        raise UnsupportedFeatureError(f"{profile.label} uses reasoning.effort instead of token budgets.")
    check_effort(profile, reasoning.effort)
    return reasoning.effort


def claude_thinking(profile: BedrockProfile, reasoning: ReasoningConfig, max_tokens: int | None) -> dict[str, Any]:
    effort, budget = reasoning.effort, reasoning.budget_tokens
    if effort is not None and budget is not None:
        raise ValidationError("Pass either reasoning.effort or reasoning.budget_tokens.")
    if budget is not None:
        if not profile.budget:
            raise UnsupportedFeatureError(f"{profile.label} uses reasoning.effort with adaptive thinking.")
        if budget < 1024:
            raise ValidationError("Claude extended thinking requires reasoning.budget_tokens of at least 1024.")
        if max_tokens is not None and budget >= max_tokens:
            raise ValidationError("reasoning.budget_tokens must be lower than max_tokens.")
        return {"thinking": {"type": "enabled", "budget_tokens": budget}}
    if profile.efforts == ("none",) and effort not in (None, "none"):
        raise UnsupportedFeatureError(f"{profile.label} uses reasoning.budget_tokens instead of effort levels.")
    check_effort(profile, effort)
    if effort is None:
        return {}
    if effort == "none":
        return {"thinking": {"type": profile.off}}
    return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}


def converse_reasoning(profile: BedrockProfile, reasoning: ReasoningConfig, *, max_tokens: int | None,
                       temperature: float | None) -> dict[str, Any]:
    if profile.family == "claude":
        return claude_thinking(profile, reasoning, max_tokens)
    effort = effort_only(profile, reasoning)
    if effort is None:
        return {}
    if profile.family == "gpt":
        return {"reasoning": {"effort": effort}}
    if profile.family == "nova":
        if effort == "none":
            return {"reasoningConfig": {"type": "disabled"}}
        if effort == "high" and (temperature is not None or max_tokens is not None):
            raise ValidationError('Nova 2 reasoning effort "high" cannot be combined with temperature or max_tokens.')
        return {"reasoningConfig": {"type": "enabled", "maxReasoningEffort": effort}}
    return {"reasoning_effort": effort}
