"""Route third-party Vertex model IDs to the endpoint that serves them."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Literal

from .._http import Fetcher
from ..errors import ConfigurationError, UnsupportedFeatureError, ValidationError
from ..types import AgentCapabilities, ModelCapabilities, ModelGenerateInput
from ._chat_completions import chat_messages
from ._model_families import gpt6_base, gpt6_kind
from ._stateless_responses import ResponsesProfile, StatelessResponsesModel
from ._vertex_chat import (
    GEMMA_MAAS_CAPABILITIES,
    GEMMA_MAAS_MODEL,
    MISTRAL_VERTEX_MODELS,
    VERTEX_MAAS_TEXT_CAPABILITIES,
    VERTEX_MAAS_TEXT_MODELS,
    VertexChatLanguageModel,
    _body,
    resolve_maas_model,
)
from ._vertex_claude import (
    VertexClaudeGroundedModel,
    VertexClaudeLanguageModel,
    claude_capabilities,
    claude_grounded_model,
    claude_locations,
)
from ._vertex_native import resource_url
from .openai_compat import _validate_openai_response_body

_LEGACY = VERTEX_MAAS_TEXT_MODELS | MISTRAL_VERTEX_MODELS | {GEMMA_MAAS_MODEL}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]*")
_GPT = re.compile(r"gpt-(\d+)(?:\.\d+)?(?:-.+)?")

DEEPSEEK_MODELS = ("deepseek-ai/deepseek-v4.1-flash-maas", "deepseek-ai/deepseek-v4.1-flash-1017-maas")
GROK_MODELS = {
    "xai/grok-4.7": ("global", "us"), "xai/grok-4.6": ("global", "us"), "xai/grok-4.3": ("global",),
    "xai/grok-4.20-reasoning": ("global",), "xai/grok-4.20-non-reasoning": ("global",),
}
MUSE_MODELS = ("muse-wonder-1.0", "muse-spark-1.3", "muse-ember-1.1", "muse-ember-1.0")
GPT_MODELS = ("gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna")
GPT_PREVIEW_MODELS = ("gpt-6-astra", "gpt-6.1-sol")
_KNOWN = {model.split("/", 1)[1]: model for model in (*DEEPSEEK_MODELS, *GROK_MODELS)}
_BARE_PREFIXES = (("claude-", "anthropic"), ("grok-", "xai"), ("muse-", "meta"), ("gpt-", "openai"))

_RESPONSES_CAPABILITIES = replace(
    GEMMA_MAAS_CAPABILITIES, parallel_tool_calls=True, reasoning=True,
    agent_capabilities=AgentCapabilities(support_tier="tier-b", tool_choice_none=True),
)
_MUSE_EFFORTS = ("minimal", "low", "medium", "high", "xhigh")
_OPENAI_HOSTED = ("web_search", "file_search", "code_interpreter", "mcp", "image_generation")


@dataclass(frozen=True)
class PartnerRoute:
    kind: Literal["claude", "chat", "responses"]
    publisher: str
    model: str
    locations: tuple[str, ...] = ()

    @property
    def model_id(self) -> str:
        return f"{self.publisher}/{self.model}"


def _split(model_id: str) -> tuple[str, str] | None:
    parts = model_id.split("/")
    if len(parts) == 4 and parts[0] == "publishers" and parts[2] == "models":
        parts = [parts[1], parts[3]]
    if len(parts) == 2:
        return parts[0], parts[1]
    if len(parts) == 1:
        if model_id in _KNOWN:
            publisher, model = _KNOWN[model_id].split("/")
            return publisher, model
        for prefix, publisher in _BARE_PREFIXES:
            if model_id.startswith(prefix):
                return publisher, model_id
    return None


def google_model_id(model_id: str) -> str:
    """Accept ``google/<model>`` and ``models/<model>`` for Google models."""
    route = _split(model_id)
    if route is None:
        return model_id
    if route[0] in ("google", "models") and not route[1].endswith("-maas"):
        return route[1]
    return "/".join(route) if "/".join(route) in _LEGACY else model_id


def partner_route(model_id: str) -> PartnerRoute | None:
    """Return the partner route for an ID, or None when Gemini serves it."""
    if resolve_maas_model(google_model_id(model_id)) in _LEGACY:
        return None
    split = _split(model_id)
    if split is None:
        return None
    publisher, model = split
    full = f"{publisher}/{model}"
    if publisher in ("google", "models") and not model.endswith("-maas"):
        return None
    if not (_ID.fullmatch(publisher) and _ID.fullmatch(model)):
        raise ValidationError(f'Invalid Vertex model ID "{model_id}".')
    if publisher == "anthropic":
        return PartnerRoute("claude", publisher, model, claude_locations(model))
    if publisher == "xai":
        return PartnerRoute("chat", publisher, model, GROK_MODELS.get(full, ()))
    if publisher == "meta" and model.startswith("muse-"):
        return PartnerRoute("responses", publisher, model, ("global",))
    if publisher == "openai" and not model.endswith("-maas") and not model.startswith("gpt-oss"):
        match = _GPT.fullmatch(model)
        if match is None or int(match[1]) < 6 or gpt6_kind(model) in ("domain", "restricted") or "cyber" in model.split("-"):
            raise UnsupportedFeatureError(
                f'Vertex does not serve "{full}". OpenAI partner models are general GPT-6 and later models.'
            )
        return PartnerRoute("responses", publisher, model, ("global", "us"))
    if model.endswith("-maas"):
        return PartnerRoute("chat", publisher, model, ("global",) if full in DEEPSEEK_MODELS else ())
    raise UnsupportedFeatureError(
        f'Vertex has no managed route for "{model_id}". Use a "<publisher>/<model>-maas" ID, an Anthropic, '
        'xAI, Meta Muse, or OpenAI partner model, or native.model_garden().language_model(..., endpoint=...) '
        "for a deployed endpoint."
    )


def _check_openai(body: dict[str, Any]) -> None:
    if body.get("service_tier") == "flex":
        raise UnsupportedFeatureError("OpenAI models on Vertex do not support flex processing.")
    if body.get("multi_agent") is not None:
        raise UnsupportedFeatureError("OpenAI models on Vertex do not expose multi-agent mode through this adapter.")
    for tool in body.get("tools") or []:
        if isinstance(tool, dict) and str(tool.get("type", "")).startswith(_OPENAI_HOSTED):
            raise UnsupportedFeatureError(f'OpenAI models on Vertex do not support the hosted "{tool["type"]}" tool.')
    _validate_openai_response_body(body)


def _responses_profile(route: PartnerRoute) -> ResponsesProfile:
    if route.publisher == "meta":
        efforts = (*_MUSE_EFFORTS, "max") if route.model.startswith("muse-ember") or route.model not in MUSE_MODELS else _MUSE_EFFORTS
        return ResponsesProfile("vertex:meta", f"Vertex {route.model_id}", efforts=efforts, auto_tool_choice_only=True)
    later = gpt6_kind(route.model) is not None and gpt6_base(route.model) != "gpt-6.1-terra"
    return ResponsesProfile(
        "vertex:openai", f"Vertex {route.model_id}", developer_role=later,
        commentary_phase=False, validate=_check_openai,
    )


def partner_capabilities(route: PartnerRoute) -> ModelCapabilities:
    if route.kind == "claude":
        return claude_capabilities(route.model)
    if route.kind == "responses":
        if route.publisher == "meta":
            return replace(_RESPONSES_CAPABILITIES, agent_capabilities=AgentCapabilities(support_tier="tier-b"))
        return replace(_RESPONSES_CAPABILITIES, files=True)
    return chat_capabilities(route.model_id) or VERTEX_MAAS_TEXT_CAPABILITIES


def chat_capabilities(model_id: str) -> ModelCapabilities | None:
    """Capabilities of a profiled partner Chat Completions model."""
    if model_id in DEEPSEEK_MODELS or model_id in GROK_MODELS:
        return GEMMA_MAAS_CAPABILITIES
    return None


def resolve_chat_model(model_id: str) -> str:
    return _KNOWN.get(model_id, model_id)


class VertexPartnerChatModel(VertexChatLanguageModel):
    """Chat Completions for newer partner models, with inline image encoding."""

    def _build_body(self, input: ModelGenerateInput, stream: bool) -> dict[str, Any]:
        if input.tools and not self.capabilities.tools:
            raise UnsupportedFeatureError(
                f'Vertex has no tool profile for "{self.model_id}". Declare verified capabilities with '
                "native.model_garden().language_model(..., capabilities=...)."
            )
        body = _body(self.model_id, input, stream)
        body["messages"] = chat_messages(input.messages, "vertex")
        return body


def _check_location(route: PartnerRoute, location: str | None, express: bool) -> None:
    if express:
        raise ConfigurationError(f"{route.model_id} requires a standard Vertex project configuration.")
    if location is not None and route.locations and location not in route.locations:
        raise ConfigurationError(f'Vertex {route.model_id} requires location {" or ".join(route.locations)}.')


def partner_language_model(route: PartnerRoute, *, base_url: str, fetch: Fetcher, location: str | None,
                           express: bool) -> VertexClaudeLanguageModel | VertexPartnerChatModel | StatelessResponsesModel:
    _check_location(route, location, express)
    base = base_url.rstrip("/")
    capabilities = partner_capabilities(route)
    if route.kind == "claude":
        return VertexClaudeLanguageModel(route.model_id, route.model, base, fetch, capabilities)
    if route.kind == "chat":
        return VertexPartnerChatModel(model_id=route.model_id, base_url=f"{base}/endpoints/openapi", fetch=fetch, capabilities=capabilities)
    return StatelessResponsesModel(
        provider="vertex", model_id=route.model_id, wire_model=route.model,
        url=resource_url(base, f"publishers/{route.publisher}/v1/responses"),
        fetch=fetch, capabilities=capabilities, profile=_responses_profile(route),
    )


def partner_grounded_model(model_id: str, *, base_url: str, fetch: Fetcher, location: str | None,
                           express: bool) -> VertexClaudeGroundedModel | None:
    route = partner_route(model_id)
    if route is None:
        if resolve_maas_model(google_model_id(model_id)) in _LEGACY:
            raise UnsupportedFeatureError(f'Vertex model "{model_id}" does not support grounded generation.')
        return None
    if route.kind != "claude":
        raise UnsupportedFeatureError(f'Vertex model "{route.model_id}" does not support grounded generation.')
    _check_location(route, location, express)
    return claude_grounded_model(route.model_id, route.model, base_url.rstrip("/"), fetch)


def claude_count_model(model_id: str) -> str | None:
    route = partner_route(model_id)
    if route is None:
        if resolve_maas_model(google_model_id(model_id)) in _LEGACY:
            raise UnsupportedFeatureError(f'Vertex model "{model_id}" does not support token counting.')
        return None
    if route.kind != "claude":
        raise UnsupportedFeatureError(f'Vertex model "{route.model_id}" does not support token counting.')
    return route.model


def declared_target(base: str, target: str) -> str:
    """Return the ID that ``target`` takes on the route that serves ``base``.

    A bare target inherits the publisher of the base model. Targets that belong
    to another route are rejected, because the base contract cannot reach them.
    """
    parts = target.split("/")
    if len(parts) == 4 and parts[0] == "publishers" and parts[2] == "models":
        parts = [parts[1], parts[3]]
    if len(parts) == 1:
        known = _split(resolve_maas_model(target))
        publisher, model = known if known is not None else (None, target)
    elif len(parts) == 2:
        publisher, model = parts
    elif "/" in base:
        raise ConfigurationError(f'Invalid Vertex model ID "{target}".')
    else:
        return target
    mismatch = ConfigurationError(f'Model ID "{target}" is not served by the Vertex route of "{base}".')
    if "/" not in base:
        if publisher in ("google", "models") and not model.endswith("-maas"):
            return model
        if publisher is not None:
            raise mismatch
        return model
    base_publisher = base.split("/", 1)[0]
    if not _ID.fullmatch(model) or not _ID.fullmatch(publisher or base_publisher):
        raise ConfigurationError(f'Invalid Vertex model ID "{target}".')
    full = f"{publisher or base_publisher}/{model}"
    if base in _LEGACY:
        if full in _LEGACY and (full in MISTRAL_VERTEX_MODELS) != (base in MISTRAL_VERTEX_MODELS):
            raise mismatch
        if full not in _LEGACY and publisher is not None and _route_kind(full) in ("claude", "responses"):
            raise mismatch
        return full
    if full in _LEGACY or (publisher or base_publisher) != base_publisher:
        raise mismatch
    return full


def _route_kind(model_id: str) -> str | None:
    try:
        route = partner_route(model_id)
    except (UnsupportedFeatureError, ValidationError):
        return None
    return route.kind if route is not None else None
