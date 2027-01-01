"""Beta APIs for declaring model capabilities and base models per ID.

Use ``with_model_profiles`` to tell a provider which model sits behind an opaque
deployment name, or to correct the capabilities the SDK assumes for an ID. These
symbols live only in this namespace and follow the Beta compatibility policy.
"""

from __future__ import annotations

import copy
import re
from collections.abc import AsyncIterable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from types import MappingProxyType
from typing import Any, TypeVar, cast, get_args

from ._http import Fetcher, ResponseLike
from .errors import ConfigurationError, UnsupportedFeatureError, ValidationError
from .catalog import default_model_catalog
from .types import (
    AgentCapabilities,
    AgentSupportTier,
    GenerateResult,
    GroundedGenerateResult,
    GroundedLanguageModel,
    GroundedModelGenerateInput,
    LanguageModel,
    ModelCapabilities,
    ModelGenerateInput,
    StreamEvent,
)
from .providers import _gemini_4 as g4
from .providers._bedrock_profiles import BedrockProfile, base_model_id
from .providers._model_families import gpt6_kind, is_later_gemini
from .providers._openai_gpt6 import OpenAIGpt6LanguageModel
from .providers._vertex_partner import declared_target
from .providers.base import ProviderAdapter, ProviderBundle
from .providers.openai_compat import OpenAICompatibleGroundedLanguageModel

_CAPABILITIES = tuple(f.name for f in fields(ModelCapabilities) if f.name != "agent_capabilities")
_AGENT_FLAGS = tuple(
    f.name for f in fields(AgentCapabilities) if f.name not in ("support_tier", "hosted_tool_provider_aliases")
)
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_TOOL_DEPENDENTS = ("tool_choice", "parallel_tool_calls")
_RESTRICTED = ("tools", *_TOOL_DEPENDENTS, "vision", "files", "web_search")
_PART_FLAGS = (
    ("vision", ("image",), "image inputs"),
    ("files", ("file",), "file inputs"),
    ("tools", ("tool-call", "tool-result"), "tool calling"),
)
_UNSAFE_PATH = re.compile(r"[?#\s\\]|://|(^|/)\.\.?(/|$)")

_InputT = TypeVar("_InputT", ModelGenerateInput, GroundedModelGenerateInput)
_ProviderT = TypeVar("_ProviderT", ProviderBundle, ProviderAdapter)


def _flags(value: Any, allowed: tuple[str, ...], label: str) -> dict[str, bool]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"ModelProfile {label} must be a mapping of names to booleans.")
    for name, flag in value.items():
        if name not in allowed:
            raise ConfigurationError(f'Unknown ModelProfile {label} entry "{name}". Use one of: {", ".join(allowed)}.')
        if not isinstance(flag, bool):
            raise ConfigurationError(f'ModelProfile {label}["{name}"] must be a boolean.')
    return dict(value)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelProfile:
    """What an application declares about one model ID.

    ``base_model`` selects the request contract of a model the SDK knows while
    requests keep going to the declared ID. ``capabilities`` and
    ``agent_capabilities`` override individual ``ModelCapabilities`` and
    ``AgentCapabilities`` fields. The remaining fields add local limits.
    """

    base_model: str | None = None
    capabilities: Mapping[str, bool] = field(default_factory=dict)
    agent_capabilities: Mapping[str, Any] = field(default_factory=dict)
    reasoning_efforts: Sequence[str] | None = None
    max_output_tokens: int | None = None
    supports_temperature: bool | None = None

    def __post_init__(self) -> None:
        if self.base_model is not None and (not isinstance(self.base_model, str) or not self.base_model.strip()):
            raise ConfigurationError("ModelProfile base_model must be a non-empty model ID.")
        capabilities = _flags(self.capabilities, _CAPABILITIES, "capabilities")
        if not isinstance(self.agent_capabilities, Mapping):
            raise ConfigurationError("ModelProfile agent_capabilities must be a mapping.")
        agent = dict(self.agent_capabilities)
        tier = agent.pop("support_tier", None)
        agent_flags: dict[str, Any] = _flags(agent, _AGENT_FLAGS, "agent_capabilities")
        if "support_tier" in self.agent_capabilities:
            if tier not in get_args(AgentSupportTier):
                raise ConfigurationError('ModelProfile support_tier must be "tier-a", "tier-b" or "tier-c".')
            agent_flags["support_tier"] = tier
        efforts = self.reasoning_efforts
        if efforts is not None:
            if isinstance(efforts, str) or not isinstance(efforts, Sequence) or not efforts:
                raise ConfigurationError("ModelProfile reasoning_efforts must be a non-empty sequence.")
            unknown = [effort for effort in efforts if effort not in _EFFORTS]
            if unknown:
                raise ConfigurationError(f"Unknown reasoning effort {unknown[0]!r}. Use one of: {', '.join(_EFFORTS)}.")
            if capabilities.get("reasoning") is False:
                raise ConfigurationError("ModelProfile reasoning_efforts conflicts with reasoning=False.")
            capabilities["reasoning"] = True
            object.__setattr__(self, "reasoning_efforts", tuple(efforts))
        limit = self.max_output_tokens
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise ConfigurationError("ModelProfile max_output_tokens must be a positive integer.")
        if self.supports_temperature is not None and not isinstance(self.supports_temperature, bool):
            raise ConfigurationError("ModelProfile supports_temperature must be a boolean.")
        object.__setattr__(self, "capabilities", MappingProxyType(capabilities))
        object.__setattr__(self, "agent_capabilities", MappingProxyType(agent_flags))

    def __reduce__(self) -> Any:
        return (_restore_profile, ({
            **{f.name: getattr(self, f.name) for f in fields(self)},
            "capabilities": dict(self.capabilities),
            "agent_capabilities": dict(self.agent_capabilities),
        },))


def _restore_profile(values: dict[str, Any]) -> ModelProfile:
    return ModelProfile(**values)


def _rewrite(body: Any, base: str, target: str) -> Any:
    if not isinstance(body, dict):
        return body
    for key in ("model", "modelId"):
        if body.get(key) == base:
            return {**body, key: target}
    return body


def _retarget_fetch(fetch: Fetcher, base: str, target: str, *, raw_predict: bool, wire: str | None = None) -> Fetcher:
    base_path, target_path = f"/models/{base}:", f"/models/{target}:"
    if raw_predict:
        if "/" not in target:
            raise ConfigurationError(f'Model ID "{target}" must use the publisher/model form of "{base}".')
        base_publisher, base_name = base.split("/", 1)
        target_publisher, target_name = target.split("/", 1)
        base_path = f"/publishers/{base_publisher}/models/{base_name}:"
        target_path = f"/publishers/{target_publisher}/models/{target_name}:"
        base, target = base_name.split("@", 1)[0], target_name.split("@", 1)[0]
    elif wire is not None:
        # Claude and Responses on Vertex send the bare model name.
        wire_target = target.split("/", 1)[-1] if wire != base else target
        base_path, target_path = f"/models/{wire}:", f"/models/{wire_target}:"
        base, target = wire, wire_target

    async def send(url: str, **kwargs: Any) -> ResponseLike:
        if base_path in url:
            if _UNSAFE_PATH.search(target):
                raise ConfigurationError(f'Model ID "{target}" cannot be used in a request path.')
            head, _, tail = url.rpartition(base_path)
            url = head + target_path + tail
        if "json_body" in kwargs:
            kwargs["json_body"] = _rewrite(kwargs["json_body"], base, target)
        return await fetch(url, **kwargs)

    return cast(Fetcher, send)


class _RetargetedClient:
    """Bedrock Converse client proxy."""

    def __init__(self, client: Any, base: str, target: str) -> None:
        self._client, self._base, self._target = client, base, target

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._client, name)
        if name not in ("converse", "converse_stream") or not callable(attribute):
            return attribute
        return lambda payload: attribute(_rewrite(payload, self._base, self._target))


def _children(model: Any) -> list[str]:
    return [name for name in ("responses_model", "chat_model", "chat") if hasattr(model, name)]


def _scope_bedrock_replay(model: Any, scope: str) -> None:
    """Tag Bedrock reasoning with the declared target, so targets sharing a base stay apart."""
    profile: Any = getattr(model, "profile", None)
    if isinstance(profile, BedrockProfile):
        model.profile = replace(profile, model=scope)
    elif hasattr(profile, "route"):
        model.profile = replace(profile, route=f"bedrock:{scope}")


def _rebind(source: Any, target: str | None, enabled: Mapping[str, bool]) -> Any:
    """Copy an adapter model, pointing its transport at ``target`` and enabling flags."""
    model: Any = source
    if not is_dataclass(source) or isinstance(source, type):
        if target is not None:
            raise UnsupportedFeatureError(f'Provider "{model.provider}" models do not support base_model.')
        return model
    clone: Any = copy.copy(model)
    for name in _children(model):
        setattr(clone, name, _rebind(getattr(model, name), target, enabled))
    if target is not None and model.provider == "vertex":
        target = declared_target(model.model_id, target)
    if target is not None and target != model.model_id:
        if hasattr(model, "fetch"):
            clone.fetch = _retarget_fetch(
                model.fetch, model.model_id, target, raw_predict=bool(getattr(model, "raw_predict", False)),
                wire=getattr(model, "wire_model", None),
            )
        elif hasattr(model, "client"):
            clone.client = _RetargetedClient(model.client, model.model_id, target)
        elif not _children(model):
            raise UnsupportedFeatureError(f'Provider "{model.provider}" models do not support base_model.')
        if model.provider == "bedrock":
            _scope_bedrock_replay(clone, base_model_id(target))
    if enabled:
        clone.capabilities = replace(model.capabilities, **enabled)
    return clone


def _merge(base: ModelCapabilities, profile: ModelProfile, *, general: ModelCapabilities | None = None) -> ModelCapabilities:
    flags: dict[str, Any] = dict(profile.capabilities)
    agent = base.agent_capabilities
    if general is not None:
        if flags.get("tools"):
            flags = {**{name: getattr(general, name) for name in _TOOL_DEPENDENTS}, **flags}
            agent = general.agent_capabilities
    if flags.get("tools") is False:
        flags = {**dict.fromkeys(_TOOL_DEPENDENTS, False), **flags}
    if profile.agent_capabilities:
        agent = replace(agent or AgentCapabilities(), **profile.agent_capabilities)
    return replace(base, agent_capabilities=agent, **flags)


class _DeclaredGrounding(OpenAICompatibleGroundedLanguageModel):
    _declared_web_search = True


def _restricted(model: Any) -> bool:
    return model.provider == "openai" and gpt6_kind(model.model_id) == "restricted"


def _lifts_restriction(profile: ModelProfile) -> bool:
    return any(profile.capabilities.get(name) for name in _RESTRICTED) or any(
        profile.agent_capabilities.get(name) for name in _AGENT_FLAGS
    )


def _uses_declared_levels(model: Any, profile: ModelProfile) -> bool:
    """Opaque Gemini IDs have no effort mapping until the caller declares one."""
    model_id = model.model_id
    return (
        profile.reasoning_efforts is not None and hasattr(model, "_url") and model.provider in ("gemini", "vertex")
        and model_id not in g4.THINKING_LEVELS and model_id not in g4.CYBER_THINKING_LEVELS
        and not model_id.startswith("gemini-3") and not is_later_gemini(model_id)
    )


class _Declared:
    def __init__(self, model_id: str, profile: ModelProfile, inner: Any, capabilities: ModelCapabilities) -> None:
        self.provider: str = inner.provider
        self.model_id = model_id
        self.capabilities = capabilities
        # Read by gateway routing.
        self._declared_profile = profile
        self._inner = inner
        self._declared_levels = _uses_declared_levels(inner, profile)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(provider={self.provider!r}, model_id={self.model_id!r})"

    def _unsupported(self, what: str) -> UnsupportedFeatureError:
        return UnsupportedFeatureError(f'Model "{self.provider}/{self.model_id}" does not support {what}.')

    def _check(self, input: _InputT) -> _InputT:
        profile = self._declared_profile
        for name, kinds, label in _PART_FLAGS:
            if profile.capabilities.get(name) is False and any(
                part.type in kinds for message in input.messages for part in message.parts
            ):
                raise self._unsupported(label)
        if profile.supports_temperature is False and input.temperature is not None:
            raise self._unsupported("temperature")
        limit = profile.max_output_tokens
        if limit is not None and input.max_tokens is not None and input.max_tokens > limit:
            raise ValidationError(f'Model "{self.provider}/{self.model_id}" max_tokens cannot exceed {limit}.')
        options = input.provider_options
        if options and "model" in options and self._inner.model_id != self.model_id:
            raise ValidationError("provider_options.model cannot override a model with a declared base_model.")
        reasoning = input.reasoning
        if reasoning is None:
            return input
        if profile.capabilities.get("reasoning") is False:
            raise self._unsupported("reasoning")
        effort = reasoning.effort
        if effort is None or profile.reasoning_efforts is None:
            return input
        if effort not in profile.reasoning_efforts:
            raise self._unsupported(f'reasoning effort "{effort}" (declared: {", ".join(profile.reasoning_efforts)})')
        if not self._declared_levels:
            return input
        if reasoning.budget_tokens is not None:
            raise self._unsupported("reasoning.budget_tokens together with a declared effort")
        options = dict(options or {})
        config = dict(options.pop("generation_config", None) or {})
        config.update(options.get("generationConfig") or {})
        config["thinkingConfig"] = {**(config.get("thinkingConfig") or {}), "thinkingLevel": effort}
        return replace(input, reasoning=None, provider_options={**options, "generationConfig": config})


class _DeclaredLanguageModel(_Declared):
    def _prepare(self, input: ModelGenerateInput) -> ModelGenerateInput:
        flags = self._declared_profile.capabilities
        if input.tools and flags.get("tools") is False:
            raise self._unsupported("tools")
        if input.tool_choice is not None and not self.capabilities.tool_choice and (
            "tool_choice" in flags or flags.get("tools") is False
        ):
            raise self._unsupported("tool choice")
        structured = input.structured_output
        if structured is not None and structured.mode == "native" and flags.get("structured_output") is False:
            raise self._unsupported("native structured output")
        return self._check(input)

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        return await self._inner.generate(self._prepare(input))

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        if self._declared_profile.capabilities.get("streaming") is False:
            raise ValidationError(f'Model "{self.provider}/{self.model_id}" does not support streaming.')
        return await self._inner.stream(self._prepare(input))


class _DeclaredGroundedModel(_Declared):
    async def generate(self, input: GroundedModelGenerateInput) -> GroundedGenerateResult:
        if self._declared_profile.capabilities.get("web_search") is False:
            raise self._unsupported("web search")
        return await self._inner.generate(self._check(input))


def _enabled(capabilities: ModelCapabilities, base: ModelCapabilities) -> dict[str, bool]:
    return {name: True for name in _CAPABILITIES if getattr(capabilities, name) and not getattr(base, name)}


def _language_model(factory: Callable[[str], LanguageModel], model_id: str, profile: ModelProfile) -> LanguageModel:
    inner: Any = factory(profile.base_model or model_id)
    general = None
    lift = isinstance(inner, OpenAIGpt6LanguageModel) and _restricted(inner) and _lifts_restriction(profile)
    if lift:
        general = factory("gpt-6.2-sol").capabilities
    capabilities = _merge(inner.capabilities, profile, general=general)
    clone = _rebind(inner, model_id if profile.base_model else None, _enabled(capabilities, inner.capabilities))
    if lift:
        clone = copy.copy(clone) if clone is inner else clone
        clone._kind_override = "general"
    return _DeclaredLanguageModel(model_id, profile, clone, capabilities)


def _grounded_model(
    factory: Callable[[str], GroundedLanguageModel], model_id: str, profile: ModelProfile,
) -> GroundedLanguageModel:
    inner: Any = factory(profile.base_model or model_id)
    base = inner.capabilities
    if isinstance(inner, OpenAICompatibleGroundedLanguageModel) and _restricted(inner):
        if profile.capabilities.get("web_search"):
            inner = _DeclaredGrounding(**{f.name: getattr(inner, f.name) for f in fields(inner) if f.init})
    capabilities = _merge(base, profile)
    clone = _rebind(inner, model_id if profile.base_model else None, _enabled(capabilities, base))
    return _DeclaredGroundedModel(model_id, profile, clone, capabilities)


def _coerce(model_id: str, value: Any) -> ModelProfile:
    if not isinstance(model_id, str) or not model_id.strip():
        raise ConfigurationError("Model profile keys must be non-empty model IDs.")
    if isinstance(value, str):
        return ModelProfile(base_model=value)
    if isinstance(value, ModelProfile):
        return value
    raise ConfigurationError(f'Profile for "{model_id}" must be a ModelProfile or a base model ID.')


def with_model_profiles(
    provider: _ProviderT,
    profiles: Mapping[str, ModelProfile | str],
    *,
    unknown: ModelProfile | None = None,
) -> _ProviderT:
    """Return a copy of ``provider`` that applies per-ID profiles.

    Keys are the model or deployment IDs sent to the provider. A string value is
    shorthand for ``ModelProfile(base_model=...)``. ``unknown`` applies to IDs
    that have no profile and are absent from the default model catalog.
    """
    if not isinstance(provider, (ProviderBundle, ProviderAdapter)):
        raise ConfigurationError("with_model_profiles expects a provider created by a create_* factory.")
    if not isinstance(profiles, Mapping):
        raise ConfigurationError("profiles must map model IDs to ModelProfile values.")
    if unknown is not None and not isinstance(unknown, ModelProfile):
        raise ConfigurationError("unknown must be a ModelProfile.")
    declared = {model_id: _coerce(model_id, value) for model_id, value in profiles.items()}
    native = provider.native if isinstance(provider, ProviderBundle) else provider

    def lookup(model_id: str) -> ModelProfile | None:
        profile = declared.get(model_id)
        if profile is None and unknown is not None and model_id:
            if default_model_catalog.find(cast(Any, native.name), model_id) is None:
                return unknown
        return profile

    language, grounded = native.language_model_factory, native.grounded_language_model_factory

    def language_model(model_id: str) -> LanguageModel:
        profile = lookup(model_id)
        return language(model_id) if profile is None else _language_model(language, model_id, profile)

    def grounded_model(model_id: str) -> GroundedLanguageModel:
        assert grounded is not None
        profile = lookup(model_id)
        return grounded(model_id) if profile is None else _grounded_model(grounded, model_id, profile)

    adapter = replace(
        native,
        language_model_factory=language_model,
        grounded_language_model_factory=grounded_model if grounded is not None else None,
    )
    if isinstance(provider, ProviderBundle):
        return cast(_ProviderT, replace(
            provider, native=adapter, portable=replace(provider.portable, native_adapter=adapter),
        ))
    return cast(_ProviderT, adapter)


__all__ = ["ModelProfile", "with_model_profiles"]
