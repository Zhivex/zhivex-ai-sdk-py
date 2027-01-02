"""Gateway routing, scoring and capability checks."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Any, Literal

from ._gateway_contracts import GatewayConfig as GatewayConfig
from ._gateway_contracts import GatewayMessage as GatewayMessage
from ._gateway_contracts import GatewayModelTarget as GatewayModelTarget
from ._gateway_contracts import GatewayProviderId as GatewayProviderId
from ._gateway_contracts import GatewayRouteDecision as GatewayRouteDecision
from ._gateway_contracts import GatewayRouteTargetEvidence as GatewayRouteTargetEvidence
from ._gateway_contracts import GatewayRoutingMode as GatewayRoutingMode
from ._gateway_contracts import GatewayTaskIntent as GatewayTaskIntent
from ._gateway_contracts import _GatewayCostResolution as _GatewayCostResolution
from .catalog import ModelCatalogEntry
from .providers.base import resolve_provider_adapter
from .providers.deepseek import DEEPSEEK_VISION_MODELS
from .types import ModelMessage

# Claude 3 and later accept images, in both "claude-3-5-sonnet" and "claude-sonnet-5" forms.
_BEDROCK_VISION_CLAUDE = re.compile(r"claude-(?:[a-z]+-)?(?:[3-9]|[1-9]\d)(?!\d)")

def supports_vision_input(provider: GatewayProviderId, model_id: str) -> bool:
    model = model_id.lower()
    if provider == "gemini":
        return "embedding" not in model
    if provider == "bedrock":
        return "nova" in model or _BEDROCK_VISION_CLAUDE.search(model) is not None
    if provider == "deepseek":
        return model in DEEPSEEK_VISION_MODELS
    return True


def _messages_require_vision(messages: list[GatewayMessage]) -> bool:
    return any(message.images for message in messages)


def _find_catalog_entry(
    config: GatewayConfig, target: GatewayModelTarget
) -> ModelCatalogEntry | None:
    if config.model_catalog is None:
        return None
    try:
        return config.model_catalog.find(target.provider, target.model_id)
    except Exception:
        return None


_MODEL_CAPABILITY_FIELDS = (
    "streaming",
    "tools",
    "structured_output",
    "json_mode",
    "tool_choice",
    "parallel_tool_calls",
    "vision",
    "files",
    "audio_input",
    "audio_output",
    "embeddings",
    "reasoning",
    "web_search",
    "realtime",
    "realtime_audio_input",
    "realtime_audio_output",
    "realtime_tools",
    "realtime_browser_tokens",
)

_CAPABILITY_ALIASES = {"structuredOutput": "structured_output", "jsonMode": "json_mode"}

def _catalog_capabilities(entry: ModelCatalogEntry) -> dict[str, bool]:
    capabilities: dict[str, bool] = {}
    if entry.capabilities is not None:
        capabilities.update(
            {
                name: bool(getattr(entry.capabilities, name))
                for name in _MODEL_CAPABILITY_FIELDS
            }
        )
    if entry.structured_output is not None:
        capabilities["structured_output"] = entry.structured_output
    if entry.parallel_tool_calls is not None:
        capabilities["parallel_tool_calls"] = entry.parallel_tool_calls
    return capabilities


def _target_supports_vision(
    adapter: Any, target: GatewayModelTarget, config: GatewayConfig
) -> bool:
    model = resolve_provider_adapter(adapter).language_model(target.model_id)
    capabilities = model.capabilities
    catalog_entry = _find_catalog_entry(config, target)
    declared = getattr(model, "_declared_profile", None)
    if declared is not None:
        if "vision" in declared.capabilities:
            return capabilities.vision
        if declared.base_model is not None:
            target = replace(target, model_id=declared.base_model)
            catalog_entry = _find_catalog_entry(config, target)
    if catalog_entry is not None:
        return (
            _catalog_capabilities(catalog_entry).get("vision") is True
            and capabilities.vision
        )
    return capabilities.vision and supports_vision_input(
        target.provider, target.model_id
    )


def gateway_messages_to_model_messages(
    messages: list[GatewayMessage], system_prompt: str | None = None
) -> list[ModelMessage]:
    mapped: list[ModelMessage] = []
    if system_prompt:
        from .messages import system

        mapped.append(system(system_prompt))
    from .types import ContentPart, ImagePart, TextPart

    for message in messages:
        parts: list[ContentPart] = [TextPart(text=message.content)]
        parts.extend(
            ImagePart(image=image.data_url, media_type=image.mime_type)
            for image in message.images
        )
        mapped.append(ModelMessage(role=message.role, parts=parts))
    return mapped


def create_route_decision(
    mode: GatewayRoutingMode,
    intent: GatewayTaskIntent,
    ordered_targets: list[GatewayModelTarget],
    *,
    config: GatewayConfig | None = None,
    required_capabilities: dict[str, bool] | None = None,
) -> GatewayRouteDecision:
    target_evidence = (
        [
            _target_routing_evidence(mode, intent, target, config)
            for target in ordered_targets
        ]
        if config is not None
        else []
    )
    cataloged = sum(item.scoring_source == "model_catalog" for item in target_evidence)
    legacy = len(target_evidence) - cataloged
    evidence_summary = (
        f" Catalog metadata used for {cataloged} target(s); legacy heuristics used for {legacy} uncataloged target(s)."
        if target_evidence
        else ""
    )
    return GatewayRouteDecision(
        mode=mode,
        intent=intent,
        ordered_targets=ordered_targets,
        reason=f"Primary target preserved first; fallbacks ordered by {mode} mode with {intent} intent.{evidence_summary}",
        target_evidence=target_evidence,
        required_capabilities=tuple(
            sorted(
                key
                for key, required in (required_capabilities or {}).items()
                if required is True
            )
        ),
    )


def _normalize_cost(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        return None
    return cost


def _resolve_target_cost(
    config: GatewayConfig, target: GatewayModelTarget
) -> _GatewayCostResolution:
    model_costs = config.model_costs_per_1k_tokens.get(target.provider, {})
    if target.model_id in model_costs:
        return _GatewayCostResolution(
            _normalize_cost(model_costs[target.model_id]), "model_override"
        )

    catalog_entry = _find_catalog_entry(config, target)

    if catalog_entry is not None:
        canonical_model_id = getattr(catalog_entry, "model_id", None)
        if isinstance(canonical_model_id, str) and canonical_model_id in model_costs:
            return _GatewayCostResolution(
                _normalize_cost(model_costs[canonical_model_id]), "model_override"
            )
        catalog_cost = getattr(catalog_entry, "cost_per_1k_tokens", None)
        if catalog_cost is not None:
            return _GatewayCostResolution(
                _normalize_cost(catalog_cost), "model_catalog"
            )
        schedule = getattr(catalog_entry, "pricing", None)
        pricing = schedule.for_date() if schedule is not None else None
        if pricing is not None:
            routing_cost = _normalize_cost(pricing._window_cost_per_1k_tokens())
            if routing_cost is not None:
                return _GatewayCostResolution(
                    routing_cost,
                    "model_catalog",
                    currency=pricing.currency,
                    pricing_source_url=pricing.source_url,
                    effective_from=pricing.effective_from,
                    effective_until=pricing.effective_until,
                )

    if target.provider in config.provider_costs_per_1k_tokens:
        return _GatewayCostResolution(
            _normalize_cost(config.provider_costs_per_1k_tokens[target.provider]),
            "provider_default",
        )
    return _GatewayCostResolution(None, "unknown")


def _score_target(
    mode: GatewayRoutingMode,
    intent: GatewayTaskIntent,
    target: GatewayModelTarget,
    config: GatewayConfig,
) -> float:
    catalog_entry = _find_catalog_entry(config, target)
    local_boost = -2 if target.provider == "ollama" else 0
    if catalog_entry is not None:
        recommendations = set(catalog_entry.recommended_for)
        quality_boost = (
            2
            if "reasoning" in recommendations
            else (1 if "chat" in recommendations else 0)
        )
        speed_boost = 2 if "speed" in recommendations else 0
        reasoning_boost = 2 if "reasoning" in recommendations else 0
        tools_boost = 2 if "tools" in recommendations else 0
    else:
        model = target.model_id.lower()
        quality_boost = 2 if ("pro" in model or "claude" in model) else 0
        speed_boost = 2 if ("flash" in model or "lite" in model) else 0
        reasoning_boost = 2 if ("pro" in model or "claude" in model) else 0
        tools_boost = 0
    availability_penalty = (
        {
            "stable": 0.0,
            "preview": 0.5,
            "limited": 1.0,
            "deprecated": 3.0,
            "retired": 100.0,
        }.get(catalog_entry.availability, 0.0)
        if catalog_entry is not None
        else 0.0
    )
    cost_penalty = _resolve_target_cost(config, target).cost_per_1k_tokens or 0
    latency_penalty = config.latency_bias_ms.get(target.provider, 0) / 100
    intent_boost = (
        reasoning_boost
        if intent == "reasoning"
        else tools_boost
        if intent == "tool-heavy"
        else 0
    )
    if mode == "speed":
        return speed_boost + local_boost - latency_penalty - availability_penalty
    if mode == "quality":
        return quality_boost + intent_boost - cost_penalty - availability_penalty
    return (
        speed_boost
        + quality_boost
        + local_boost
        + intent_boost
        - cost_penalty
        - latency_penalty
        - availability_penalty
    )


def _target_routing_evidence(
    mode: GatewayRoutingMode,
    intent: GatewayTaskIntent,
    target: GatewayModelTarget,
    config: GatewayConfig,
) -> GatewayRouteTargetEvidence:
    catalog_entry = _find_catalog_entry(config, target)
    cost = _resolve_target_cost(config, target)
    return GatewayRouteTargetEvidence(
        provider=target.provider,
        model_id=target.model_id,
        canonical_model_id=catalog_entry.model_id
        if catalog_entry is not None
        else None,
        scoring_source="model_catalog"
        if catalog_entry is not None
        else "legacy_heuristic",
        score=_score_target(mode, intent, target, config),
        recommended_for=tuple(catalog_entry.recommended_for)
        if catalog_entry is not None
        else (),
        capabilities=_catalog_capabilities(catalog_entry)
        if catalog_entry is not None
        else {},
        availability=catalog_entry.availability if catalog_entry is not None else None,
        cost_per_1k_tokens=cost.cost_per_1k_tokens,
        cost_source=cost.source,
        pricing_currency=cost.currency,
        pricing_source_url=cost.pricing_source_url,
        pricing_effective_from=cost.effective_from,
        pricing_effective_until=cost.effective_until,
    )


def _order_targets(
    mode: GatewayRoutingMode,
    intent: GatewayTaskIntent,
    primary: GatewayModelTarget,
    fallbacks: list[GatewayModelTarget],
    config: GatewayConfig,
) -> list[GatewayModelTarget]:
    ordered: list[GatewayModelTarget] = [primary]
    seen: set[tuple[str, str]] = {(primary.provider, primary.model_id)}
    ranked_fallbacks: list[GatewayModelTarget] = []
    for target in fallbacks:
        key = (target.provider, target.model_id)
        if key in seen:
            continue
        seen.add(key)
        ranked_fallbacks.append(target)
    ranked_fallbacks.sort(
        key=lambda target: _score_target(mode, intent, target, config), reverse=True
    )
    ordered.extend(ranked_fallbacks)
    return ordered


def _supports_required_capabilities(
    adapter: Any,
    target: GatewayModelTarget,
    required: dict[str, bool] | None,
    config: GatewayConfig,
) -> bool:
    if not required:
        return True
    catalog_entry = _find_catalog_entry(config, target)
    declared = None
    if config.model_catalog is not None:
        model = resolve_provider_adapter(adapter).language_model(target.model_id)
        declared = getattr(model, "_declared_profile", None)
        if declared is not None and declared.base_model is not None:
            catalog_entry = _find_catalog_entry(config, replace(target, model_id=declared.base_model))
    catalog_capabilities = (
        _catalog_capabilities(catalog_entry) if catalog_entry is not None else None
    )
    if catalog_capabilities is not None and declared is not None:
        names = set(declared.capabilities)
        if "tools" in names:
            names.update(("tool_choice", "parallel_tool_calls"))
        catalog_capabilities.update({name: getattr(model.capabilities, name) for name in names})
    required_names = [
        _CAPABILITY_ALIASES.get(key, key)
        for key, value in required.items()
        if value is True
    ]
    if catalog_capabilities is not None and any(
        catalog_capabilities.get(capability) is not True
        for capability in required_names
    ):
        return False

    adapter_capabilities = (
        resolve_provider_adapter(adapter).language_model(target.model_id).capabilities
    )
    for capability in required_names:
        if getattr(adapter_capabilities, capability, None) is not True:
            return False
    return True


def _cost_budget_reason(
    config: GatewayConfig,
    max_cost: float | None,
    target: GatewayModelTarget,
) -> Literal["cost_unknown", "cost_exceeds_budget"] | None:
    if max_cost is None:
        return None
    effective_cost = _resolve_target_cost(config, target).cost_per_1k_tokens
    if effective_cost is None:
        return "cost_unknown"
    if not effective_cost <= max_cost:
        return "cost_exceeds_budget"
    return None


# Keep historical pickle paths and module identity.
for _moved in (
    supports_vision_input,
    _messages_require_vision,
    _find_catalog_entry,
    _catalog_capabilities,
    _target_supports_vision,
    gateway_messages_to_model_messages,
    create_route_decision,
    _normalize_cost,
    _resolve_target_cost,
    _score_target,
    _target_routing_evidence,
    _order_targets,
    _supports_required_capabilities,
    _cost_budget_reason,
):
    _moved.__module__ = "zhivex_ai.gateway"
del _moved
