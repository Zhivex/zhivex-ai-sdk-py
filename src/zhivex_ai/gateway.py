from __future__ import annotations

import asyncio
import math
import re
import time
from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal, TypeVar

from ._sse import is_truncated_stream_error
from ._streaming import Broadcast, OwnedStream, stream_activity
from .catalog import ModelAvailability, ModelCatalog, ModelCatalogEntry, RecommendedUse
from .errors import (
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    ValidationError,
    ZhivexAIError,
    redact_provider_error_body,
)
from .generate_object import _object_events, generate_object, stream_object
from .generate_text import generate_text, stream_text
from .messages import normalize_finish_reason
from .providers.base import resolve_provider_adapter
from .providers.deepseek import DEEPSEEK_VISION_MODELS
from .runtime import (
    current_execution_budget,
    execution_scope,
    retry_after_exceeds_limit,
    retry_delay_ms,
    retry_sleep,
)
from ._usage import usage_details
from .types import (
    FinishReason,
    ModelMessage,
    StreamErrorEvent,
    StreamObjectCompleteEvent,
    StreamObjectPartialEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    TokenUsage,
)

GatewayProviderId = Literal[
    "openai",
    "anthropic",
    "gemini",
    "vertex",
    "qwen",
    "kimi",
    "deepseek",
    "bedrock",
    "ollama",
    "azure-openai",
    "openrouter",
    "vllm",
    "meta",
]
GatewayRoutingMode = Literal["speed", "balanced", "quality"]
GatewayTaskIntent = Literal["chat", "reasoning", "tool-heavy"]
_OBSERVER_SHUTDOWN_SECONDS = 0.1
_GatewayAttemptReason = Literal[
    "missing_adapter",
    "model_unavailable",
    "unsupported_api_surface",
    "vision_unsupported",
    "capability_mismatch",
    "cost_unknown",
    "cost_exceeds_budget",
    "provider_refusal",
]
_GatewayCostSource = Literal[
    "model_override", "model_catalog", "provider_default", "unknown"
]
_GatewayRoutingEvidenceSource = Literal["model_catalog", "legacy_heuristic"]
_GatewayAttemptErrorType = Literal[
    "policy_skip",
    "refusal",
    "timeout",
    "provider_http_error",
    "transport_error",
    "gateway_error",
    "provider_error",
    "cancelled",
]


@dataclass(slots=True)
class GatewayImageAttachment:
    data_url: str
    mime_type: str


@dataclass(slots=True)
class GatewayMessage:
    role: Literal["user", "assistant"]
    content: str
    images: list[GatewayImageAttachment] = field(default_factory=list)


@dataclass(slots=True)
class GatewayModelTarget:
    provider: GatewayProviderId
    model_id: str


@dataclass(slots=True)
class GatewayAttempt:
    provider: GatewayProviderId
    model_id: str
    ok: bool
    latency_ms: int
    error_message: str | None = None
    retryable: bool = False
    reason: _GatewayAttemptReason | None = None
    error_type: _GatewayAttemptErrorType | None = None


@dataclass(slots=True)
class GatewayRouteTargetEvidence:
    provider: GatewayProviderId
    model_id: str
    canonical_model_id: str | None
    scoring_source: _GatewayRoutingEvidenceSource
    score: float
    recommended_for: tuple[RecommendedUse, ...] = ()
    capabilities: dict[str, bool] = field(default_factory=dict)
    availability: ModelAvailability | None = None
    cost_per_1k_tokens: float | None = None
    cost_source: _GatewayCostSource = "unknown"
    pricing_currency: str | None = None
    pricing_source_url: str | None = None
    pricing_effective_from: str | None = None
    pricing_effective_until: str | None = None


@dataclass(slots=True)
class GatewayRouteDecision:
    mode: GatewayRoutingMode
    intent: GatewayTaskIntent
    ordered_targets: list[GatewayModelTarget]
    reason: str
    target_evidence: list[GatewayRouteTargetEvidence] = field(default_factory=list)
    required_capabilities: tuple[str, ...] = ()


@dataclass(slots=True)
class GatewayResponse:
    text: str
    provider_used: GatewayProviderId
    model_used: str
    latency_ms: int
    attempts: list[GatewayAttempt]
    usage: TokenUsage
    usage_estimated: bool
    route_decision: GatewayRouteDecision
    finish_reason: FinishReason | None = None
    provider_finish_reason: str | None = None


@dataclass(slots=True)
class GatewayObjectResponse(GatewayResponse):
    object: Any = None
    object_mode: Literal["native", "prompted"] = "prompted"


@dataclass(slots=True)
class GatewayConfig:
    adapters: dict[GatewayProviderId, Any]
    model_catalog: ModelCatalog | None = None
    provider_costs_per_1k_tokens: dict[GatewayProviderId, float] = field(
        default_factory=dict
    )
    latency_bias_ms: dict[GatewayProviderId, int] = field(default_factory=dict)
    max_retries: int = 2
    attempt_timeout_ms: int = 20_000
    attempt_timeouts_ms: dict[GatewayProviderId, int] = field(default_factory=dict)
    retry_backoff_ms: int = 200
    fail_on_missing_adapter: bool = False
    fallback_on_refusal: bool = False
    on_attempt: Any = None
    model_costs_per_1k_tokens: dict[GatewayProviderId, dict[str, float]] = field(
        default_factory=dict
    )
    total_timeout_ms: int | None = None
    retry_jitter: float | None = None
    stream_buffer_size: int | None = None
    stream_idle_timeout_ms: int | None = None


@dataclass(frozen=True, slots=True)
class _GatewayCostResolution:
    cost_per_1k_tokens: float | None
    source: _GatewayCostSource
    currency: str | None = None
    pricing_source_url: str | None = None
    effective_from: str | None = None
    effective_until: str | None = None


class GatewayError(ZhivexAIError):
    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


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


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text.strip()) + 3) // 4)


def _normalize_usage(
    usage: TokenUsage | None, input_text: str, output_text: str
) -> tuple[TokenUsage, bool]:
    input_tokens = (
        usage.input_tokens
        if usage and usage.input_tokens is not None
        else _estimate_tokens(input_text)
    )
    output_tokens = (
        usage.output_tokens
        if usage and usage.output_tokens is not None
        else _estimate_tokens(output_text)
    )
    total_tokens = (
        usage.total_tokens
        if usage and usage.total_tokens is not None
        else input_tokens + output_tokens
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        **usage_details(usage),
    ), (
        usage is None
        or usage.input_tokens is None
        or usage.output_tokens is None
        or usage.total_tokens is None
    )


def _is_refusal_result(result: Any) -> bool:
    # Providers express a declined answer as either a refusal or a content filter.
    return any(
        normalize_finish_reason(str(getattr(result, name, "") or "")) in ("refusal", "content-filter")
        for name in ("finish_reason", "provider_finish_reason")
    )


_TRANSIENT_ERROR_TEXT = re.compile(
    r"timed out|\b(?:429|503)\b|\brate[\s_-]?limit|\b(?:re|dis)?connect|econnrefused"
)


def _normalize_error(error: Exception) -> GatewayError:
    if isinstance(error, GatewayError):
        return error
    if isinstance(error, asyncio.TimeoutError):
        return GatewayError("Gateway attempt timed out.", True)
    if isinstance(error, ProviderHTTPError):
        return GatewayError(str(error), error.retryable)
    if isinstance(error, ProviderConnectionError):
        # A timed-out read is not retried by adapters, but the gateway treats
        # every attempt timeout as transient.
        return GatewayError(str(error), error.retryable or error.timed_out)
    if is_truncated_stream_error(error):
        # A cleanly closed but unfinished stream is the same transient failure
        # as a dropped connection. Committed streams are never retried.
        return GatewayError(str(error), True)
    if isinstance(error, ProviderResponseError):
        return GatewayError(str(error), False)
    if isinstance(error, OSError):
        return GatewayError(str(error), True)
    if _TRANSIENT_ERROR_TEXT.search(str(error).lower()):
        return GatewayError(str(error), True)
    return GatewayError(str(error), False)


def _final_gateway_error(attempts: list[GatewayAttempt]) -> GatewayError:
    if not attempts:
        return GatewayError("All gateway attempts failed.", False)
    retryable = False
    for attempt in reversed(attempts):
        if not attempt.ok and attempt.error_message:
            retryable = attempt.retryable
            break
    summary = "; ".join(
        f"{attempt.provider}/{attempt.model_id}: {attempt.error_message or 'unknown error'}"
        for attempt in attempts
        if not attempt.ok
    )
    return GatewayError(summary or "All gateway attempts failed.", retryable)


async def _maybe_await(value: Any) -> Any:
    if asyncio.isfuture(value) or asyncio.iscoroutine(value):
        return await value
    return value


def _attempt_payload(
    attempt: GatewayAttempt, retry: int, target_rank: int
) -> dict[str, Any]:
    return {
        "attemptId": f"{target_rank}:{retry}",
        "phase": "finished",
        "terminal": True,
        "provider": attempt.provider,
        "modelId": attempt.model_id,
        "ok": attempt.ok,
        "latencyMs": attempt.latency_ms,
        "errorMessage": attempt.error_message,
        "errorType": attempt.error_type,
        "retryable": attempt.retryable,
        "reason": attempt.reason,
        "retry": retry,
        "targetRank": target_rank,
    }


async def _emit_attempt(
    observer: Any, attempt: GatewayAttempt, retry: int, target_rank: int, *, interrupted: bool = False,
) -> None:
    if observer is None:
        return
    try:
        budget = current_execution_budget()
        remaining = None if budget is None else max(0.0, budget.deadline - time.monotonic())
        # Allow async telemetry to flush during cleanup without hanging stream shutdown.
        async with asyncio.timeout(_OBSERVER_SHUTDOWN_SECONDS if interrupted else remaining):
            await _maybe_await(observer(_attempt_payload(attempt, retry, target_rank)))
    except Exception:
        # Gateway observers are non-authoritative telemetry sinks. An observer
        # failure must never turn a provider success into a failed attempt or
        # cause a retry that could duplicate external work.
        return


def _attempt_latency_ms(started_at_ns: int) -> int:
    elapsed_ns = max(0, time.monotonic_ns() - started_at_ns)
    return max(1, math.ceil(elapsed_ns / 1_000_000))


def _attempt_error_type(error: Exception) -> _GatewayAttemptErrorType:
    if isinstance(error, asyncio.TimeoutError):
        return "timeout"
    if isinstance(error, ProviderHTTPError):
        return "provider_http_error"
    if isinstance(error, ProviderConnectionError):
        return "timeout" if error.timed_out else "transport_error"
    if isinstance(error, OSError) or is_truncated_stream_error(error):
        return "transport_error"
    if isinstance(error, GatewayError):
        return "gateway_error"
    return "provider_error"


def _safe_attempt_error_message(
    error: Exception,
    normalized: GatewayError,
    target: GatewayModelTarget,
    timeout_ms: int,
) -> str:
    if isinstance(error, asyncio.TimeoutError):
        return f'Gateway attempt timed out for "{target.provider}/{target.model_id}" after {timeout_ms} ms.'
    if isinstance(error, ProviderHTTPError):
        return (
            redact_provider_error_body(str(error))
            or f"Provider request failed with status {error.status}."
        )
    if isinstance(error, (OSError, ProviderConnectionError)):
        return f'Gateway transport error for "{target.provider}/{target.model_id}".'
    if isinstance(error, GatewayError):
        return redact_provider_error_body(str(normalized)) or "Gateway attempt failed."
    return f'Gateway provider error ({type(error).__name__}) for "{target.provider}/{target.model_id}".'


_ResponseT = TypeVar("_ResponseT", bound=GatewayResponse)


class _GatewayStreamResult(OwnedStream[_ResponseT]):
    def __init__(
        self,
        route: Callable[[_GatewayStreamResult], Awaitable[_ResponseT]],
        *,
        stream_buffer_size: int | None,
    ) -> None:
        self._broadcast = Broadcast(max_events=stream_buffer_size)
        self.committed = False
        self._refusal_events: list[Any] = []
        self._runner = asyncio.create_task(self._produce(route))
        # Event-only consumers receive the failure through the stream.
        self._runner.add_done_callback(lambda task: None if task.cancelled() else task.exception())

    async def _produce(
        self, route: Callable[[_GatewayStreamResult], Awaitable[_ResponseT]],
    ) -> _ResponseT:
        try:
            response = await route(self)
            if not self.committed:
                for event in self._refusal_events:
                    await self._broadcast.publish(event)
            if isinstance(response, GatewayObjectResponse):
                await self._broadcast.publish(StreamObjectCompleteEvent(object=response.object))
            return response
        except Exception as error:
            await self._broadcast.publish(StreamErrorEvent(error=error))
            raise
        finally:
            await self._broadcast.close()

    async def consume(
        self,
        open_stream: Callable[..., Any],
        *,
        first_event_timeout: asyncio.Timeout,
        fallback_on_refusal: bool,
        idle_timeout_ms: int | None = None,
    ) -> Any:
        # Forward directly from the producer. An internal replay subscriber
        # could miss an entire burst before getting scheduled.
        held_refusal: list[Any] = []
        refused = False

        def extend_timeout() -> None:
            if first_event_timeout.expired():
                return
            if idle_timeout_ms is not None:
                first_event_timeout.reschedule(asyncio.get_running_loop().time() + idle_timeout_ms / 1000)
            elif first_event_timeout.when() is not None:
                first_event_timeout.reschedule(None)

        async def forward(event: Any) -> None:
            nonlocal refused
            if isinstance(event, StreamErrorEvent):
                raise event.error or GatewayError("Provider stream returned an error.", False)
            extend_timeout()
            if not self.committed and fallback_on_refusal:
                refused = refused or _is_refusal_result(event)
                # Metadata such as a response reference precedes the finish
                # event, so it must not commit the stream before the outcome is known.
                if refused or isinstance(event, StreamProviderDataEvent):
                    held_refusal.append(event)
                    return
            self.committed = True
            for held in held_refusal:
                await self._broadcast.publish(held)
            held_refusal.clear()
            await self._broadcast.publish(event)

        token = stream_activity.set(extend_timeout)
        try:
            # The stream producer task inherits this context.
            upstream = open_stream(on_event=forward, stream_buffer_size=1)
        finally:
            stream_activity.reset(token)
        try:
            final = await upstream.collect()
            if held_refusal:
                self._refusal_events = held_refusal
            return final
        finally:
            await upstream.aclose()

    def event_stream(self) -> AsyncIterable[Any]:
        return self._broadcast.stream()

    async def text_stream(self) -> AsyncIterable[str]:
        async for event in self._broadcast.stream():
            if isinstance(event, StreamTextDeltaEvent):
                yield event.text_delta
            elif isinstance(event, StreamErrorEvent) and event.error is not None:
                raise event.error

    async def collect(self) -> _ResponseT:
        try:
            return await self._runner
        finally:
            if self._runner.cancelled():
                await self._broadcast.close()


class _GatewayStreamObjectResult(_GatewayStreamResult[GatewayObjectResponse]):
    def event_stream(self) -> AsyncIterable[Any]:
        return _object_events(self._broadcast.stream())

    async def partial_object_stream(self) -> AsyncIterable[Any]:
        async for event in self.event_stream():
            if isinstance(event, StreamObjectPartialEvent):
                yield event.partial_object
            elif isinstance(event, StreamErrorEvent) and event.error is not None:
                raise event.error


_StreamT = TypeVar("_StreamT", bound=_GatewayStreamResult[Any])


def create_gateway(config: GatewayConfig):
    idle_timeout_ms = config.stream_idle_timeout_ms
    if idle_timeout_ms is not None and (
        isinstance(idle_timeout_ms, bool) or not isinstance(idle_timeout_ms, int) or idle_timeout_ms <= 0
    ):
        raise ValidationError('The "stream_idle_timeout_ms" field must be a positive integer.')

    class Gateway:
        async def _run_generate(
            self,
            *,
            messages: list[GatewayMessage],
            primary: GatewayModelTarget,
            fallbacks: list[GatewayModelTarget] | None,
            system_prompt: str | None,
            temperature: float | None,
            max_tokens: int | None,
            required_capabilities: dict[str, bool] | None,
            max_cost_per_1k_tokens: float | None,
            routing_mode: GatewayRoutingMode,
            task_intent: GatewayTaskIntent,
            run: Any,
            stream: _GatewayStreamResult | None = None,
        ) -> tuple[
            Any,
            GatewayProviderId,
            str,
            list[GatewayAttempt],
            GatewayRouteDecision,
            float,
        ]:
            async with execution_scope(config.total_timeout_ms, retry_jitter=config.retry_jitter) as budget:
                attempts: list[GatewayAttempt] = []
                started_at = time.monotonic()
                ordered_targets = _order_targets(
                    routing_mode, task_intent, primary, fallbacks or [], config
                )
                route_decision = create_route_decision(
                    routing_mode,
                    task_intent,
                    ordered_targets,
                    config=config,
                    required_capabilities=required_capabilities,
                )
                refusal_result: (
                    tuple[
                        Any,
                        GatewayProviderId,
                        str,
                        list[GatewayAttempt],
                        GatewayRouteDecision,
                        float,
                    ]
                    | None
                ) = None

                async def record_skipped_attempt(
                    target: GatewayModelTarget,
                    target_index: int,
                    error_message: str,
                    reason: _GatewayAttemptReason,
                ) -> None:
                    attempts.append(
                        GatewayAttempt(
                            provider=target.provider,
                            model_id=target.model_id,
                            ok=False,
                            latency_ms=0,
                            error_message=error_message,
                            retryable=False,
                            reason=reason,
                            error_type="policy_skip",
                        )
                    )
                    await _emit_attempt(config.on_attempt, attempts[-1], 0, target_index)

                for target_index, target in enumerate(ordered_targets):
                    catalog_entry = _find_catalog_entry(config, target)
                    if (
                        catalog_entry is not None
                        and catalog_entry.availability == "retired"
                    ):
                        replacement = (
                            f' Use "{catalog_entry.replacement_model_id}" instead.'
                            if catalog_entry.replacement_model_id
                            else ""
                        )
                        await record_skipped_attempt(
                            target,
                            target_index,
                            f"Skipped because the catalog marks this model as retired.{replacement}",
                            "model_unavailable",
                        )
                        continue
                    if (
                        catalog_entry is not None
                        and catalog_entry.api_surface != "language"
                    ):
                        await record_skipped_attempt(
                            target,
                            target_index,
                            f'Skipped because catalog surface "{catalog_entry.api_surface}" is not language generation.',
                            "unsupported_api_surface",
                        )
                        continue
                    adapter = config.adapters.get(target.provider)
                    if adapter is None:
                        await record_skipped_attempt(
                            target,
                            target_index,
                            f'No adapter registered for provider "{target.provider}".',
                            "missing_adapter",
                        )
                        if config.fail_on_missing_adapter:
                            raise _final_gateway_error(attempts)
                        continue
                    cost_budget_reason = _cost_budget_reason(
                        config, max_cost_per_1k_tokens, target
                    )
                    if cost_budget_reason is not None:
                        await record_skipped_attempt(
                            target,
                            target_index,
                            (
                                "Skipped because model cost is unknown under the configured budget."
                                if cost_budget_reason == "cost_unknown"
                                else "Skipped because model cost exceeds the configured budget."
                            ),
                            cost_budget_reason,
                        )
                        continue
                    if _messages_require_vision(messages) and not _target_supports_vision(
                        adapter, target, config
                    ):
                        await record_skipped_attempt(
                            target,
                            target_index,
                            "Skipped because the request contains images and the target does not support vision input.",
                            "vision_unsupported",
                        )
                        continue
                    if not _supports_required_capabilities(
                        adapter, target, required_capabilities, config
                    ):
                        await record_skipped_attempt(
                            target,
                            target_index,
                            "Skipped because model capabilities do not satisfy the request.",
                            "capability_mismatch",
                        )
                        continue
                    for retry in range(max(0, config.max_retries) + 1):
                        if budget is not None:
                            budget.remaining_seconds()
                        attempt_started_ns = time.monotonic_ns()
                        previous_attempt_count = len(attempts)
                        try:
                            timeout_ms = config.attempt_timeouts_ms.get(target.provider, config.attempt_timeout_ms)
                            async with asyncio.timeout(timeout_ms / 1000) as attempt_timeout:
                                operation = partial(run, adapter, target, messages, system_prompt, temperature, max_tokens)
                                if stream is None:
                                    result = await _maybe_await(operation())
                                else:
                                    result = await stream.consume(
                                        operation,
                                        first_event_timeout=attempt_timeout,
                                        fallback_on_refusal=config.fallback_on_refusal,
                                        idle_timeout_ms=config.stream_idle_timeout_ms,
                                    )
                            if budget is not None:
                                budget.remaining_seconds()
                            latency_ms = _attempt_latency_ms(attempt_started_ns)
                            if _is_refusal_result(result):
                                attempts.append(
                                    GatewayAttempt(
                                        provider=target.provider,
                                        model_id=target.model_id,
                                        ok=False,
                                        latency_ms=latency_ms,
                                        error_message="Provider returned refusal stop reason.",
                                        retryable=False,
                                        reason="provider_refusal",
                                        error_type="refusal",
                                    )
                                )
                                await _emit_attempt(
                                    config.on_attempt, attempts[-1], retry, target_index
                                )
                                if config.fallback_on_refusal and not (stream and stream.committed):
                                    refusal_result = (
                                        result,
                                        target.provider,
                                        target.model_id,
                                        attempts,
                                        route_decision,
                                        started_at,
                                    )
                                    break
                                return (
                                    result,
                                    target.provider,
                                    target.model_id,
                                    attempts,
                                    route_decision,
                                    started_at,
                                )
                            attempts.append(
                                GatewayAttempt(
                                    provider=target.provider,
                                    model_id=target.model_id,
                                    ok=True,
                                    latency_ms=latency_ms,
                                )
                            )
                            await _emit_attempt(
                                config.on_attempt, attempts[-1], retry, target_index
                            )
                            return (
                                result,
                                target.provider,
                                target.model_id,
                                attempts,
                                route_decision,
                                started_at,
                            )
                        except asyncio.CancelledError:
                            if stream is not None and len(attempts) == previous_attempt_count:
                                expired = budget is not None and time.monotonic() >= budget.deadline
                                interrupted = GatewayAttempt(
                                    provider=target.provider,
                                    model_id=target.model_id,
                                    ok=False,
                                    latency_ms=_attempt_latency_ms(attempt_started_ns),
                                    error_type="timeout" if expired else "cancelled",
                                    error_message="Request deadline exhausted." if expired else "Stream cancelled.",
                                )
                                attempts.append(interrupted)
                                await _emit_attempt(
                                    config.on_attempt, interrupted, retry, target_index, interrupted=True,
                                )
                            raise
                        except Exception as error:
                            normalized = _normalize_error(error)
                            latency_ms = _attempt_latency_ms(attempt_started_ns)
                            declined = _is_refusal_result(getattr(error, "_zhivex_generation", None))
                            if declined:
                                # A declined structured answer has no JSON to parse.
                                attempts.append(
                                    GatewayAttempt(
                                        provider=target.provider,
                                        model_id=target.model_id,
                                        ok=False,
                                        latency_ms=latency_ms,
                                        error_message="Provider returned refusal stop reason.",
                                        retryable=False,
                                        reason="provider_refusal",
                                        error_type="refusal",
                                    )
                                )
                                await _emit_attempt(config.on_attempt, attempts[-1], retry, target_index)
                                if budget is not None:
                                    budget.remaining_seconds()
                                if stream is not None and stream.committed:
                                    raise
                                break
                            timeout_ms = config.attempt_timeouts_ms.get(
                                target.provider, config.attempt_timeout_ms
                            )
                            error_message = _safe_attempt_error_message(
                                error, normalized, target, timeout_ms
                            )
                            if (
                                stream is not None and stream.committed and idle_timeout_ms is not None
                                and isinstance(error, asyncio.TimeoutError)
                            ):
                                error_message = (
                                    f'Gateway stream for "{target.provider}/{target.model_id}" '
                                    f"was idle for more than {idle_timeout_ms} ms."
                                )
                            attempts.append(
                                GatewayAttempt(
                                    provider=target.provider,
                                    model_id=target.model_id,
                                    ok=False,
                                    latency_ms=latency_ms,
                                    error_message=error_message,
                                    retryable=normalized.retryable and not (stream is not None and stream.committed),
                                    error_type=_attempt_error_type(error),
                                )
                            )
                            await _emit_attempt(
                                config.on_attempt, attempts[-1], retry, target_index
                            )
                            if budget is not None:
                                budget.remaining_seconds()
                            if stream is not None and stream.committed:
                                raise
                            if (
                                retry < max(0, config.max_retries)
                                and normalized.retryable
                                and not retry_after_exceeds_limit(error)
                            ):
                                await retry_sleep(retry_delay_ms(
                                    error, attempt=retry, retry_backoff_ms=config.retry_backoff_ms,
                                    exponential=False,
                                ))
                                continue
                            break
                if budget is not None:
                    budget.remaining_seconds()
                if refusal_result is not None:
                    return refusal_result
                raise _final_gateway_error(attempts)

        def _build_response(
            self,
            *,
            result: Any,
            provider_used: GatewayProviderId,
            model_used: str,
            attempts: list[GatewayAttempt],
            route_decision: GatewayRouteDecision,
            started_at: float,
            messages: list[GatewayMessage],
            system_prompt: str | None,
        ) -> GatewayResponse:
            input_text = f"{system_prompt or ''}\n" + "\n".join(
                message.content for message in messages
            )
            usage, estimated = _normalize_usage(
                getattr(result, "usage", None), input_text.strip(), result.text
            )
            return GatewayResponse(
                text=result.text,
                provider_used=provider_used,
                model_used=model_used,
                finish_reason=getattr(result, "finish_reason", None),
                provider_finish_reason=getattr(result, "provider_finish_reason", None),
                latency_ms=int((time.monotonic() - started_at) * 1000),
                attempts=attempts,
                usage=usage,
                usage_estimated=estimated,
                route_decision=route_decision,
            )

        async def generate(
            self,
            *,
            messages: list[GatewayMessage],
            primary: GatewayModelTarget,
            fallbacks: list[GatewayModelTarget] | None = None,
            system_prompt: str | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
            required_capabilities: dict[str, bool] | None = None,
            max_cost_per_1k_tokens: float | None = None,
            routing_mode: GatewayRoutingMode = "balanced",
            task_intent: GatewayTaskIntent = "chat",
        ) -> GatewayResponse:
            (
                result,
                provider_used,
                model_used,
                attempts,
                route_decision,
                started_at,
            ) = await self._run_generate(
                messages=messages,
                primary=primary,
                fallbacks=fallbacks,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                required_capabilities=required_capabilities,
                max_cost_per_1k_tokens=max_cost_per_1k_tokens,
                routing_mode=routing_mode,
                task_intent=task_intent,
                run=lambda adapter, target, messages, system_prompt, temperature, max_tokens: (
                    generate_text(
                        model=resolve_provider_adapter(adapter).language_model(
                            target.model_id
                        ),
                        messages=gateway_messages_to_model_messages(
                            messages, system_prompt
                        ),
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                ),
            )
            return self._build_response(
                result=result,
                provider_used=provider_used,
                model_used=model_used,
                attempts=attempts,
                route_decision=route_decision,
                started_at=started_at,
                messages=messages,
                system_prompt=system_prompt,
            )

        def stream_text(
            self,
            *,
            messages: list[GatewayMessage],
            primary: GatewayModelTarget,
            fallbacks: list[GatewayModelTarget] | None = None,
            system_prompt: str | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
            required_capabilities: dict[str, bool] | None = None,
            max_cost_per_1k_tokens: float | None = None,
            routing_mode: GatewayRoutingMode = "balanced",
            task_intent: GatewayTaskIntent = "chat",
            stream_buffer_size: int | None = None,
        ) -> _GatewayStreamResult[GatewayResponse]:
            return self._start_stream(
                stream_buffer_size=stream_buffer_size,
                stream_class=_GatewayStreamResult,
                open_operation=stream_text,
                build_response=self._build_response,
                messages=messages,
                primary=primary,
                fallbacks=fallbacks,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                required_capabilities=required_capabilities,
                max_cost_per_1k_tokens=max_cost_per_1k_tokens,
                routing_mode=routing_mode,
                task_intent=task_intent,
            )

        async def generate_object(
            self,
            *,
            schema: Any,
            messages: list[GatewayMessage],
            primary: GatewayModelTarget,
            fallbacks: list[GatewayModelTarget] | None = None,
            system_prompt: str | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
            mode: str = "auto",
            schema_name: str | None = None,
            schema_description: str | None = None,
            required_capabilities: dict[str, bool] | None = None,
            max_cost_per_1k_tokens: float | None = None,
            routing_mode: GatewayRoutingMode = "balanced",
            task_intent: GatewayTaskIntent = "chat",
        ) -> GatewayObjectResponse:
            (
                result,
                provider_used,
                model_used,
                attempts,
                route_decision,
                started_at,
            ) = await self._run_generate(
                messages=messages,
                primary=primary,
                fallbacks=fallbacks,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                required_capabilities=required_capabilities,
                max_cost_per_1k_tokens=max_cost_per_1k_tokens,
                routing_mode=routing_mode,
                task_intent=task_intent,
                run=lambda adapter, target, messages, system_prompt, temperature, max_tokens: (
                    generate_object(
                        model=resolve_provider_adapter(adapter).language_model(
                            target.model_id
                        ),
                        messages=gateway_messages_to_model_messages(
                            messages, system_prompt
                        ),
                        temperature=temperature,
                        max_tokens=max_tokens,
                        schema=schema,
                        mode=mode,
                        schema_name=schema_name,
                        schema_description=schema_description,
                    )
                ),
            )
            return self._build_object_response(
                result=result,
                provider_used=provider_used,
                model_used=model_used,
                attempts=attempts,
                route_decision=route_decision,
                started_at=started_at,
                messages=messages,
                system_prompt=system_prompt,
            )

        def _build_object_response(self, *, result: Any, **metadata: Any) -> GatewayObjectResponse:
            text_response = self._build_response(result=result, **metadata)
            return GatewayObjectResponse(
                text=text_response.text,
                provider_used=text_response.provider_used,
                model_used=text_response.model_used,
                finish_reason=text_response.finish_reason,
                provider_finish_reason=text_response.provider_finish_reason,
                latency_ms=text_response.latency_ms,
                attempts=text_response.attempts,
                usage=text_response.usage,
                usage_estimated=text_response.usage_estimated,
                route_decision=text_response.route_decision,
                object=result.object,
                object_mode=result.object_mode,
            )

        def stream_object(
            self,
            *,
            schema: Any,
            messages: list[GatewayMessage],
            primary: GatewayModelTarget,
            fallbacks: list[GatewayModelTarget] | None = None,
            system_prompt: str | None = None,
            temperature: float | None = None,
            max_tokens: int | None = None,
            mode: str = "auto",
            schema_name: str | None = None,
            schema_description: str | None = None,
            required_capabilities: dict[str, bool] | None = None,
            max_cost_per_1k_tokens: float | None = None,
            routing_mode: GatewayRoutingMode = "balanced",
            task_intent: GatewayTaskIntent = "chat",
            stream_buffer_size: int | None = None,
        ) -> _GatewayStreamObjectResult:
            return self._start_stream(
                stream_buffer_size=stream_buffer_size,
                stream_class=_GatewayStreamObjectResult,
                open_operation=stream_object,
                build_response=self._build_object_response,
                messages=messages,
                primary=primary,
                fallbacks=fallbacks,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                required_capabilities=required_capabilities,
                max_cost_per_1k_tokens=max_cost_per_1k_tokens,
                routing_mode=routing_mode,
                task_intent=task_intent,
                operation_options=dict(
                    schema=schema, mode=mode, schema_name=schema_name, schema_description=schema_description,
                ),
            )

        def _start_stream(
            self,
            *,
            stream_class: type[_StreamT],
            stream_buffer_size: int | None,
            open_operation: Callable[..., Any],
            build_response: Callable[..., GatewayResponse],
            messages: list[GatewayMessage],
            system_prompt: str | None,
            operation_options: dict[str, Any] | None = None,
            **routing: Any,
        ) -> _StreamT:
            def open_stream(adapter, target, messages, system_prompt, temperature, max_tokens, **stream_options):
                return open_operation(
                    model=resolve_provider_adapter(adapter).language_model(target.model_id),
                    messages=gateway_messages_to_model_messages(messages, system_prompt),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **(operation_options or {}),
                    **stream_options,
                )

            async def route(stream: _GatewayStreamResult) -> GatewayResponse:
                final, provider, model_id, attempts, decision, started_at = await self._run_generate(
                    messages=messages,
                    system_prompt=system_prompt,
                    run=open_stream,
                    stream=stream,
                    **routing,
                )
                return build_response(
                    result=final,
                    provider_used=provider,
                    model_used=model_id,
                    attempts=attempts,
                    route_decision=decision,
                    started_at=started_at,
                    messages=messages,
                    system_prompt=system_prompt,
                )

            limit = config.stream_buffer_size if stream_buffer_size is None else stream_buffer_size
            return stream_class(route, stream_buffer_size=limit)

    return Gateway()
