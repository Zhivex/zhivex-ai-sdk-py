"""Gateway contracts and configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .catalog import ModelAvailability, ModelCatalog, RecommendedUse
from .errors import ZhivexAIError
from .types import FinishReason, TokenUsage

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


# Keep historical pickle paths and module identity.
for _moved in (
    GatewayImageAttachment,
    GatewayMessage,
    GatewayModelTarget,
    GatewayAttempt,
    GatewayRouteTargetEvidence,
    GatewayRouteDecision,
    GatewayResponse,
    GatewayObjectResponse,
    GatewayConfig,
    _GatewayCostResolution,
    GatewayError,
):
    _moved.__module__ = "zhivex_ai.gateway"
del _moved
