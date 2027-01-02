from __future__ import annotations

from ._gateway_execution import _GatewayOutcome, _run_gateway_route
import time
from collections.abc import Callable
from typing import Any, Literal as Literal, TypeVar

from .catalog import (
    ModelAvailability as ModelAvailability,
    ModelCatalog as ModelCatalog,
    RecommendedUse as RecommendedUse,
)
from .errors import ValidationError
from .generate_object import generate_object, stream_object
from .generate_text import generate_text, stream_text
from .providers.base import resolve_provider_adapter
from .types import FinishReason as FinishReason, TokenUsage as TokenUsage
from ._gateway_contracts import (
    GatewayProviderId as GatewayProviderId,
    GatewayRoutingMode as GatewayRoutingMode,
    GatewayTaskIntent as GatewayTaskIntent,
    _OBSERVER_SHUTDOWN_SECONDS as _OBSERVER_SHUTDOWN_SECONDS,
    _GatewayAttemptReason as _GatewayAttemptReason,
    _GatewayCostSource as _GatewayCostSource,
    _GatewayRoutingEvidenceSource as _GatewayRoutingEvidenceSource,
    _GatewayAttemptErrorType as _GatewayAttemptErrorType,
    GatewayImageAttachment as GatewayImageAttachment,
    GatewayMessage as GatewayMessage,
    GatewayModelTarget as GatewayModelTarget,
    GatewayAttempt as GatewayAttempt,
    GatewayRouteTargetEvidence as GatewayRouteTargetEvidence,
    GatewayRouteDecision as GatewayRouteDecision,
    GatewayResponse as GatewayResponse,
    GatewayObjectResponse as GatewayObjectResponse,
    GatewayConfig as GatewayConfig,
    _GatewayCostResolution as _GatewayCostResolution,
    GatewayError as GatewayError,
)
from ._gateway_routing import (
    _BEDROCK_VISION_CLAUDE as _BEDROCK_VISION_CLAUDE,
    supports_vision_input as supports_vision_input,
    _messages_require_vision as _messages_require_vision,
    _find_catalog_entry as _find_catalog_entry,
    _MODEL_CAPABILITY_FIELDS as _MODEL_CAPABILITY_FIELDS,
    _CAPABILITY_ALIASES as _CAPABILITY_ALIASES,
    _catalog_capabilities as _catalog_capabilities,
    _target_supports_vision as _target_supports_vision,
    gateway_messages_to_model_messages as gateway_messages_to_model_messages,
    create_route_decision as create_route_decision,
    _normalize_cost as _normalize_cost,
    _resolve_target_cost as _resolve_target_cost,
    _score_target as _score_target,
    _target_routing_evidence as _target_routing_evidence,
    _order_targets as _order_targets,
    _supports_required_capabilities as _supports_required_capabilities,
    _cost_budget_reason as _cost_budget_reason,
)
from ._gateway_attempts import (
    _estimate_tokens as _estimate_tokens,
    _normalize_usage as _normalize_usage,
    _is_refusal_result as _is_refusal_result,
    _TRANSIENT_ERROR_TEXT as _TRANSIENT_ERROR_TEXT,
    _normalize_error as _normalize_error,
    _final_gateway_error as _final_gateway_error,
    _maybe_await as _maybe_await,
    _attempt_payload as _attempt_payload,
    _emit_attempt as _emit_attempt,
    _attempt_latency_ms as _attempt_latency_ms,
    _attempt_error_type as _attempt_error_type,
    _safe_attempt_error_message as _safe_attempt_error_message,
)
from ._gateway_streams import (
    _ResponseT as _ResponseT,
    _GatewayStreamResult as _GatewayStreamResult,
    _GatewayStreamObjectResult as _GatewayStreamObjectResult,
)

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
        ) -> _GatewayOutcome:
            return await _run_gateway_route(
                config,
                idle_timeout_ms,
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
                run=run,
                stream=stream,
            )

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
            def open_stream(
                adapter: Any,
                target: GatewayModelTarget,
                messages: list[GatewayMessage],
                system_prompt: str | None,
                temperature: float | None,
                max_tokens: int | None,
                **stream_options: Any,
            ) -> Any:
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
