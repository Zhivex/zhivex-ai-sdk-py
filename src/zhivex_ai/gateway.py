from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from functools import partial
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
from .runtime import execution_scope, retry_after_exceeds_limit, retry_delay_ms, retry_sleep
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
