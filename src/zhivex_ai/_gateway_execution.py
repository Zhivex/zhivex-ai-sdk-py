"""Gateway request execution: target admission, retries and fallback."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from ._gateway_attempts import (
        _attempt_error_type,
        _attempt_latency_ms,
        _emit_attempt,
        _final_gateway_error,
        _is_refusal_result,
        _maybe_await,
        _normalize_error,
        _safe_attempt_error_message,
)
from ._gateway_contracts import (
        GatewayAttempt,
        GatewayConfig,
        GatewayMessage,
        GatewayModelTarget,
        GatewayProviderId,
        GatewayRouteDecision,
        GatewayRoutingMode,
        GatewayTaskIntent,
        _GatewayAttemptReason,
)
from ._gateway_routing import (
        _cost_budget_reason,
        _find_catalog_entry,
        _messages_require_vision,
        _order_targets,
        _supports_required_capabilities,
        _target_supports_vision,
        create_route_decision,
)
from ._gateway_streams import _GatewayStreamResult
from .runtime import (
        ExecutionBudget,
        execution_scope,
        retry_after_exceeds_limit,
        retry_delay_ms,
        retry_sleep,
)

_GatewayOutcome = tuple[Any, GatewayProviderId, str, list[GatewayAttempt], GatewayRouteDecision, float]


def _refusal_attempt(target: GatewayModelTarget, latency_ms: int) -> GatewayAttempt:
        return GatewayAttempt(
            provider=target.provider,
            model_id=target.model_id,
            ok=False,
            latency_ms=latency_ms,
            error_message="Provider returned refusal stop reason.",
            retryable=False,
            reason="provider_refusal",
            error_type="refusal",
        )


async def _run_gateway_route(
    config: GatewayConfig,
    idle_timeout_ms: int | None,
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
    async with execution_scope(config.total_timeout_ms, retry_jitter=config.retry_jitter) as budget:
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
        route = _GatewayRoute(
            config=config,
            idle_timeout_ms=idle_timeout_ms,
            messages=messages,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            required_capabilities=required_capabilities,
            max_cost_per_1k_tokens=max_cost_per_1k_tokens,
            run=run,
            stream=stream,
            budget=budget,
            started_at=started_at,
            route_decision=route_decision,
        )
        for target_index, target in enumerate(ordered_targets):
            adapter = await route.admit(target, target_index)
            if adapter is None:
                continue
            outcome = await route.attempt(adapter, target, target_index)
            if outcome is not None:
                return outcome
        if budget is not None:
            budget.remaining_seconds()
        if route.refusal_result is not None:
            return route.refusal_result
        raise _final_gateway_error(route.attempts)


@dataclass(slots=True)
class _GatewayRoute:
    """Admission, retries and attempt records for one routed request."""

    config: GatewayConfig
    idle_timeout_ms: int | None
    messages: list[GatewayMessage]
    system_prompt: str | None
    temperature: float | None
    max_tokens: int | None
    required_capabilities: dict[str, bool] | None
    max_cost_per_1k_tokens: float | None
    run: Any
    stream: _GatewayStreamResult | None
    budget: ExecutionBudget | None
    started_at: float
    route_decision: GatewayRouteDecision
    attempts: list[GatewayAttempt] = field(default_factory=list)
    refusal_result: _GatewayOutcome | None = None

    def outcome(self, result: Any, target: GatewayModelTarget) -> _GatewayOutcome:
        return (result, target.provider, target.model_id, self.attempts, self.route_decision, self.started_at)

    async def record(self, attempt: GatewayAttempt, retry: int, target_index: int) -> None:
        self.attempts.append(attempt)
        await _emit_attempt(self.config.on_attempt, self.attempts[-1], retry, target_index)

    async def record_skipped_attempt(
        self,
        target: GatewayModelTarget,
        target_index: int,
        error_message: str,
        reason: _GatewayAttemptReason,
    ) -> None:
        self.attempts.append(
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
        await _emit_attempt(self.config.on_attempt, self.attempts[-1], 0, target_index)

    async def admit(self, target: GatewayModelTarget, target_index: int) -> Any:
        """Return the adapter for an eligible target, or record why it was skipped."""
        catalog_entry = _find_catalog_entry(self.config, target)
        if (
            catalog_entry is not None
            and catalog_entry.availability == "retired"
        ):
            replacement = (
                f' Use "{catalog_entry.replacement_model_id}" instead.'
                if catalog_entry.replacement_model_id
                else ""
            )
            await self.record_skipped_attempt(
                target,
                target_index,
                f"Skipped because the catalog marks this model as retired.{replacement}",
                "model_unavailable",
            )
            return None
        if (
            catalog_entry is not None
            and catalog_entry.api_surface != "language"
        ):
            await self.record_skipped_attempt(
                target,
                target_index,
                f'Skipped because catalog surface "{catalog_entry.api_surface}" is not language generation.',
                "unsupported_api_surface",
            )
            return None
        adapter = self.config.adapters.get(target.provider)
        if adapter is None:
            await self.record_skipped_attempt(
                target,
                target_index,
                f'No adapter registered for provider "{target.provider}".',
                "missing_adapter",
            )
            if self.config.fail_on_missing_adapter:
                raise _final_gateway_error(self.attempts)
            return None
        cost_budget_reason = _cost_budget_reason(
            self.config, self.max_cost_per_1k_tokens, target
        )
        if cost_budget_reason is not None:
            await self.record_skipped_attempt(
                target,
                target_index,
                (
                    "Skipped because model cost is unknown under the configured budget."
                    if cost_budget_reason == "cost_unknown"
                    else "Skipped because model cost exceeds the configured budget."
                ),
                cost_budget_reason,
            )
            return None
        if _messages_require_vision(self.messages) and not _target_supports_vision(
            adapter, target, self.config
        ):
            await self.record_skipped_attempt(
                target,
                target_index,
                "Skipped because the request contains images and the target does not support vision input.",
                "vision_unsupported",
            )
            return None
        if not _supports_required_capabilities(
            adapter, target, self.required_capabilities, self.config
        ):
            await self.record_skipped_attempt(
                target,
                target_index,
                "Skipped because model capabilities do not satisfy the request.",
                "capability_mismatch",
            )
            return None
        return adapter

    async def attempt(self, adapter: Any, target: GatewayModelTarget, target_index: int) -> _GatewayOutcome | None:
        for retry in range(max(0, self.config.max_retries) + 1):
            if self.budget is not None:
                self.budget.remaining_seconds()
            attempt_started_ns = time.monotonic_ns()
            previous_attempt_count = len(self.attempts)
            try:
                timeout_ms = self.config.attempt_timeouts_ms.get(target.provider, self.config.attempt_timeout_ms)
                async with asyncio.timeout(timeout_ms / 1000) as attempt_timeout:
                    operation = partial(self.run, adapter, target, self.messages, self.system_prompt, self.temperature, self.max_tokens)
                    if self.stream is None:
                        result = await _maybe_await(operation())
                    else:
                        result = await self.stream.consume(
                            operation,
                            first_event_timeout=attempt_timeout,
                            fallback_on_refusal=self.config.fallback_on_refusal,
                            idle_timeout_ms=self.config.stream_idle_timeout_ms,
                        )
                if self.budget is not None:
                    self.budget.remaining_seconds()
                latency_ms = _attempt_latency_ms(attempt_started_ns)
                if _is_refusal_result(result):
                    await self.record(_refusal_attempt(target, latency_ms), retry, target_index)
                    if self.config.fallback_on_refusal and not (self.stream and self.stream.committed):
                        self.refusal_result = self.outcome(result, target)
                        break
                    return self.outcome(result, target)
                await self.record(
                    GatewayAttempt(
                        provider=target.provider,
                        model_id=target.model_id,
                        ok=True,
                        latency_ms=latency_ms,
                    ),
                    retry,
                    target_index,
                )
                return self.outcome(result, target)
            except asyncio.CancelledError:
                if self.stream is not None and len(self.attempts) == previous_attempt_count:
                    expired = self.budget is not None and time.monotonic() >= self.budget.deadline
                    interrupted = GatewayAttempt(
                        provider=target.provider,
                        model_id=target.model_id,
                        ok=False,
                        latency_ms=_attempt_latency_ms(attempt_started_ns),
                        error_type="timeout" if expired else "cancelled",
                        error_message="Request deadline exhausted." if expired else "Stream cancelled.",
                    )
                    self.attempts.append(interrupted)
                    await _emit_attempt(
                        self.config.on_attempt, interrupted, retry, target_index, interrupted=True,
                    )
                raise
            except Exception as error:
                normalized = _normalize_error(error)
                latency_ms = _attempt_latency_ms(attempt_started_ns)
                declined = _is_refusal_result(getattr(error, "_zhivex_generation", None))
                if declined:
                    # A declined structured answer has no JSON to parse.
                    await self.record(_refusal_attempt(target, latency_ms), retry, target_index)
                    if self.budget is not None:
                        self.budget.remaining_seconds()
                    if self.stream is not None and self.stream.committed:
                        raise
                    break
                timeout_ms = self.config.attempt_timeouts_ms.get(
                    target.provider, self.config.attempt_timeout_ms
                )
                error_message = _safe_attempt_error_message(
                    error, normalized, target, timeout_ms
                )
                if (
                    self.stream is not None and self.stream.committed and self.idle_timeout_ms is not None
                    and isinstance(error, asyncio.TimeoutError)
                ):
                    error_message = (
                        f'Gateway stream for "{target.provider}/{target.model_id}" '
                        f"was idle for more than {self.idle_timeout_ms} ms."
                    )
                await self.record(
                    GatewayAttempt(
                        provider=target.provider,
                        model_id=target.model_id,
                        ok=False,
                        latency_ms=latency_ms,
                        error_message=error_message,
                        retryable=normalized.retryable and not (self.stream is not None and self.stream.committed),
                        error_type=_attempt_error_type(error),
                    ),
                    retry,
                    target_index,
                )
                if self.budget is not None:
                    self.budget.remaining_seconds()
                if self.stream is not None and self.stream.committed:
                    raise
                if (
                    retry < max(0, self.config.max_retries)
                    and normalized.retryable
                    and not retry_after_exceeds_limit(error)
                ):
                    await retry_sleep(retry_delay_ms(
                        error, attempt=retry, retry_backoff_ms=self.config.retry_backoff_ms,
                        exponential=False,
                    ))
                    continue
                break
        return None
