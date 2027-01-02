"""Gateway usage, error and attempt reporting helpers."""

from __future__ import annotations

import asyncio
import math
import re
import time
from typing import Any

from ._gateway_contracts import _OBSERVER_SHUTDOWN_SECONDS as _OBSERVER_SHUTDOWN_SECONDS
from ._gateway_contracts import GatewayAttempt as GatewayAttempt
from ._gateway_contracts import GatewayError as GatewayError
from ._gateway_contracts import GatewayModelTarget as GatewayModelTarget
from ._gateway_contracts import _GatewayAttemptErrorType as _GatewayAttemptErrorType
from ._sse import is_truncated_stream_error
from ._usage import usage_details
from .errors import (
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    redact_provider_error_body,
)
from .messages import normalize_finish_reason
from .runtime import current_execution_budget
from .types import TokenUsage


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


# Keep historical pickle paths and module identity.
for _moved in (
    _estimate_tokens,
    _normalize_usage,
    _is_refusal_result,
    _normalize_error,
    _final_gateway_error,
    _maybe_await,
    _attempt_payload,
    _emit_attempt,
    _attempt_latency_ms,
    _attempt_error_type,
    _safe_attempt_error_message,
):
    _moved.__module__ = "zhivex_ai.gateway"
del _moved
