"""Opt-in spans for foundation generation and run correlation for agent events."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar, copy_context
from functools import wraps
from typing import Any, ParamSpec, TypeVar

from .errors import ToolExecutionSuspended

P = ParamSpec("P")
T = TypeVar("T")

# Most agent events carry no run_id, so delivery exposes it to the callback.
event_run_id: ContextVar[str | None] = ContextVar("zhivex_event_run_id", default=None)


async def emit_for_run(run_id: str, emit: Callable[[Any], Awaitable[None]], event: Any) -> None:
    token = event_run_id.set(run_id)
    try:
        await emit(event)
    finally:
        event_run_id.reset(token)


class _GenerationSpan:
    def __init__(self, observer: Any, name: str, model: Any) -> None:
        self._started = time.monotonic()
        try:
            self._span = observer.start_span(
                name,
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": str(getattr(model, "provider", "")),
                    "gen_ai.request.model": str(getattr(model, "model_id", "")),
                },
            )
        except Exception:
            # Telemetry failures must not change the generation outcome.
            self._span = None

    def finish(self, result: Any = None, error: BaseException | None = None) -> None:
        if self._span is None:
            return
        attributes: dict[str, Any] = {"zhivex.duration_ms": max(0, int((time.monotonic() - self._started) * 1000))}
        failure: Exception | None = None
        if isinstance(error, ToolExecutionSuspended):
            attributes["zhivex.run.status"] = "suspended"
        elif isinstance(error, Exception):
            attributes["zhivex.run.status"] = "failed"
            failure = error
        elif error is not None:
            attributes["zhivex.run.status"] = "cancelled"
        else:
            attributes["zhivex.run.status"] = "completed"
            attributes["finish.reason"] = result.finish_reason
            attributes["gen_ai.response.finish_reasons"] = [result.finish_reason or "unknown"]
            for name in ("input_tokens", "output_tokens", "total_tokens"):
                value = getattr(result.usage, name, None)
                if value is not None:
                    attributes[f"gen_ai.usage.{name}"] = value
        try:
            self._span.end(attributes=attributes, error=failure)
        except Exception:
            pass


def traced_generate(operation: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
    @wraps(operation)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        observer = kwargs.pop("observer", None)
        if observer is None:
            return await operation(*args, **kwargs)
        span = _GenerationSpan(observer, f"zhivex.{operation.__name__}", kwargs.get("model"))
        try:
            result = await operation(*args, **kwargs)
        except BaseException as error:
            span.finish(error=error)
            raise
        span.finish(result)
        return result

    return wrapped


def traced_stream(operation: Callable[P, T]) -> Callable[P, T]:
    @wraps(operation)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        observer = kwargs.pop("observer", None)
        if observer is None:
            return operation(*args, **kwargs)
        # The stream task inherits this context, so the span stays current
        # inside it and is closed in the context that opened it.
        context = copy_context()
        span = context.run(_GenerationSpan, observer, f"zhivex.{operation.__name__}", kwargs.get("model"))
        try:
            stream: Any = context.run(operation, *args, **kwargs)
        except BaseException as error:
            context.run(span.finish, error=error)
            raise

        def done(task: asyncio.Task[Any]) -> None:
            if task.cancelled():
                context.run(span.finish, error=asyncio.CancelledError())
            elif (error := task.exception()) is not None:
                context.run(span.finish, error=error)
            else:
                context.run(span.finish, task.result())

        stream._runner.add_done_callback(done)
        return stream

    return wrapped
