"""Shared callable dispatch and per-attempt workflow operation identities."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .types import ToolCall, ToolExecutionContext


# Parallel tools in one attempt share a counter. Each new attempt starts from
# zero, including when the model assigns different provider correlation IDs.
_workflow_calls: ContextVar[tuple[str, Counter[str]] | None] = ContextVar(
    "workflow_tool_calls", default=None
)


@contextmanager
def workflow_tool_scope(step_key: str) -> Iterator[None]:
    token = _workflow_calls.set((step_key, Counter()))
    try:
        yield
    finally:
        _workflow_calls.reset(token)


def tool_idempotency_key(prefix: str, call: ToolCall) -> str:
    scope = _workflow_calls.get()
    if scope is None or scope[0] != prefix:
        if prefix:
            return f"{prefix}:{call.id or call.name}"
        return call.id or f"{call.name}:tool-call"

    # Allocate before the first await. Equal calls within a single attempt
    # are distinct operations, even if they have identical JSON arguments.
    encoded = json.dumps([call.name, call.input], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    occurrences = scope[1]
    occurrences[digest] += 1
    return f"{prefix}:op:{digest}:{occurrences[digest]}"


# Wrappers close over request-scoped dependencies. Never cache callables here.
def _tool_callable_mode(execute: Any) -> str:
    try:
        signature = inspect.signature(execute)
    except (TypeError, ValueError):
        return "single"
    parameters = list(signature.parameters.values())
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return "kwargs"
    if any(parameter.name == "context" for parameter in parameters):
        return "kwargs"
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return "positional"
    return "single"


def _invoke_tool_callable(
    execute: Any, parsed: Any, context: ToolExecutionContext
) -> Any:
    mode = _tool_callable_mode(execute)
    if mode == "kwargs":
        return execute(parsed, context=context)
    if mode == "positional":
        return execute(parsed, context)
    return execute(parsed)


async def _invoke_tool_callable_async(
    execute: Any, parsed: Any, context: ToolExecutionContext
) -> Any:
    is_async = inspect.iscoroutinefunction(execute) or inspect.iscoroutinefunction(
        getattr(execute, "__call__", None)
    )
    if is_async:
        output = _invoke_tool_callable(execute, parsed, context)
    else:
        output = await asyncio.to_thread(
            _invoke_tool_callable, execute, parsed, context
        )
    return await output if inspect.isawaitable(output) else output
