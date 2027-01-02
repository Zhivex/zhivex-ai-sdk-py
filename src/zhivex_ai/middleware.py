from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import stat
import tempfile
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Protocol

from ._sse import mark_truncated
from .errors import ParseError, ValidationError, ZhivexAIError, _CompatRuntimeError
from .messages import get_text_from_parts, result_messages
from .types import (
    CodeExecutionResultPart,
    FilePart,
    GeneratedCodePart,
    GenerateResult,
    GroundedGenerateResult,
    GroundingSource,
    GroundingSupport,
    ImagePart,
    LanguageModel,
    ModelGenerateInput,
    ModelMessage,
    ProviderDataPart,
    StreamErrorEvent,
    StreamEvent,
    StreamFinishEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    StreamToolResultEvent,
    TextPart,
    TokenUsage,
    ToolCall,
    ToolCallPart,
    ToolExecutionError,
    ToolExecutionResult,
    ToolResultPart,
)


_FILE_CACHE_TEMP_PREFIX = ".zhivex-generate-cache-"
_FILE_CACHE_TEMP_SUFFIX = ".tmp"
_FILE_CACHE_STALE_TEMP_SECONDS = 24 * 60 * 60
_FILE_CACHE_CLEANUP_SCAN_LIMIT = 256
_FILE_CACHE_CLEANUP_DELETE_LIMIT = 32


def _serialize_input(input: Any) -> str:
    def default(value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            return asdict(value)
        return getattr(value, "__dict__", str(value))

    return json.dumps(input, default=default, sort_keys=True)


class GenerateCache(Protocol):
    async def get(self, key: str) -> GenerateResult | None: ...

    async def set(self, key: str, value: GenerateResult) -> None: ...


@dataclass(slots=True)
class MiddlewareContext:
    model: LanguageModel
    input: ModelGenerateInput


MiddlewareNext = Callable[[], Awaitable[GenerateResult]]
GenerateMiddleware = Callable[[MiddlewareContext, MiddlewareNext], Awaitable[GenerateResult]]


async def _run_chain(
    model: LanguageModel,
    middlewares: list[GenerateMiddleware],
    input: ModelGenerateInput,
    terminal: MiddlewareNext,
) -> GenerateResult:
    index = -1

    async def run(position: int) -> GenerateResult:
        nonlocal index
        if position <= index:
            raise _CompatRuntimeError("Language model middleware called next() multiple times.")
        index = position
        if position >= len(middlewares):
            return await terminal()
        return await middlewares[position](MiddlewareContext(model=model, input=input), lambda: run(position + 1))

    return await run(0)


class _MiddlewareStream:
    """Run the generate middleware chain around one live provider stream."""

    def __init__(self, model: LanguageModel, input: ModelGenerateInput) -> None:
        self.model = model
        self.input = input
        self.events: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        self.opened = asyncio.Event()
        self.held: list[StreamEvent] = []
        self.called = False
        self.emitted = False

    async def consume(self) -> GenerateResult:
        self.called = True
        iterator = aiter(await self.model.stream(self.input))
        self.opened.set()
        parts: list[Any] = []
        finish: StreamFinishEvent | None = None
        try:
            async for event in iterator:
                if isinstance(event, StreamErrorEvent):
                    raise event.error if event.error is not None else ZhivexAIError("Model stream failed.")
                if isinstance(event, StreamTextDeltaEvent):
                    parts.append(TextPart(text=event.text_delta, provider_metadata=deepcopy(event.provider_metadata)))
                elif isinstance(event, StreamToolCallEvent):
                    parts.append(ToolCallPart(tool_call=event.tool_call))
                elif isinstance(event, StreamToolResultEvent):
                    parts.append(ToolResultPart(tool_result=event.tool_result))
                elif isinstance(event, StreamProviderDataEvent):
                    parts.append(ProviderDataPart(provider=event.provider, data=event.data))
                    if isinstance(event.data, dict) and event.data.get("type") == "responses_layout":
                        from .providers._responses_replay import restore_layout

                        parts = restore_layout(parts)
                elif isinstance(event, StreamFinishEvent):
                    finish = event
                    if event.finish_reason == "refusal":
                        parts = [part for part in parts if part.type != "text"]
                # Hold completion until outer middleware has finished.
                if finish is None:
                    self.emitted = True
                    self.events.put_nowait(event)
                else:
                    self.held.append(event)
        finally:
            close = getattr(iterator, "aclose", None)
            if close is not None:
                await close()
        if finish is None:
            # stream_text() rejects this stream, so middleware must see a failure.
            raise mark_truncated(ParseError(
                f'Stream from "{self.model.provider}/{self.model.model_id}" ended without a finish event.'
            ))
        return GenerateResult(
            messages=[ModelMessage(role="assistant", parts=parts)] if parts else [],
            text=get_text_from_parts(parts),
            finish_reason=finish.finish_reason,
            provider_finish_reason=finish.provider_finish_reason,
            usage=finish.usage,
        )


_ACTIVE_STREAM: ContextVar[_MiddlewareStream | None] = ContextVar("zhivex_middleware_stream", default=None)


def _result_events(result: GenerateResult) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    for message in result_messages(result):
        for part in message.parts:
            if isinstance(part, TextPart):
                events.append(StreamTextDeltaEvent(text_delta=part.text, provider_metadata=deepcopy(part.provider_metadata)))
            elif isinstance(part, ToolCallPart):
                events.append(StreamToolCallEvent(tool_call=part.tool_call))
            elif isinstance(part, ToolResultPart):
                events.append(StreamToolResultEvent(tool_result=part.tool_result))
            elif isinstance(part, ProviderDataPart):
                events.append(StreamProviderDataEvent(provider=part.provider, data=part.data))
    events.append(
        StreamFinishEvent(
            finish_reason=result.finish_reason,
            provider_finish_reason=result.provider_finish_reason,
            usage=result.usage,
        )
    )
    return events


class _MiddlewareEventStream:
    def __init__(self, state: _MiddlewareStream, task: asyncio.Task[GenerateResult]) -> None:
        self._state = state
        self._task = task
        self._events = self._iterate()

    def __aiter__(self) -> AsyncIterator[StreamEvent]:
        return self

    async def __anext__(self) -> StreamEvent:
        return await anext(self._events)

    async def _iterate(self):
        try:
            while (event := await self._state.events.get()) is not None:
                yield event
            result = await self._task
            state = self._state
            # Replay results produced without consuming a provider stream,
            # such as cache hits or fallbacks before the first event.
            replay = not state.called or not (state.held or state.emitted)
            for event in _result_events(result) if replay else state.held:
                yield event
        finally:
            await self._stop()

    async def _stop(self) -> None:
        if not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def aclose(self) -> None:
        await self._events.aclose()
        await self._stop()


async def _stream_through_chain(
    model: LanguageModel, middlewares: list[GenerateMiddleware], input: ModelGenerateInput
) -> AsyncIterator[StreamEvent]:
    state = _MiddlewareStream(model, input)
    token = _ACTIVE_STREAM.set(state)
    try:
        task = asyncio.create_task(_run_chain(model, middlewares, input, state.consume))
    finally:
        _ACTIVE_STREAM.reset(token)

    def settle(done: asyncio.Task[GenerateResult]) -> None:
        state.opened.set()
        state.events.put_nowait(None)
        if not done.cancelled():
            done.exception()

    task.add_done_callback(settle)
    stream = _MiddlewareEventStream(state, task)
    try:
        # Preserve eager failures from middleware and from opening the stream.
        await state.opened.wait()
        if task.done() and not state.emitted:
            task.result()
    except BaseException:
        await stream.aclose()
        raise
    return stream


def wrap_language_model(model: LanguageModel, middlewares: list[GenerateMiddleware]) -> LanguageModel:
    if not middlewares:
        return model

    class WrappedLanguageModel:
        provider = model.provider
        model_id = model.model_id
        capabilities = model.capabilities
        portable = bool(getattr(model, "portable", False))

        async def generate(self, input: ModelGenerateInput) -> GenerateResult:
            return await _run_chain(model, middlewares, input, lambda: model.generate(input))

        async def stream(self, input: ModelGenerateInput):
            return await _stream_through_chain(model, middlewares, input)

    return WrappedLanguageModel()


def create_telemetry_middleware(*, on_event: Callable[[dict[str, Any]], Awaitable[None] | None]) -> GenerateMiddleware:
    async def middleware(context: MiddlewareContext, next: MiddlewareNext) -> GenerateResult:
        started_at = int(time.time() * 1000)
        maybe = on_event({"type": "generate-start", "model": context.model, "input": context.input, "startedAt": started_at})
        if maybe is not None:
            await maybe
        try:
            output = await next()
            finished_at = int(time.time() * 1000)
            maybe = on_event(
                {
                    "type": "generate-finish",
                    "model": context.model,
                    "input": context.input,
                    "output": output,
                    "startedAt": started_at,
                    "finishedAt": finished_at,
                    "latencyMs": finished_at - started_at,
                }
            )
            if maybe is not None:
                await maybe
            return output
        except Exception as error:
            finished_at = int(time.time() * 1000)
            maybe = on_event(
                {
                    "type": "generate-error",
                    "model": context.model,
                    "input": context.input,
                    "error": error,
                    "startedAt": started_at,
                    "finishedAt": finished_at,
                    "latencyMs": finished_at - started_at,
                }
            )
            if maybe is not None:
                await maybe
            raise

    return middleware


def _is_cacheable(result: GenerateResult) -> bool:
    # A failed generation is not a reusable completion.
    return getattr(result, "finish_reason", None) != "error"


def create_cached_generate_middleware(
    *,
    cache: GenerateCache,
    get_key: Callable[[ModelGenerateInput, LanguageModel], str] | None = None,
) -> GenerateMiddleware:
    in_flight: dict[str, asyncio.Task[GenerateResult]] = {}
    in_flight_lock = asyncio.Lock()

    def consume_task_exception(task: asyncio.Task[GenerateResult]) -> None:
        if not task.cancelled():
            task.exception()

    async def resolve(key: str, next: MiddlewareNext) -> GenerateResult:
        try:
            cached = await cache.get(key)
            if cached is not None:
                return cached
            output = await next()
            if _is_cacheable(output):
                await cache.set(key, output)
            return output
        finally:
            task = asyncio.current_task()
            async with in_flight_lock:
                if in_flight.get(key) is task:
                    del in_flight[key]

    async def middleware(context: MiddlewareContext, next: MiddlewareNext) -> GenerateResult:
        key = get_key(context.input, context.model) if get_key else _serialize_input(
            {"provider": context.model.provider, "model_id": context.model.model_id, "input": context.input}
        )
        active = _ACTIVE_STREAM.get()
        if active is not None:
            # A live stream belongs to its consumer, so it is not coalesced.
            cached = await cache.get(key)
            if cached is not None:
                return cached
            output = await next()
            if _is_cacheable(output):
                await cache.set(key, output)
            return output
        async with in_flight_lock:
            task = in_flight.get(key)
            if task is None:
                task = asyncio.create_task(resolve(key, next))
                task.add_done_callback(consume_task_exception)
                in_flight[key] = task
        return await asyncio.shield(task)

    return middleware


class InMemoryGenerateCache:
    def __init__(self) -> None:
        self._store: dict[str, GenerateResult] = {}

    async def get(self, key: str) -> GenerateResult | None:
        return self._store.get(key)

    async def set(self, key: str, value: GenerateResult) -> None:
        self._store[key] = value


def create_in_memory_generate_cache() -> InMemoryGenerateCache:
    return InMemoryGenerateCache()


_PART_TYPES: dict[str, Any] = {
    "text": TextPart,
    "image": ImagePart,
    "file": FilePart,
    "provider-data": ProviderDataPart,
    "tool-call": ToolCallPart,
    "tool-result": ToolResultPart,
    "generated-code": GeneratedCodePart,
    "code-result": CodeExecutionResultPart,
}
_GROUNDED_FIELDS = {item.name for item in fields(GroundedGenerateResult)} - {item.name for item in fields(GenerateResult)}


def _cached_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("Expected a cached JSON object.")
    return value


def _cached_list(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError("Expected a cached JSON array.")
    return value


def _cached_part(value: Any) -> Any:
    payload = dict(_cached_object(value))
    part_type = payload.get("type")
    if not isinstance(part_type, str) or part_type not in _PART_TYPES:
        raise TypeError("Unknown cached content part type.")
    if part_type == "tool-call":
        payload["tool_call"] = ToolCall(**_cached_object(payload.get("tool_call")))
    elif part_type == "tool-result":
        tool_result = dict(_cached_object(payload.get("tool_result")))
        if tool_result.get("error") is not None:
            tool_result["error"] = ToolExecutionError(**_cached_object(tool_result["error"]))
        payload["tool_result"] = ToolExecutionResult(**tool_result)
    return _PART_TYPES[part_type](**payload)


def _cached_message(value: Any) -> ModelMessage:
    payload = dict(_cached_object(value))
    payload["parts"] = [_cached_part(part) for part in _cached_list(payload.get("parts"))]
    return ModelMessage(**payload)


def _cached_result(value: dict[str, Any]) -> GenerateResult:
    payload = dict(value)
    if payload.get("message") is not None:
        payload["message"] = _cached_message(payload["message"])
    if payload.get("messages") is not None:
        payload["messages"] = [_cached_message(message) for message in _cached_list(payload["messages"])]
    if payload.get("usage") is not None:
        payload["usage"] = TokenUsage(**_cached_object(payload["usage"]))
    if _GROUNDED_FIELDS & payload.keys():
        if "sources" in payload:
            payload["sources"] = [GroundingSource(**_cached_object(item)) for item in _cached_list(payload["sources"])]
        if "supports" in payload:
            payload["supports"] = [GroundingSupport(**_cached_object(item)) for item in _cached_list(payload["supports"])]
        return GroundedGenerateResult(**payload)
    return GenerateResult(**payload)


class FileGenerateCache:
    def __init__(self, dir: str) -> None:
        self._dir = Path(dir)

    @staticmethod
    def _digest(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self._dir / f"{self._digest(key)}.json"

    def _temp_prefix(self, key: str) -> str:
        return f"{_FILE_CACHE_TEMP_PREFIX}{self._digest(key)}-"

    @staticmethod
    def _corrupt_entry(path: Path) -> ValidationError:
        return ValidationError(
            f'File generate cache entry "{path.name}" is corrupt, incompatible, or not a regular file.'
        )

    async def get(self, key: str) -> GenerateResult | None:
        return await asyncio.to_thread(self._get_sync, key)

    def _get_sync(self, key: str) -> GenerateResult | None:
        path = self._path(key)
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0)
        no_follow = getattr(os, "O_NOFOLLOW", 0)
        if no_follow:
            flags |= no_follow
        else:
            try:
                if stat.S_ISLNK(os.lstat(path).st_mode):
                    raise self._corrupt_entry(path)
            except FileNotFoundError:
                return None

        descriptor: int | None = None
        try:
            descriptor = os.open(path, flags)
        except FileNotFoundError:
            return None
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise self._corrupt_entry(path) from error
            raise

        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise self._corrupt_entry(path)
            with os.fdopen(descriptor, "r", encoding="utf-8") as handle:
                descriptor = None
                payload = json.load(handle)
            if not isinstance(payload, dict):
                raise self._corrupt_entry(path)
            return _cached_result(payload)
        except (ValueError, TypeError, RecursionError) as error:
            raise self._corrupt_entry(path) from error
        finally:
            if descriptor is not None:
                os.close(descriptor)

    async def set(self, key: str, value: GenerateResult) -> None:
        await asyncio.to_thread(self._set_sync, key, value)

    def _set_sync(self, key: str, value: GenerateResult) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        serializable = json.loads(_serialize_input(value))
        payload = json.dumps(serializable, separators=(",", ":"), sort_keys=True)
        self._cleanup_stale_temp_files(key)

        descriptor: int | None = None
        temp_path: str | None = None
        try:
            descriptor, temp_path = tempfile.mkstemp(
                dir=self._dir,
                prefix=self._temp_prefix(key),
                suffix=_FILE_CACHE_TEMP_SUFFIX,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                descriptor = None
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())

            os.replace(temp_path, self._path(key))
            temp_path = None
            self._fsync_directory()
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except FileNotFoundError:
                    pass

    def _cleanup_stale_temp_files(self, key: str) -> None:
        prefix = self._temp_prefix(key)
        cutoff = time.time() - _FILE_CACHE_STALE_TEMP_SECONDS
        deleted = 0
        try:
            with os.scandir(self._dir) as entries:
                for scanned, entry in enumerate(entries):
                    if scanned >= _FILE_CACHE_CLEANUP_SCAN_LIMIT or deleted >= _FILE_CACHE_CLEANUP_DELETE_LIMIT:
                        break
                    if not entry.name.startswith(prefix) or not entry.name.endswith(_FILE_CACHE_TEMP_SUFFIX):
                        continue
                    try:
                        metadata = entry.stat(follow_symlinks=False)
                        if not stat.S_ISREG(metadata.st_mode) or metadata.st_mtime > cutoff:
                            continue
                        os.unlink(entry.path)
                        deleted += 1
                    except (FileNotFoundError, PermissionError):
                        continue
        except (FileNotFoundError, PermissionError):
            return

    def _fsync_directory(self) -> None:
        if os.name == "nt":
            return
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
        try:
            descriptor = os.open(self._dir, flags)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EINVAL, errno.ENOTSUP}:
                return
            raise
        try:
            os.fsync(descriptor)
        except OSError as error:
            if error.errno not in {errno.EBADF, errno.EINVAL, errno.ENOTSUP}:
                raise
        finally:
            os.close(descriptor)


def create_file_generate_cache(*, dir: str) -> FileGenerateCache:
    return FileGenerateCache(dir)


@dataclass(slots=True)
class CircuitBreakerState:
    failures: int = 0
    opened_at: int | None = None


class CircuitBreakerOpenError(ZhivexAIError, RuntimeError):
    """Raised while a circuit breaker rejects calls. Also a RuntimeError for compatibility."""

    def __init__(self, provider: str, model_id: str, *, retry_after_ms: int) -> None:
        super().__init__(f'Circuit breaker open for model "{provider}/{model_id}".')
        self.provider = provider
        self.model_id = model_id
        self.retry_after_ms = retry_after_ms


def create_circuit_breaker_middleware(
    *,
    failure_threshold: int = 3,
    cooldown_ms: int = 30_000,
    is_failure: Callable[[Exception], bool] | None = None,
    on_state_change: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
) -> GenerateMiddleware:
    states: dict[tuple[str, str], CircuitBreakerState] = {}
    threshold = max(1, failure_threshold)
    cooldown = max(0, cooldown_ms)

    async def emit(payload: dict[str, Any]) -> None:
        if on_state_change is None:
            return
        maybe = on_state_change(payload)
        if maybe is not None:
            await maybe

    async def middleware(context: MiddlewareContext, next: MiddlewareNext) -> GenerateResult:
        provider, model_id = context.model.provider, context.model.model_id
        state = states.setdefault((provider, model_id), CircuitBreakerState())
        now = int(time.time() * 1000)
        if state.opened_at and now - state.opened_at < cooldown:
            raise CircuitBreakerOpenError(provider, model_id, retry_after_ms=cooldown - (now - state.opened_at))
        if state.opened_at and now - state.opened_at >= cooldown:
            await emit({"failures": state.failures, "openedAt": state.opened_at, "model": context.model, "status": "half-open"})
        try:
            result = await next()
            state.failures = 0
            state.opened_at = None
            await emit({"failures": state.failures, "openedAt": state.opened_at, "model": context.model, "status": "closed"})
            return result
        except Exception as error:
            if is_failure is not None and not is_failure(error):
                raise
            state.failures += 1
            if state.failures >= threshold:
                state.opened_at = int(time.time() * 1000)
                await emit({"failures": state.failures, "openedAt": state.opened_at, "model": context.model, "status": "open"})
            raise

    return middleware
