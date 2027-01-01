from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterable
from types import SimpleNamespace
from typing import Any, Literal, cast

from ._json_schema import _SchemaValidationError
from ._streaming import Broadcast, DEFAULT_STREAM_BUFFER_SIZE, OwnedStream
from ._tracing import traced_generate, traced_stream
from .errors import ParseError, UnsupportedFeatureError, ValidationError
from .generate_text import generate_text, stream_text
from .messages import create_text_message
from .schema import create_schema_adapter
from .types import (
    GenerateObjectOutput,
    ModelMessage,
    ObjectStreamEvent,
    StreamObjectCompleteEvent,
    StreamObjectDeltaEvent,
    StreamObjectPartialEvent,
    StreamEvent,
    StreamTextDeltaEvent,
    StructuredOutputConfig,
    StreamTextResult,
)

ObjectMode = Literal["native", "prompted"]
_FENCED_JSON = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\r?\n?(.*?)\r?\n?[ \t]*```", re.DOTALL)


def _resolve_object_mode(requested_mode: str, native_allowed: bool) -> ObjectMode:
    if requested_mode not in ("auto", "native", "prompted"):
        raise ValidationError('The structured output "mode" must be "auto", "native", or "prompted".')
    object_mode = "native" if requested_mode == "auto" and native_allowed else requested_mode
    if object_mode == "auto":
        object_mode = "prompted"
    if object_mode == "native" and not native_allowed:
        raise UnsupportedFeatureError("Model does not support native structured output.")
    return cast(ObjectMode, object_mode)


def _with_structured_prompt(
    *,
    prompt: str | None,
    messages: list[ModelMessage] | None,
    object_mode: ObjectMode,
    schema: Any,
    schema_name: str | None = None,
    schema_description: str | None = None,
) -> tuple[str | None, list[ModelMessage] | None]:
    if object_mode != "prompted":
        return prompt, messages
    details = []
    if schema_description:
        details.append(f"Structured output description: {schema_description}")
    if schema_name:
        details.append(f"Structured output name: {schema_name}.")
    details.append("Return only valid JSON matching this JSON Schema:")
    details.append(json.dumps(create_schema_adapter(schema).json_schema(), separators=(",", ":"), ensure_ascii=False))
    suffix = "\n".join(details)
    if messages is not None:
        return None, [*messages, create_text_message("system", suffix)]
    if prompt is not None:
        return f"{prompt}\n\n{suffix}", None
    return None, None


def _parse_object(text: str, schema: Any) -> Any:
    try:
        fenced = _FENCED_JSON.fullmatch(text.strip())
        payload = json.loads(fenced.group(1) if fenced else text)
    except Exception as error:
        raise ParseError("Model response is not valid JSON.") from error
    adapter = create_schema_adapter(schema)
    try:
        return adapter.validate_python(payload)
    except Exception as error:
        raise _SchemaValidationError(f"Model response does not match the requested schema: {error}") from error


def _parse_result_object(result: Any, schema: Any) -> Any:
    try:
        return _parse_object(result.text, schema)
    except (ParseError, ValidationError) as error:
        # Lets the gateway recognize a declined answer behind the parse failure.
        cast(Any, error)._zhivex_generation = SimpleNamespace(
            finish_reason=result.finish_reason, provider_finish_reason=result.provider_finish_reason,
        )
        raise


def _repair_partial_json(text: str) -> str | None:
    start = -1
    for idx, char in enumerate(text):
        if char in "{[":
            start = idx
            break
    if start == -1:
        return None
    slice_text = text[start:].strip()
    if not slice_text:
        return None
    closers: list[str] = []
    in_string = False
    escaped = False
    last_token = "other"
    for char in slice_text:
        if in_string:
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
                continue
            if char == '"':
                in_string = False
                last_token = "value"
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            closers.append("}")
            last_token = "other"
            continue
        if char == "[":
            closers.append("]")
            last_token = "other"
            continue
        if char in "}]":
            if closers and closers[-1] == char:
                closers.pop()
            last_token = "value"
            continue
        if char == ":":
            last_token = "colon"
            continue
        if char == ",":
            last_token = "comma"
            continue
        if not char.isspace():
            last_token = "value"
    repaired = slice_text.rstrip()
    if in_string:
        repaired += '"'
    if last_token == "colon":
        repaired += " null"
    if last_token == "comma":
        repaired = repaired.rstrip(", ")
    return repaired + "".join(reversed(closers))


def _parse_partial_object(text: str) -> Any | None:
    repaired = _repair_partial_json(text)
    if not repaired:
        return None
    try:
        return json.loads(repaired)
    except Exception:
        return None


async def _object_events(events: AsyncIterable[ObjectStreamEvent]) -> AsyncIterable[ObjectStreamEvent]:
    """Rebuild cumulative values per reader so replay retains only the deltas."""
    text = ""
    last_partial: Any = None
    async for event in events:
        yield event
        if isinstance(event, StreamTextDeltaEvent):
            text += event.text_delta
            yield StreamObjectDeltaEvent(text_delta=event.text_delta, partial_text=text)
            partial = _parse_partial_object(text)
            if partial is not None and partial != last_partial:
                last_partial = partial
                yield StreamObjectPartialEvent(partial_object=partial)


class _StreamObjectResult(OwnedStream[GenerateObjectOutput]):
    def __init__(self, task: asyncio.Task[GenerateObjectOutput], broadcast: Broadcast[ObjectStreamEvent], upstream: StreamTextResult) -> None:
        self._runner = task
        self._broadcast = broadcast
        self._upstream = upstream

    async def aclose(self) -> None:
        try:
            await super().aclose()
        finally:
            await self._upstream.aclose()

    def event_stream(self) -> AsyncIterable[ObjectStreamEvent]:
        return _object_events(self._broadcast.stream())

    def text_stream(self) -> AsyncIterable[str]:
        async def generator() -> AsyncIterable[str]:
            async for event in self._broadcast.stream():
                if isinstance(event, StreamTextDeltaEvent):
                    yield event.text_delta

        return generator()

    def partial_object_stream(self) -> AsyncIterable[Any]:
        async def generator() -> AsyncIterable[Any]:
            async for event in self.event_stream():
                if isinstance(event, StreamObjectPartialEvent):
                    yield event.partial_object

        return generator()

    async def collect(self) -> GenerateObjectOutput:
        return await self._runner


@traced_generate
async def generate_object(
    *,
    model: Any,
    schema: Any,
    prompt: str | None = None,
    messages: list[ModelMessage] | None = None,
    system: str | None = None,
    mode: str = "auto",
    schema_name: str | None = None,
    schema_description: str | None = None,
    **kwargs: Any,
) -> GenerateObjectOutput:
    object_mode = _resolve_object_mode(mode, model.capabilities.structured_output)
    prompt, messages = _with_structured_prompt(
        prompt=prompt, messages=messages, object_mode=object_mode,
        schema=schema, schema_name=schema_name, schema_description=schema_description,
    )
    structured_output = (
        StructuredOutputConfig(
            schema=schema,
            mode="native",
            name=schema_name,
            description=schema_description,
        )
        if object_mode == "native"
        else None
    )
    text_result = await generate_text(
        model=model,
        prompt=prompt,
        messages=messages,
        system=system,
        structured_output=structured_output,
        **kwargs,
    )
    return GenerateObjectOutput(
        text=text_result.text,
        finish_reason=text_result.finish_reason,
        provider_finish_reason=text_result.provider_finish_reason,
        usage=text_result.usage,
        steps=text_result.steps,
        messages=text_result.messages,
        tool_results=text_result.tool_results,
        object=_parse_result_object(text_result, schema),
        object_mode=object_mode,
    )


@traced_stream
def stream_object(
    *,
    model: Any,
    schema: Any,
    prompt: str | None = None,
    messages: list[ModelMessage] | None = None,
    system: str | None = None,
    mode: str = "auto",
    schema_name: str | None = None,
    schema_description: str | None = None,
    stream_buffer_size: int | None = DEFAULT_STREAM_BUFFER_SIZE,
    **kwargs: Any,
) -> _StreamObjectResult:
    object_mode = _resolve_object_mode(mode, model.capabilities.structured_output)
    prompt, messages = _with_structured_prompt(
        prompt=prompt, messages=messages, object_mode=object_mode,
        schema=schema, schema_name=schema_name, schema_description=schema_description,
    )
    structured_output = (
        StructuredOutputConfig(
            schema=schema,
            mode="native",
            name=schema_name,
            description=schema_description,
        )
        if object_mode == "native"
        else None
    )
    broadcast = Broadcast[ObjectStreamEvent](max_events=stream_buffer_size)
    on_event = kwargs.pop("on_event", None)

    async def forward(event: StreamEvent) -> None:
        if on_event is not None:
            await on_event(event)
        await broadcast.publish(event)

    text_result = stream_text(
        model=model,
        prompt=prompt,
        messages=messages,
        system=system,
        structured_output=structured_output,
        stream_buffer_size=1,
        on_event=forward,
        **kwargs,
    )

    async def runner() -> GenerateObjectOutput:
        try:
            final = await text_result.collect()
            obj = _parse_result_object(final, schema)
            await broadcast.publish(StreamObjectCompleteEvent(object=obj))
            return GenerateObjectOutput(
                text=final.text,
                finish_reason=final.finish_reason,
                provider_finish_reason=final.provider_finish_reason,
                usage=final.usage,
                steps=final.steps,
                messages=final.messages,
                tool_results=final.tool_results,
                object=obj,
                object_mode=object_mode,
            )
        finally:
            await text_result.aclose()
            await broadcast.close()

    return _StreamObjectResult(asyncio.create_task(runner()), broadcast, text_result)
