from __future__ import annotations

import json
from collections.abc import AsyncIterable, Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, cast

from ._http import ResponseLike, _split_lines
from ._streaming import OwnedStream
from .errors import ParseError, ProviderConnectionError, ProviderHTTPError, ProviderResponseError, _response_headers
from .types import MessageRole, UIMessage, UIMessageChunk
from .ui import (
    _resolve_allowed_roles,
    _ui_message_from_payload,
    deserialize_ui_message,
    serialize_ui_message,
    serialize_ui_message_chunk,
    to_ui_message_stream,
)

DEFAULT_MAX_SSE_EVENT_BYTES = 1 * 1024 * 1024
DEFAULT_MAX_UI_MESSAGE_REQUEST_BYTES = 1 * 1024 * 1024
DEFAULT_MAX_UI_MESSAGES = 1_000


@dataclass(slots=True)
class HTTPResponse:
    body: str | bytes | AsyncIterable[bytes]
    status_code: int = 200
    headers: dict[str, str] = field(default_factory=dict)


async def stream_sse(response: ResponseLike):
    if response.status_code >= 400:
        raise ProviderHTTPError(
            f"Streaming request failed with status {response.status_code}.",
            response.status_code,
            response_body=await response.text(),
            response_headers=_response_headers(response),
        )

    async for event in _parse_sse_events(response.iter_lines()):
        yield event


async def _parse_sse_events(lines: AsyncIterable[str], *, max_event_bytes: int = DEFAULT_MAX_SSE_EVENT_BYTES):
    event_name: str | None = None
    data_lines: list[str] = []
    data_bytes = 0

    async for line in lines:
        if line == "":
            if data_lines:
                yield {"event": event_name, "data": "\n".join(data_lines)}
            event_name = None
            data_lines = []
            data_bytes = 0
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
            continue
        if line.startswith("data:"):
            data = line.removeprefix("data:").strip()
            data_bytes += len(data.encode("utf-8")) + 1
            if data_bytes > max_event_bytes:
                raise ParseError(f"SSE event exceeded maximum size of {max_event_bytes} bytes.")
            data_lines.append(data)

    if data_lines:
        yield {"event": event_name, "data": "\n".join(data_lines)}


def _serialize_sse_error(error: BaseException) -> dict[str, Any]:
    # SSE payloads reach end users, so exception text and provider bodies stay server-side.
    # Report the public class for private compatibility subclasses.
    public = next((cls for cls in type(error).__mro__ if not cls.__name__.startswith("_")), type(error))
    payload: dict[str, Any] = {"type": public.__name__, "message": "Stream failed."}
    if isinstance(error, ProviderHTTPError):
        payload.update(status=error.status, retryable=error.retryable)
    elif isinstance(error, (ProviderConnectionError, ProviderResponseError)):
        payload["retryable"] = error.retryable
    return payload


def _normalize_sse_data(value: Any) -> str:
    if is_dataclass(value) and not isinstance(value, type):
        error = getattr(value, "error", None)
        if isinstance(error, BaseException):
            # asdict() deep-copies exceptions, which fails for several SDK errors.
            data = {item.name: getattr(value, item.name) for item in fields(value) if item.name != "error"}
            data["error"] = _serialize_sse_error(error)
            payload = json.dumps(data)
        else:
            payload = json.dumps(asdict(value))
    else:
        payload = value if isinstance(value, str) else json.dumps(value)
    return "\n".join(f"data: {line}" for line in payload.split("\n"))


def to_sse_stream(source: AsyncIterable[Any], *, event: str | Callable[[Any], str | None] | None = None):
    async def generator():
        async for value in source:
            event_name = event(value) if callable(event) else event
            event_line = f"event: {event_name}\n" if event_name else ""
            yield f"{event_line}{_normalize_sse_data(value)}\n\n".encode("utf-8")

    return generator()


def to_sse_response(
    source: AsyncIterable[Any],
    *,
    event: str | Callable[[Any], str | None] | None = None,
    status_code: int = 200,
    headers: Mapping[str, str] | None = None,
) -> HTTPResponse:
    merged_headers = {
        "content-type": "text/event-stream; charset=utf-8",
        "cache-control": "no-cache, no-transform",
        "connection": "keep-alive",
        **dict(headers or {}),
    }
    return HTTPResponse(body=to_sse_stream(source, event=event), status_code=status_code, headers=merged_headers)


def to_text_stream(result: Any):
    async def generator():
        async for chunk in result.text_stream():
            yield chunk.encode("utf-8")
        # Object and agent text streams end silently on failure; surface it here.
        if isinstance(result, OwnedStream):
            await result._raise_for_failure()

    return generator()


def to_text_stream_response(result: Any, *, status_code: int = 200, headers: Mapping[str, str] | None = None) -> HTTPResponse:
    return HTTPResponse(
        body=to_text_stream(result),
        status_code=status_code,
        headers={"content-type": "text/plain; charset=utf-8", **dict(headers or {})},
    )


def to_ui_message_stream_response(
    source: Any,
    *,
    message_id: str | None = None,
    status_code: int = 200,
    headers: Mapping[str, str] | None = None,
    error_mapper: Callable[[Any], str | Awaitable[str]] | None = None,
) -> HTTPResponse:
    ui_stream = to_ui_message_stream(source, message_id, error_mapper=error_mapper)
    return to_sse_response(ui_stream, event=lambda chunk: chunk.type, status_code=status_code, headers=headers)


def _request_too_large(max_body_bytes: int) -> ParseError:
    return ParseError(f"UI message request exceeded maximum size of {max_body_bytes} bytes.")


def _header_value(headers: Mapping[Any, Any], name: str) -> str | None:
    lowered_name = name.lower()
    for key, value in headers.items():
        if str(key).lower() == lowered_name:
            return str(value)
    return None


def _enforce_request_bytes(raw: bytes, max_body_bytes: int) -> bytes:
    if len(raw) > max_body_bytes:
        raise _request_too_large(max_body_bytes)
    return raw


async def _read_request_text(request: Any, *, max_body_bytes: int) -> tuple[str, str]:
    if max_body_bytes < 0:
        raise ParseError('The "max_body_bytes" field must be at least 0.')
    if isinstance(request, bytes):
        return _enforce_request_bytes(request, max_body_bytes).decode("utf-8"), "application/json"
    if isinstance(request, str):
        raw = _enforce_request_bytes(request.encode("utf-8"), max_body_bytes)
        return raw.decode("utf-8"), "application/json"

    headers = getattr(request, "headers", {}) or {}
    content_type = ""
    if isinstance(headers, Mapping):
        content_type = _header_value(headers, "content-type") or ""
        declared_length = _header_value(headers, "content-length")
        if declared_length is not None:
            try:
                parsed_length = int(declared_length)
            except ValueError:
                raise ParseError("UI message request contained an invalid Content-Length header.") from None
            if parsed_length < 0:
                raise ParseError("UI message request contained an invalid Content-Length header.")
            if parsed_length > max_body_bytes:
                raise _request_too_large(max_body_bytes)

    # Starlette/FastAPI Request exposes stream(). Prefer it so chunked bodies
    # are rejected while being received instead of after json()/body() has
    # already allocated the complete request.
    if hasattr(request, "stream") and callable(request.stream):
        streamed_body = bytearray()
        async for chunk in request.stream():
            streamed_body.extend(chunk)
            if len(streamed_body) > max_body_bytes:
                raise _request_too_large(max_body_bytes)
        return bytes(streamed_body).decode("utf-8"), content_type
    if hasattr(request, "body") and callable(request.body):
        body = await request.body()
        return _enforce_request_bytes(bytes(body), max_body_bytes).decode("utf-8"), content_type
    if hasattr(request, "text"):
        text = await request.text()
        raw = _enforce_request_bytes(text.encode("utf-8"), max_body_bytes)
        return raw.decode("utf-8"), content_type
    if hasattr(request, "read"):
        raw = await request.read()
        return _enforce_request_bytes(bytes(raw), max_body_bytes).decode("utf-8"), content_type

    raise ParseError("Unsupported UI message request type.")


async def parse_ui_message_request(
    request: Any,
    *,
    max_body_bytes: int = DEFAULT_MAX_UI_MESSAGE_REQUEST_BYTES,
    max_messages: int = DEFAULT_MAX_UI_MESSAGES,
    allowed_roles: Iterable[MessageRole] | None = None,
) -> list[UIMessage]:
    """Parse client UI messages. ``system`` is rejected unless ``allowed_roles`` includes it."""
    resolved_roles = _resolve_allowed_roles(allowed_roles)
    try:
        text, content_type = await _read_request_text(request, max_body_bytes=max_body_bytes)
    except UnicodeError as error:
        raise ParseError("UI message request is not valid UTF-8.") from error
    if "application/json" in content_type or isinstance(request, (str, bytes)):
        try:
            payload = json.loads(text) if text.strip() else []
        except (ValueError, RecursionError) as error:
            raise ParseError("UI message request is not valid JSON.") from error
        if not isinstance(payload, list):
            raise ParseError("UI message request must be a JSON array of messages.")
        if len(payload) > max_messages:
            raise ParseError(f"UI message request exceeded maximum message count of {max_messages}.")
        return [_ui_message_from_payload(item, resolved_roles) for item in payload]
    if not text.strip():
        return []
    lines = _split_lines(text.strip())
    if len(lines) > max_messages:
        raise ParseError(f"UI message request exceeded maximum message count of {max_messages}.")
    return [deserialize_ui_message(line, allowed_roles=cast(frozenset[MessageRole], resolved_roles)) for line in lines]


def create_ui_message_json_response(messages: list[UIMessage], *, status_code: int = 200, headers: Mapping[str, str] | None = None) -> HTTPResponse:
    return HTTPResponse(
        body=json.dumps([json.loads(serialize_ui_message(message)) for message in messages]),
        status_code=status_code,
        headers={"content-type": "application/json; charset=utf-8", **dict(headers or {})},
    )


def create_ui_message_lines_response(messages: list[UIMessage], *, status_code: int = 200, headers: Mapping[str, str] | None = None) -> HTTPResponse:
    return HTTPResponse(
        body="\n".join(serialize_ui_message(message) for message in messages),
        status_code=status_code,
        headers={"content-type": "application/x-ndjson; charset=utf-8", **dict(headers or {})},
    )


def to_ui_message_chunk_lines(source: AsyncIterable[UIMessageChunk]):
    async def generator():
        async for chunk in source:
            yield f"{serialize_ui_message_chunk(chunk)}\n".encode("utf-8")

    return generator()
