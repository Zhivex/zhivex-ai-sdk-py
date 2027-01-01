"""Shared transport and encoding helpers for provider media clients."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import mimetypes
import re
import wave
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

from .._http import DEFAULT_TIMEOUT_MS, Fetcher, ResponseLike
from ..errors import ConfigurationError, ParseError, ProviderHTTPError, UnsupportedFeatureError, ValidationError
from ..messages import is_callable_tool_definition
from ..realtime import (
    RealtimeConnection, RealtimeConnectionFactory, WebSocketRealtimeConnection, open_websocket_connection,
    tool_result_payload,
)
from ..runtime import with_retry
from ..schema import create_schema_adapter
from ..types import (
    AgentCapabilities, AudioInput, ModelCapabilities, RealtimeConnectOptions, RetryOptions, ToolCall,
    ToolExecutionResult,
)
from .base import ProviderAdapter, ProviderBundle, resolve_provider_adapter

_ClientT = TypeVar("_ClientT")


def media_capabilities(**enabled: bool) -> ModelCapabilities:
    values: dict[str, Any] = dict.fromkeys((
        "streaming", "tools", "structured_output", "json_mode", "tool_choice", "parallel_tool_calls",
        "vision", "files", "audio_input", "audio_output", "embeddings", "reasoning", "web_search",
    ), False)
    values.update(enabled)
    return ModelCapabilities(**values, agent_capabilities=AgentCapabilities())


TRANSCRIPTION_CAPABILITIES = media_capabilities(audio_input=True)
SPEECH_CAPABILITIES = media_capabilities(audio_output=True)


def register_client(adapter: ProviderAdapter, name: str, factory: Callable[[], Any]) -> None:
    adapter.extensions.register(name, factory)


def resolve_client(provider: ProviderAdapter | ProviderBundle, name: str, kind: type[_ClientT]) -> _ClientT:
    adapter = resolve_provider_adapter(provider)
    client = adapter.extensions.registered(name)
    if not isinstance(client, kind):
        raise UnsupportedFeatureError(f'Provider "{adapter.name}" does not expose {kind.__name__}.')
    return client


def required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f'"{name}" must be a non-empty string.')
    return value


def path_id(value: str) -> str:
    if required_text(value, "id") in {".", ".."}:
        raise ValidationError("Invalid resource ID.")
    return quote(value, safe="")


def decode_base64(value: Any, label: str) -> bytes:
    if not isinstance(value, str):
        raise ParseError(f"{label} is not base64 text.")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ParseError(f"{label} contains invalid base64.") from None


def input_bytes(data: bytes | bytearray | memoryview | str, label: str = "audio") -> bytes:
    """Return raw bytes; string inputs are base64, as elsewhere in the SDK."""
    if isinstance(data, str):
        if data.startswith("data:"):
            data = data.partition(",")[2]
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise ValidationError(f"{label} text input must be base64.") from None
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
    else:
        raise ValidationError(f"{label} input must be bytes or base64 text.")
    if not raw:
        raise ValidationError(f"{label} input is empty.")
    return raw


def base_media_type(media_type: str) -> str:
    return media_type.split(";", 1)[0].strip().lower()


_EXTENSIONS = {
    "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
    "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/ogg": "ogg", "audio/opus": "opus", "audio/flac": "flac",
    "audio/x-flac": "flac", "audio/webm": "webm", "audio/aac": "aac", "audio/pcm": "pcm",
}


def audio_upload(audio: AudioInput) -> tuple[str, bytes, str]:
    media_type = base_media_type(audio.media_type)
    filename = audio.filename or f"audio.{_EXTENSIONS.get(media_type, 'bin')}"
    return filename, input_bytes(audio.data), media_type


def form_value(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def pcm_to_wav(pcm: bytes, *, rate: int = 24_000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(pcm)
    return buffer.getvalue()


def websocket_url(base_url: str, path: str, query: Mapping[str, str] | None = None) -> str:
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.query or parsed.fragment:
        raise ValidationError("base_url must be an HTTP(S) URL without query or fragment.")
    return urlunsplit((
        "wss" if parsed.scheme == "https" else "ws", parsed.netloc,
        parsed.path.rstrip("/") + path, urlencode(query or {}), "",
    ))


def timeout_seconds(options: RetryOptions | None) -> float:
    value = options.timeout_ms if options and options.timeout_ms is not None else DEFAULT_TIMEOUT_MS
    if value <= 0:
        raise ValidationError("timeout_ms must be positive.")
    return value / 1000


async def retrying(operation: Callable[[], Any], options: RetryOptions | None) -> Any:
    return await with_retry(
        operation,
        max_retries=options.max_retries if options and options.max_retries is not None else 0,
        retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
    )


async def open_connection(
    provider: str, factory: RealtimeConnectionFactory | None, url: str,
    headers: dict[str, str], options: RealtimeConnectOptions | None,
) -> RealtimeConnection:
    try:
        if factory is not None:
            return await factory(url, headers, options)
        return await open_websocket_connection(url, headers=headers, options=options)
    except Exception as error:
        if factory is None and isinstance(error, RuntimeError) and "websockets" in str(error):
            raise ConfigurationError(str(error)) from error
        # websockets.exceptions.InvalidStatus carries the handshake response.
        status = getattr(getattr(error, "response", None), "status_code", None)
        if isinstance(status, int):
            raise ProviderHTTPError(f"{provider} WebSocket handshake failed with status {status}.", status) from error
        raise


async def close_quietly(connection: RealtimeConnection) -> None:
    try:
        async with asyncio.timeout(5):
            await connection.close()
    except Exception:
        pass  # Cleanup must not replace the outcome of the request.


@dataclass(slots=True)
class MediaHTTP:
    provider: str
    base_url: str
    headers: dict[str, str] = field(repr=False)
    fetch: Fetcher = field(repr=False)

    async def request(
        self, path: str, *, method: str = "POST", json_body: dict[str, Any] | None = None,
        body: Any = None, params: Mapping[str, Any] | None = None,
        options: RetryOptions | None = None, headers: Mapping[str, str] | None = None,
    ) -> ResponseLike:
        url = self.base_url.rstrip("/") + path
        query = {key: value for key, value in (params or {}).items() if value is not None}
        if query:
            url += "?" + urlencode(query, doseq=True)
        sent = dict(self.headers)
        if json_body is not None:
            sent["content-type"] = "application/json"
        sent.update(headers or {})

        async def send() -> ResponseLike:
            response = await self.fetch(
                url, method=method, headers=sent, json_body=json_body, body=body,
                timeout_ms=options.timeout_ms if options else None,
            )
            if response.status_code >= 400:
                raise ProviderHTTPError(
                    f"{self.provider} request failed with status {response.status_code}.",
                    response.status_code, response_body=await response.text(),
                    response_headers=dict(response.headers or {}),
                )
            return response

        return await retrying(send, options)

    async def json(self, path: str, json_body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        response = await self.request(path, json_body=json_body, **kwargs)
        return await json_object(response, self.provider)


async def json_object(response: ResponseLike, provider: str) -> dict[str, Any]:
    if response.status_code == 204:
        return {}
    try:
        payload = await response.json()
    except ValueError:
        raise ParseError(f"{provider} returned invalid JSON.") from None
    if not isinstance(payload, dict):
        raise ParseError(f"{provider} returned a non-object response.")
    return payload


def obj(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def items(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def options_dict(value: Any, name: str = "provider_options") -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValidationError(f'"{name}" must be an object.')
    return dict(value)


def reject_options(owner: str, **values: Any) -> None:
    given = [name for name, value in values.items() if value is not None]
    if given:
        raise UnsupportedFeatureError(f"{owner} does not support: {', '.join(given)}.")


def is_http_url(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def http_url(value: Any, name: str = "url") -> str:
    parsed = urlsplit(required_text(value, name))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValidationError(f'"{name}" must be an HTTP(S) URL without credentials.')
    return str(value)


def data_url(data: bytes | bytearray | memoryview | str, media_type: str, label: str = "media") -> str:
    """Encode inline media; HTTP(S) URLs pass through."""
    if isinstance(data, str) and is_http_url(data):
        return http_url(data, label)
    return f"data:{base_media_type(media_type)};base64,{base64.b64encode(input_bytes(data, label)).decode()}"


def split_data_url(value: Any) -> tuple[str, str] | None:
    match = re.fullmatch(r"data:([^;,]+);base64,(.*)", value, re.S) if isinstance(value, str) else None
    return (match[1].lower(), match[2]) if match else None


def audio_format(audio: AudioInput, override: Any = None) -> str:
    if override is not None:
        return required_text(override, "format")
    media_type = base_media_type(audio.media_type)
    known = _EXTENSIONS.get(media_type) or {"audio/amr": "amr", "audio/speex": "speex"}.get(media_type)
    if known:
        return known
    name = audio.filename or (urlsplit(audio.data).path if isinstance(audio.data, str) and is_http_url(audio.data) else "")
    extension = name.rpartition(".")[2].lower() if "." in name else ""
    if not extension:
        raise ValidationError(f'Cannot infer the audio format of "{audio.media_type}"; pass provider_options["format"].')
    return extension


AUDIO_MEDIA_TYPES = {
    "mp3": "audio/mpeg", "wav": "audio/wav", "pcm": "audio/pcm", "opus": "audio/ogg", "ogg": "audio/ogg",
    "aac": "audio/aac", "flac": "audio/flac",
}


def image_media_type(data: bytes, declared: str | None = None, filename: str | None = None) -> str:
    if declared:
        return base_media_type(declared)
    for magic, media_type in ((b"\x89PNG", "image/png"), (b"\xff\xd8", "image/jpeg"), (b"GIF8", "image/gif"),
                              (b"BM", "image/bmp"), (b"II*\x00", "image/tiff"), (b"MM\x00*", "image/tiff")):
        if data.startswith(magic):
            return media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    guessed = mimetypes.guess_type(filename)[0] if filename else None
    if guessed and guessed.startswith("image/"):
        return guessed
    raise ValidationError("Cannot infer the image type; pass image_media_type.")


async def poll(fetch: Callable[[], Awaitable[_ClientT]], done: Callable[[_ClientT], bool], *,
               label: str, poll_interval_ms: int, timeout_ms: int | None) -> _ClientT:
    if poll_interval_ms <= 0 or (timeout_ms is not None and timeout_ms <= 0):
        raise ValidationError("poll_interval_ms and timeout_ms must be positive.")
    try:
        async with asyncio.timeout(None if timeout_ms is None else timeout_ms / 1000):
            while True:
                current = await fetch()
                if done(current):
                    return current
                await asyncio.sleep(poll_interval_ms / 1000)
    except TimeoutError:
        raise TimeoutError(f"Waiting for {label} timed out.") from None


async def download(http: MediaHTTP, url: str, options: RetryOptions | None = None) -> bytes:
    """Fetch a signed result URL without provider credentials."""
    response = await MediaHTTP(http.provider, url, {}, http.fetch).request("", method="GET", options=options)
    return await response.read()


async def send_bytes(connection: RealtimeConnection, data: bytes) -> None:
    custom = getattr(connection, "send_bytes", None)
    if callable(custom):
        await custom(data)
    elif isinstance(connection, WebSocketRealtimeConnection):
        await connection._websocket.send(data)
    else:
        raise UnsupportedFeatureError("This protocol needs a realtime connection with send_bytes().")


async def receive_event(connection: RealtimeConnection, provider: str) -> dict[str, Any]:
    try:
        payload = await connection.recv_json()
    except (ConnectionError, EOFError) as error:
        raise ConnectionError(f"{provider} closed the connection.") from error
    except Exception as error:
        if not type(error).__name__.startswith("ConnectionClosed"):
            raise
        raise ConnectionError(f"{provider} closed the connection.") from error
    if payload is None:
        raise ConnectionError(f"{provider} closed the connection.")
    if not isinstance(payload, dict):
        raise ParseError(f"{provider} sent a non-object event.")
    return payload


def function_tools(tools: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    declared = []
    for tool in (tools or {}).values():
        if not is_callable_tool_definition(tool):
            raise UnsupportedFeatureError("Realtime tools must be callable function definitions.")
        entry: dict[str, Any] = {"name": tool.name, "parameters": create_schema_adapter(tool.schema).json_schema()}
        if tool.description:
            entry["description"] = tool.description
        declared.append(entry)
    return declared


def tool_call(item: Mapping[str, Any]) -> ToolCall:
    call_id, name = item.get("call_id"), item.get("name")
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
        raise ParseError("Realtime tool call has no ID or name.")
    arguments = item.get("arguments") or "{}"
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        raise ParseError("Realtime tool call arguments are not JSON.") from None
    return ToolCall(id=call_id, name=name, input=parsed)


def tool_output(result: ToolExecutionResult) -> str:
    return json.dumps(tool_result_payload(result))


def provider_failure(provider: str, action: str, detail: Any, status: int = 400) -> ProviderHTTPError:
    """Report a failure delivered inside a successful response or event."""
    return ProviderHTTPError(
        f"{provider} {action} failed.", status, response_body=json.dumps(detail, default=str), retryable=False,
    )


def image_urls(image: Any, media_type: str | list[str] | None = None, filename: str | list[str] | None = None) -> list[str]:
    """Encode images as data URLs, keeping HTTP(S) URLs."""
    images = list(image) if isinstance(image, (list, tuple)) else [image]
    if not images:
        raise ValidationError("At least one image is required.")
    if any(isinstance(value, list) and len(value) != len(images) for value in (media_type, filename)):
        raise ValidationError("Provide one media type or filename per image.")
    result = []
    for index, item in enumerate(images):
        if is_http_url(item):
            result.append(http_url(item, "image"))
            continue
        declared, name = (
            value[index] if isinstance(value, list) else value
            for value in (media_type, filename)
        )
        inline = split_data_url(item)
        raw = input_bytes(item, "image")
        result.append(data_url(raw, image_media_type(raw, declared or (inline[0] if inline else None), name)))
    return result
