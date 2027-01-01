"""Shared transport and encoding helpers for provider media clients."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

from .._http import DEFAULT_TIMEOUT_MS, Fetcher, ResponseLike
from ..errors import ConfigurationError, ParseError, ProviderHTTPError, UnsupportedFeatureError, ValidationError
from ..realtime import RealtimeConnection, RealtimeConnectionFactory, open_websocket_connection
from ..runtime import with_retry
from ..types import AgentCapabilities, AudioInput, ModelCapabilities, RealtimeConnectOptions, RetryOptions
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
        options: RetryOptions | None = None,
    ) -> ResponseLike:
        url = self.base_url.rstrip("/") + path
        query = {key: value for key, value in (params or {}).items() if value is not None}
        if query:
            url += "?" + urlencode(query, doseq=True)
        sent = dict(self.headers)
        if json_body is not None:
            sent["content-type"] = "application/json"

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
