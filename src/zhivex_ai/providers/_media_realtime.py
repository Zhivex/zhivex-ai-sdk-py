"""Session lifecycle shared by the media realtime adapters."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable
from dataclasses import replace
from typing import Any

from .._streaming import Broadcast
from ..errors import UnsupportedFeatureError, ValidationError
from ..realtime import RealtimeConnection, RealtimeConnectionFactory
from ..types import (
    AudioFrame, ModelCapabilities, RealtimeConnectOptions, RealtimeErrorEvent, RealtimeEvent,
    RealtimeSessionConfig, RealtimeTokenResult, RealtimeSessionEndedEvent, RealtimeSessionStartedEvent, RealtimeToolCallEvent,
    RealtimeToolResultEvent, ToolExecutionResult,
)
from ._media import base_media_type, close_quietly, input_bytes, obj, open_connection, receive_event, reject_options


def connect_timeout(options: RealtimeConnectOptions | None) -> float:
    value = options.timeout_ms if options and options.timeout_ms is not None else 30_000
    if value <= 0:
        raise ValidationError("timeout_ms must be positive.")
    return value / 1000


def pcm_frame(frame: AudioFrame, rate: int | None) -> bytes:
    if (base_media_type(frame.media_type) != "audio/pcm" or frame.channels not in (None, 1)
            or frame.sample_rate_hz not in (None, rate)):
        raise ValidationError(f"Audio frames must be mono PCM16 at {rate} Hz.")
    audio = input_bytes(frame.data)
    if len(audio) % 2:
        raise ValidationError("Audio frame ends inside a PCM16 sample.")
    return audio


def pcm_config(
    config: RealtimeSessionConfig, owner: str, input_rate: int, output_rate: int | None, *unsupported: str,
) -> RealtimeSessionConfig:
    """Validate a mono PCM16 session and fill in its fixed audio format."""
    reject_options(owner, translation_target_language_code=config.translation_target_language_code,
                   translation_echo_target_language=config.translation_echo_target_language,
                   tool_choice=None if config.tool_choice == "auto" else config.tool_choice,
                   **{name: getattr(config, name) or None for name in unsupported})
    if (config.channels not in (None, 1) or config.input_sample_rate_hz not in (None, input_rate)
            or (output_rate is not None and config.output_sample_rate_hz not in (None, output_rate))
            or any(base_media_type(kind) != "audio/pcm"
                   for kind in (config.input_audio_media_type, config.output_audio_media_type) if kind)):
        raise ValidationError(f"{owner} requires mono PCM16 input at {input_rate} Hz"
                              + (f" and output at {output_rate} Hz." if output_rate else "."))
    return replace(config, input_audio_media_type="audio/pcm", input_sample_rate_hz=input_rate, channels=1,
                   output_audio_media_type="audio/pcm" if output_rate else None, output_sample_rate_hz=output_rate)


def error_event(payload: dict[str, Any], fallback: str) -> RealtimeErrorEvent:
    message = obj(payload.get("error")).get("message")
    return RealtimeErrorEvent(message=str(message or fallback), provider_metadata=payload)


class MediaRealtimeSession:
    provider: str
    model_id: str
    capabilities: ModelCapabilities
    config: RealtimeSessionConfig

    def __init__(
        self, *, provider: str, model_id: str, capabilities: ModelCapabilities,
        config: RealtimeSessionConfig, connection: RealtimeConnection,
    ) -> None:
        self.provider = provider
        self.model_id = model_id
        self.capabilities = capabilities
        self.config = config
        self._connection = connection
        self._events = Broadcast[RealtimeEvent](max_events=1000)
        self._native = Broadcast[dict[str, Any]](max_events=1000)
        self._reader: asyncio.Task[None] | None = None
        self._ended = False
        self._calls: set[str] = set()

    async def _handshake(self) -> RealtimeSessionStartedEvent:
        return RealtimeSessionStartedEvent()

    async def _parse(self, payload: dict[str, Any]) -> list[RealtimeEvent]:
        raise NotImplementedError

    _close_timeout = 5.0
    _closing = False
    _ended_input = False

    def _clean_close(self, error: ConnectionError) -> bool:
        """Whether a transport close after the closing payload is a normal end."""
        return False

    def _close_payload(self) -> dict[str, Any] | None:
        return None

    async def _start(self, timeout: float) -> None:
        try:
            async with asyncio.timeout(timeout):
                started = await self._handshake()
        except BaseException:
            await close_quietly(self._connection)
            raise
        await self._events.publish(started)
        self._reader = asyncio.create_task(self._receive())

    async def _read(self) -> dict[str, Any]:
        return await receive_event(self._connection, self.provider)

    async def _end(self, event: RealtimeSessionEndedEvent) -> None:
        if not self._ended:
            self._ended = True
            await self._events.publish(event)

    async def _receive(self) -> None:
        try:
            while not self._ended:
                payload = await self._read()
                await self._native.publish(payload)
                for event in await self._parse(payload):
                    if isinstance(event, RealtimeSessionEndedEvent):
                        await self._end(event)
                        break
                    if isinstance(event, RealtimeToolCallEvent):
                        if event.tool_call.id in self._calls:
                            continue
                        self._calls.add(event.tool_call.id)
                    await self._events.publish(event)
        except Exception as error:
            if (self._closing or self._ended_input) and isinstance(error, ConnectionError) and self._clean_close(error):
                await self._end(RealtimeSessionEndedEvent(reason="completed"))
            else:
                await self._end(RealtimeSessionEndedEvent(reason="error", provider_metadata={"message": str(error)}))
        finally:
            await self._events.close()
            await self._native.close()
            await close_quietly(self._connection)

    def _ensure_open(self) -> None:
        if self._ended:
            raise ValidationError("Realtime session is closed.")

    async def send_native(self, payload: dict[str, Any]) -> None:
        """Send one provider-defined client event."""
        self._ensure_open()
        await self._connection.send_json(payload)

    async def send_audio(self, frame: AudioFrame) -> None:
        raise UnsupportedFeatureError(f"{self.model_id} does not accept audio input.")

    async def send_text(self, text: str) -> None:
        raise UnsupportedFeatureError(f"{self.model_id} does not accept text input.")

    async def send_tool_result(self, result: ToolExecutionResult) -> None:
        raise UnsupportedFeatureError(f"{self.model_id} does not accept tool results.")

    async def _tool_result_sent(self, result: ToolExecutionResult) -> None:
        await self._events.publish(RealtimeToolResultEvent(tool_result=result))

    async def update(
        self, *, instructions: str | None = None, voice: str | None = None, tools: dict[str, Any] | None = None,
        tool_choice: Any = None, turn_detection: dict[str, Any] | None = None,
        provider_options: dict[str, Any] | None = None,
    ) -> None:
        raise UnsupportedFeatureError(f"Open a new {self.model_id} session to change its configuration.")

    def event_stream(self) -> AsyncIterable[RealtimeEvent]:
        return self._events.stream()

    def native_event_stream(self) -> AsyncIterable[dict[str, Any]]:
        """Provider events, including those without a normalized form."""
        return self._native.stream()

    async def aclose(self) -> None:
        reader = self._reader
        if reader is None or reader.done():
            return
        try:
            closing = self._close_payload()
            if closing is not None and not self._ended:
                try:
                    async with asyncio.timeout(self._close_timeout):
                        if not self._closing:
                            self._ended_input = True
                            await self._connection.send_json(closing)
                        await asyncio.shield(reader)
                except Exception:
                    pass  # Fall through to a plain transport close.
        finally:
            await self._end(RealtimeSessionEndedEvent(reason="client-close"))
            if not reader.done():
                reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            await self._events.close()
            await self._native.close()
            await close_quietly(self._connection)


class MediaRealtimeModel:
    provider: str
    model_id: str
    capabilities: ModelCapabilities

    def __init__(
        self, provider: str, model_id: str, capabilities: ModelCapabilities, url: str, headers: dict[str, str],
        connection_factory: RealtimeConnectionFactory | None = None,
    ) -> None:
        self.provider = provider
        self.model_id = model_id
        self.capabilities = capabilities
        self._url = url
        self._headers = headers
        self._factory = connection_factory

    def _prepare(self, config: RealtimeSessionConfig) -> Any:
        raise NotImplementedError

    def _session(self, prepared: Any, connection: RealtimeConnection) -> MediaRealtimeSession:
        raise NotImplementedError

    async def connect(
        self, config: RealtimeSessionConfig | None = None, options: RealtimeConnectOptions | None = None,
    ) -> MediaRealtimeSession:
        prepared = self._prepare(config or RealtimeSessionConfig())
        timeout = connect_timeout(options)
        if options and options.browser_client:
            raise UnsupportedFeatureError(f"{self.model_id} connects from the server only.")
        connection = await open_connection(self.provider, self._factory, self._url, dict(self._headers), options)
        session = self._session(prepared, connection)
        await session._start(timeout)
        return session

    async def create_browser_token(
        self, config: RealtimeSessionConfig | None = None, options: RealtimeConnectOptions | None = None,
    ) -> RealtimeTokenResult:
        raise UnsupportedFeatureError(f"{self.model_id} does not expose browser tokens.")
