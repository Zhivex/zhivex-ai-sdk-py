"""Normalized realtime access to GPT-Live over `/live/sessions`."""

from __future__ import annotations

import asyncio
import base64
import re
from collections.abc import AsyncIterable, Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import uuid4

from .._streaming import Broadcast
from ..errors import ParseError, UnsupportedFeatureError, ValidationError
from ..types import (
    AudioFrame, ModelCapabilities, RealtimeAudioOutputEvent, RealtimeConnectOptions, RealtimeErrorEvent,
    RealtimeEvent, RealtimeSessionConfig, RealtimeSessionEndedEvent, RealtimeSessionStartedEvent,
    RealtimeTokenResult, RealtimeTranscriptEvent, ToolExecutionResult,
)
from ._media import base_media_type, close_quietly, decode_base64, input_bytes, media_capabilities
from ._native_sessions import OpenAILiveClient, OpenAILiveSession
from ._openai_speech import openai_voice, safety_headers

# `gpt-live-transcribe` is a Realtime transcription model, so require a version.
_LIVE_MODEL = re.compile(r"gpt-live-\d+(?:\.\d+)*(?:-\d{4}-\d{2}-\d{2})?")
_FORMATS = {("audio/pcm", 24000), ("audio/pcm", 16000), ("audio/pcmu", 8000), ("audio/pcma", 8000)}
_OPTIONS = {"input", "store", "speech_eagerness", "safety_identifier", "close_timeout_ms"}
_CAPABILITIES = media_capabilities(
    audio_input=True, audio_output=True, realtime=True, realtime_audio_input=True, realtime_audio_output=True,
)
_NATIVE_HINT = "Use provider.native.live() for delegation and the full GPT-Live protocol."


def is_gpt_live_model(model_id: str) -> bool:
    return _LIVE_MODEL.fullmatch(model_id.strip().lower()) is not None


def _audio_format(config: RealtimeSessionConfig) -> tuple[str, int]:
    types = {base_media_type(t) for t in (config.input_audio_media_type, config.output_audio_media_type) if t}
    rates = {r for r in (config.input_sample_rate_hz, config.output_sample_rate_hz) if r is not None}
    if len(types) > 1 or len(rates) > 1 or config.channels not in (None, 1):
        raise ValidationError("GPT-Live uses one mono audio format for input and output.")
    media_type = next(iter(types), "audio/pcm")
    rate = next(iter(rates), 24000 if media_type == "audio/pcm" else 8000)
    if (media_type, rate) not in _FORMATS:
        raise ValidationError("GPT-Live requires PCM16 at 16 or 24 kHz, or G.711 at 8 kHz.")
    return media_type, rate


class OpenAILiveRealtimeSession:
    """Beta normalized GPT-Live session for full-duplex audio."""

    def __init__(
        self, *, provider: str, model_id: str, capabilities: ModelCapabilities, config: RealtimeSessionConfig,
        native: OpenAILiveSession, close_timeout_ms: int = 5000,
    ) -> None:
        self.provider = provider
        self.model_id = model_id
        self.capabilities = capabilities
        self.config = config
        self.native = native
        self._close_timeout = close_timeout_ms / 1000
        self._broadcast = Broadcast[RealtimeEvent](max_events=1000)
        self._reader: asyncio.Task[None] | None = None

    @property
    def final_event(self) -> dict[str, Any] | None:
        """The `session.closed` event with final usage, once confirmed."""
        return self.native.final_event

    async def _start(self) -> None:
        session = self.native.started.get("session")
        session_id = session.get("id") if isinstance(session, dict) else None
        await self._broadcast.publish(
            RealtimeSessionStartedEvent(session_id=session_id, provider_metadata=self.native.started)
        )
        self._reader = asyncio.create_task(self._receive())

    def _parse(self, event: dict[str, Any]) -> RealtimeEvent | None:
        kind = event.get("type")
        if kind == "session.output_audio.delta":
            return RealtimeAudioOutputEvent(
                audio=decode_base64(event.get("delta"), "GPT-Live audio"),
                media_type=self.config.output_audio_media_type or "audio/pcm",
                sample_rate_hz=self.config.output_sample_rate_hz, channels=1,
            )
        if kind in {"session.input_transcript.delta", "session.output_transcript.delta"}:
            delta = event.get("delta")
            if not isinstance(delta, str):
                raise ParseError("GPT-Live sent an invalid transcript.")
            return RealtimeTranscriptEvent(
                text=delta, role="user" if kind == "session.input_transcript.delta" else "assistant",
                provider_metadata=event,
            )
        if kind == "error":
            error = event.get("error")
            message = error.get("message") if isinstance(error, dict) else None
            return RealtimeErrorEvent(message=str(message or "GPT-Live session error."), provider_metadata=event)
        if kind == "session.closed":
            return RealtimeSessionEndedEvent(reason=str(event.get("reason") or "provider-close"), provider_metadata=event)
        return None

    async def _receive(self) -> None:
        try:
            while self.native.final_event is None:
                event = self._parse(await self.native.receive())
                if event is not None:
                    await self._broadcast.publish(event)
        except Exception as error:
            await self._broadcast.publish(
                RealtimeSessionEndedEvent(reason="error", provider_metadata={"message": str(error)})
            )
        finally:
            await self._broadcast.close()

    async def send_audio(self, frame: AudioFrame) -> None:
        media_type = self.config.input_audio_media_type
        if (base_media_type(frame.media_type) != media_type or frame.channels not in (None, 1)
                or frame.sample_rate_hz not in (None, self.config.input_sample_rate_hz)):
            raise ValidationError("Audio frame does not match the GPT-Live session format.")
        audio = input_bytes(frame.data)
        if media_type == "audio/pcm":
            await self.native.append_audio(audio)
        else:
            await self.native.send({"type": "session.input_audio.append", "audio": base64.b64encode(audio).decode()})

    async def append_context(self, content: str, *, kind: str = "commentary", event_id: str | None = None) -> None:
        await self.native.append_context(content, kind=kind, event_id=event_id or f"ctx-{uuid4().hex}")

    async def send_text(self, text: str) -> None:
        raise UnsupportedFeatureError(
            "GPT-Live has no typed user input. Use append_context() or seed provider_options['input']."
        )

    async def send_tool_result(self, result: ToolExecutionResult) -> None:
        raise UnsupportedFeatureError(f"GPT-Live has no realtime tool results. {_NATIVE_HINT}")

    async def update(
        self, *, instructions: str | None = None, voice: str | None = None, tools: dict[str, Any] | None = None,
        tool_choice: Any = None, turn_detection: dict[str, Any] | None = None,
        provider_options: dict[str, Any] | None = None,
    ) -> None:
        if any(value is not None for value in (voice, tools, tool_choice, turn_detection, provider_options)):
            raise UnsupportedFeatureError("GPT-Live fixes these settings at startup. Start a new session.")
        if instructions is not None:
            await self.append_context(instructions, kind="instructions")

    def event_stream(self) -> AsyncIterable[RealtimeEvent]:
        return self._broadcast.stream()

    async def aclose(self) -> None:
        reader = self._reader
        if self.native.closed:
            return
        try:
            if reader is not None and not reader.done():
                try:
                    async with asyncio.timeout(self._close_timeout):
                        await self.native.send({"type": "session.close"})
                        await asyncio.shield(reader)
                except Exception:
                    pass  # final_event stays None when finalization is unconfirmed.
        finally:
            if reader is not None and not reader.done():
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
                await self._broadcast.publish(RealtimeSessionEndedEvent(reason="client-close"))
            await self._broadcast.close()
            self.native.closed = True
            await close_quietly(self.native.connection)


@dataclass(slots=True)
class OpenAILiveRealtimeModel:
    provider: str
    model_id: str
    client_factory: Callable[[], OpenAILiveClient] = field(repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: _CAPABILITIES)
    # GPT-Live emits no per-turn completion, which stream_live_agent waits for.
    _live_agent_unsupported: str = field(
        default=f"GPT-Live has no per-turn completion for stream_live_agent(). {_NATIVE_HINT}", init=False, repr=False,
    )

    async def connect(
        self, config: RealtimeSessionConfig | None = None, options: RealtimeConnectOptions | None = None,
    ) -> OpenAILiveRealtimeSession:
        config = config or RealtimeSessionConfig()
        for name in ("tools", "tool_choice", "turn_detection", "translation_target_language_code",
                     "translation_echo_target_language"):
            if getattr(config, name) not in (None, {}):
                raise UnsupportedFeatureError(f'GPT-Live does not support "{name}" here. {_NATIVE_HINT}')
        extra = deepcopy(dict(config.provider_options or {}))
        unknown = sorted(set(extra) - _OPTIONS)
        if unknown:
            raise UnsupportedFeatureError(f"Unsupported GPT-Live provider options: {', '.join(unknown)}. {_NATIVE_HINT}")
        if extra.get("speech_eagerness", "medium") not in {"low", "medium", "high"}:
            raise ValidationError("speech_eagerness must be low, medium or high.")
        close_timeout = extra.pop("close_timeout_ms", 5000)
        if type(close_timeout) is not int or close_timeout <= 0:
            raise ValidationError("close_timeout_ms must be a positive integer.")
        media_type, rate = _audio_format(config)
        audio: dict[str, Any] = {"format": {"type": media_type, "rate": rate}}
        voice = openai_voice(config.voice)
        if voice is not None:
            audio["output"] = {"voice": voice}
        client = self.client_factory()
        client = replace(client, headers=safety_headers(client.headers, extra.pop("safety_identifier", None)))
        session: dict[str, Any] = {**extra, "model": self.model_id, "audio": audio, "delegation": {"type": "client"}}
        if config.instructions:
            session["instructions"] = config.instructions
        native = await client.connect(session, options)
        resolved = replace(
            config, input_audio_media_type=media_type, output_audio_media_type=media_type,
            input_sample_rate_hz=rate, output_sample_rate_hz=rate, channels=1,
        )
        bridge = OpenAILiveRealtimeSession(
            provider=self.provider, model_id=self.model_id, capabilities=self.capabilities, config=resolved,
            native=native, close_timeout_ms=close_timeout,
        )
        await bridge._start()
        return bridge

    async def create_browser_token(
        self, config: RealtimeSessionConfig | None = None, options: RealtimeConnectOptions | None = None,
    ) -> RealtimeTokenResult:
        raise UnsupportedFeatureError(
            "GPT-Live has no browser tokens. Create a WebRTC session with provider.native.live().create()."
        )
