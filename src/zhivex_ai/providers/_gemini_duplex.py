"""Gemini Live Duplex 1 over the Live Interactions WebSocket (Beta)."""

from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from ..errors import UnsupportedFeatureError, ValidationError
from ..realtime import (
    CallbackRealtimeSession,
    RealtimeSessionCallbacks,
    encode_audio_frame,
    open_websocket_connection,
    tool_result_payload,
)
from ..types import (
    AudioFrame,
    RealtimeAudioOutputEvent,
    RealtimeConnectOptions,
    RealtimeErrorEvent,
    RealtimeGoAwayEvent,
    RealtimeResponseCompletedEvent,
    RealtimeSessionConfig,
    RealtimeSessionEndedEvent,
    RealtimeToolCallEvent,
    RealtimeTranscriptEvent,
    ToolCall,
    ToolExecutionResult,
)
from ._gemini_media import GeminiLiveSession

if TYPE_CHECKING:
    from .gemini import GeminiRealtimeModel


def _create(
    config: RealtimeSessionConfig, groups: list[dict[str, Any]] | None
) -> dict[str, Any]:
    if (
        config.tool_choice not in (None, "none", "auto")
        or config.turn_detection
        or config.translation_target_language_code
        or config.translation_echo_target_language is not None
    ):
        raise UnsupportedFeatureError(
            "Duplex uses continuous audio and automatic tool selection."
        )
    if (
        config.input_sample_rate_hz not in (None, 16000)
        or config.output_sample_rate_hz not in (None, 24000)
        or config.channels not in (None, 1)
        or config.input_audio_media_type
        not in (None, "audio/pcm", "audio/pcm;rate=16000")
        or config.output_audio_media_type
        not in (None, "audio/pcm", "audio/pcm;rate=24000")
    ):
        raise ValidationError(
            "Duplex requires mono PCM at 16 kHz input and 24 kHz output."
        )
    options = deepcopy(config.provider_options or {})
    generation = options.pop("generation_config", {})
    if options or not isinstance(generation, dict):
        raise ValidationError(
            "Duplex accepts generation_config and the session's tools field."
        )
    if generation.get("thinking_level", "medium") not in ("low", "medium", "high"):
        raise UnsupportedFeatureError(
            "Duplex thinking_level must be low, medium or high."
        )
    audio = generation.get("audio_config", {})
    if not isinstance(audio, dict) or audio.get("vad_mode") == "manual":
        raise UnsupportedFeatureError(
            "Duplex requires automatic voice activity detection."
        )
    if config.voice:
        generation["speech_config"] = {"voice": config.voice}
    body: dict[str, Any] = {
        "event_type": "interaction.create",
        "store": False,
    }
    if generation:
        body["generation_config"] = generation
    if config.instructions:
        body["system_instruction"] = config.instructions
    tools: list[dict[str, Any]] = []
    for group in groups or []:
        if "functionDeclarations" in group:
            tools.extend(
                {"type": "function", **item} for item in group["functionDeclarations"]
            )
        elif "googleSearch" in group:
            tools.append({"type": "google_search"})
        else:
            raise UnsupportedFeatureError(
                "Duplex supports functions and Google Search."
            )
    if tools and config.tool_choice != "none":
        body["tools"] = tools
    return body


def _audio(frame: AudioFrame, _: RealtimeSessionConfig) -> list[dict[str, Any]]:
    if (
        frame.sample_rate_hz not in (None, 16000)
        or frame.channels not in (None, 1)
        or frame.media_type.lower() not in ("audio/pcm", "audio/pcm;rate=16000")
    ):
        raise ValidationError("Duplex requires mono 16 kHz PCM.")
    return [{"event_type": "input.audio.append", "data": encode_audio_frame(frame)}]


def _result(
    value: ToolExecutionResult, _: RealtimeSessionConfig
) -> list[dict[str, Any]]:
    return [
        {
            "event_type": "function_result",
            "call_id": value.tool_call_id,
            "name": value.tool_name,
            "is_error": value.is_error,
            "result": tool_result_payload(value),
        }
    ]


def _unsupported(*args: Any) -> list[dict[str, Any]]:
    raise UnsupportedFeatureError(
        "Duplex requires continuous audio and a fixed session configuration."
    )


class _DuplexSession(GeminiLiveSession):
    """Keep the audio clock running until the user closes or the server terminates."""

    _silence = base64.b64encode(bytes(3200)).decode("ascii")
    _last_audio = 0.0
    _frame_types = ("image/jpeg",)

    def _frame(self, media_type: str, data: str) -> dict[str, Any]:
        return {"event_type": "input.video.append", "mime_type": media_type, "data": data}

    async def send_audio(self, frame: AudioFrame) -> None:
        await super().send_audio(frame)
        self._last_audio = asyncio.get_running_loop().time()

    async def _keep_clock(self) -> None:
        while True:
            await asyncio.sleep(0.1)
            if self._closed or self._ended:
                return
            if asyncio.get_running_loop().time() - self._last_audio >= 0.1:
                await self._connection.send_json(
                    {"event_type": "input.audio.append", "data": self._silence}
                )

    async def _receive_loop(self) -> None:
        clock = asyncio.create_task(self._keep_clock())
        receiver = asyncio.create_task(super()._receive_loop())
        try:
            done, _ = await asyncio.wait(
                (clock, receiver), return_when=asyncio.FIRST_COMPLETED
            )
            if (
                clock in done
                and not clock.cancelled()
                and clock.exception() is not None
            ):
                await self._broadcast.publish(RealtimeSessionEndedEvent(reason="error"))
                await self._connection.close()
        finally:
            clock.cancel()
            receiver.cancel()
            await asyncio.gather(clock, receiver, return_exceptions=True)
            await self._broadcast.close()


def _parser():
    transcripts: dict[str, tuple[str, list[str]]] = {}

    def parse(payload: dict[str, Any]) -> list[Any]:
        kind = payload.get("event_type")
        if kind == "output.audio.append":
            return [
                RealtimeAudioOutputEvent(
                    audio=base64.b64decode(payload["data"], validate=True),
                    sample_rate_hz=24000,
                    channels=1,
                )
            ]
        if kind in (
            "output.transcript.start",
            "output.transcript.delta",
            "output.transcript.stop",
        ):
            key = payload["transcript_id"]
            if kind == "output.transcript.start" or key not in transcripts:
                transcripts[key] = (payload.get("source", "model"), [])
            source, parts = transcripts[key]
            text = payload.get("text") or ""
            final = kind == "output.transcript.stop"
            if final:
                del transcripts[key]
                text = text or "".join(parts)
            elif text:
                parts.append(text)
            if text or final:
                return [
                    RealtimeTranscriptEvent(
                        text=text,
                        item_id=key,
                        is_final=final,
                        role="user"
                        if payload.get("source", source) == "user"
                        else "assistant",
                    )
                ]
        if kind == "function_call":
            return [
                RealtimeToolCallEvent(
                    tool_call=ToolCall(
                        id=payload["call_id"],
                        name=payload["name"],
                        input=payload.get("arguments", {}),
                    )
                )
            ]
        if kind == "interaction.requires_reconnection":
            return [RealtimeGoAwayEvent(provider_metadata=payload)]
        if kind == "interaction.status_update" and payload.get("status") == "idle":
            return [
                RealtimeResponseCompletedEvent(
                    reason="interaction-idle", provider_metadata=payload
                )
            ]
        if kind in ("interaction.completed", "interaction.cancelled"):
            return [RealtimeSessionEndedEvent(reason=kind, provider_metadata=payload)]
        if kind == "error" or (
            kind == "interaction.status_update" and payload.get("status") == "failed"
        ):
            return [
                RealtimeErrorEvent(
                    message=(payload.get("error") or {}).get(
                        "message", "Duplex failed."
                    )
                ),
                RealtimeSessionEndedEvent(reason="error"),
            ]
        return []

    return parse


async def connect(
    model: GeminiRealtimeModel,
    config: RealtimeSessionConfig,
    options: RealtimeConnectOptions | None,
    groups: list[dict[str, Any]] | None,
) -> CallbackRealtimeSession:
    initial = {**_create(config, groups), "model": model.model_id}
    base = urlsplit(model.base_url)
    url = model.realtime_url or urlunsplit(
        (
            "wss" if base.scheme == "https" else "ws",
            base.netloc,
            base.path.rstrip("/") + "/interactions/live",
            "",
            "",
        )
    )
    headers = {"x-goog-api-key": model.api_key}
    if model.connection_factory:
        connection = await model.connection_factory(url, headers, options)
    else:
        connection = await open_websocket_connection(
            url, headers=headers, options=options
        )
    try:
        async with asyncio.timeout(
            options.timeout_ms / 1000
            if options and options.timeout_ms is not None
            else 10
        ):
            await connection.send_json(initial)
            ready = await connection.recv_json()
            if (
                not isinstance(ready, dict)
                or ready.get("event_type") != "interaction.created"
            ):
                raise ConnectionError(
                    "Gemini Live Interactions did not acknowledge session creation."
                )
    except BaseException:
        await connection.close()
        raise
    session = _DuplexSession(
        provider=model.provider,
        model_id=model.model_id,
        capabilities=model.capabilities,
        config=config,
        connection=connection,
        callbacks=RealtimeSessionCallbacks(
            parse_event=_parser(),
            build_audio_payloads=_audio,
            build_text_payloads=_unsupported,
            build_tool_result_payloads=_result,
            build_update_payloads=_unsupported,
            build_close_payloads=lambda _: (
                [] if session._ended else [{"event_type": "interaction.complete"}]
            ),
        ),
    )
    await session.initialize()
    return session
