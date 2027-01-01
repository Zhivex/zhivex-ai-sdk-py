"""Qwen Audio realtime, Live and streaming recognition over WebSocket."""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

from ..errors import ConfigurationError, ParseError, UnsupportedFeatureError, ValidationError
from ..realtime import RealtimeConnection, RealtimeConnectionFactory
from ..types import (
    AudioFrame, AudioInput, ModelCapabilities, RealtimeAudioOutputEvent, RealtimeConnectOptions, RealtimeEvent,
    RealtimeResponseCompletedEvent, RealtimeSessionConfig, RealtimeSessionEndedEvent,
    RealtimeSessionStartedEvent, RealtimeTextDeltaEvent, RealtimeToolCallEvent, RealtimeTranscriptEvent,
    RetryOptions, ToolCall, ToolExecutionResult, TranscriptionOutput,
)
from ._media import (
    TRANSCRIPTION_CAPABILITIES, audio_format, base_media_type, close_quietly, decode_base64, function_tools,
    input_bytes, items, media_capabilities, obj, open_connection, options_dict, provider_failure, receive_event,
    reject_options, required_text, send_bytes, timeout_seconds, tool_call, tool_output, websocket_url,
)
from ._media_realtime import MediaRealtimeModel, MediaRealtimeSession, error_event, pcm_config, pcm_frame
from ._qwen_media import asr_parameters, qwen_audio_family

VOICE_CAPABILITIES = media_capabilities(
    tools=True, audio_input=True, audio_output=True, realtime=True, realtime_audio_input=True,
    realtime_audio_output=True, realtime_tools=True,
)
STREAMING_ASR_CAPABILITIES = media_capabilities(audio_input=True, realtime=True, realtime_audio_input=True)
_ASR_FORMATS = {"pcm", "wav", "mp3", "opus", "speex", "aac", "amr"}


def qwen_socket_url(origin: str, override: str | None, route: str, model: str | None = None) -> str:
    query = {"model": model} if model else {}
    if override is None:
        return websocket_url(origin, f"/api-ws/v1/{route}", query)
    parsed = urlsplit(override)
    if parsed.scheme != "wss" or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ConfigurationError("Qwen realtime_url must be a trusted wss URL without userinfo or fragment.")
    path = parsed.path
    for known in ("realtime", "live", "inference"):
        if path.endswith(f"/api-ws/v1/{known}"):
            path = path.removesuffix(known) + route
    kept = [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True) if key != "model"]
    return urlunsplit(parsed._replace(path=path, query=urlencode([*kept, *query.items()])))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _user_message(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": required_text(text, "text")}]}


def _tool_item(result: ToolExecutionResult) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": required_text(result.tool_call_id, "tool_call_id"),
            "output": tool_output(result)}


def _audio_out(payload: dict[str, Any]) -> RealtimeAudioOutputEvent:
    return RealtimeAudioOutputEvent(
        audio=decode_base64(payload.get("delta"), "Qwen audio"), media_type="audio/pcm", sample_rate_hz=24000,
        channels=1, item_id=payload.get("item_id"), response_id=payload.get("response_id"),
    )


class _QwenVoiceSession(MediaRealtimeSession):
    def __init__(self, model: MediaRealtimeModel, prepared: Any, connection: RealtimeConnection) -> None:
        config, self._setup = prepared
        super().__init__(provider=model.provider, model_id=model.model_id, capabilities=model.capabilities,
                         config=config, connection=connection)

    def _event(self, kind: str, **fields: Any) -> dict[str, Any]:
        return {"type": kind, **fields}

    async def _handshake(self) -> RealtimeSessionStartedEvent:
        await self._connection.send_json(self._event("session.update", session=self._setup))
        while True:
            payload = await self._read()
            if payload.get("type") == "session.updated":
                return RealtimeSessionStartedEvent(
                    session_id=obj(payload.get("session")).get("id"), provider_metadata=payload,
                )
            if payload.get("type") == "error" or payload.get("code"):
                raise provider_failure("qwen", "realtime setup", payload.get("error") or payload)


def _realtime_settings(
    instructions: str | None, voice: str | None, tools: dict[str, Any] | None, turn_detection: Any, extra: Any,
) -> dict[str, Any]:
    settings = deepcopy(options_dict(extra))
    for key, value in (("instructions", instructions), ("voice", voice), ("turn_detection", turn_detection)):
        if value is not None:
            settings[key] = value
    if tools is not None:
        settings["tools"] = [{"type": "function", "function": tool} for tool in function_tools(tools)]
    return settings


class QwenAudioRealtimeSession(_QwenVoiceSession):
    """Beta Qwen Audio 3.x realtime conversation."""

    def __init__(self, model: MediaRealtimeModel, prepared: Any, connection: RealtimeConnection) -> None:
        super().__init__(model, prepared, connection)
        self._manual = "turn_detection" in self._setup and self._setup["turn_detection"] is None
        self._held: dict[str, ToolCall] = {}
        self._pending: set[str] = set()

    async def _respond(self) -> None:
        if self.config.auto_response:
            await self.create_response()

    async def create_response(self) -> None:
        await self.send_native({"type": "response.create"})

    async def cancel_response(self) -> None:
        await self.send_native({"type": "response.cancel"})

    async def send_audio(self, frame: AudioFrame) -> None:
        if frame.data or not (frame.is_final and self._manual):
            await self.send_native({"type": "input_audio_buffer.append", "audio": _b64(pcm_frame(frame, 16000))})
        if frame.is_final and self._manual:
            await self.send_native({"type": "input_audio_buffer.commit"})
            await self._respond()

    async def send_text(self, text: str) -> None:
        await self.send_native({"type": "conversation.item.create", "item": _user_message(text)})
        await self._respond()

    async def send_tool_result(self, result: ToolExecutionResult) -> None:
        await self.send_native({"type": "conversation.item.create", "item": _tool_item(result)})
        await self._tool_result_sent(result)
        self._pending.discard(result.tool_call_id)
        if not self._pending:
            await self._respond()

    async def update(
        self, *, instructions: str | None = None, voice: str | None = None, tools: dict[str, Any] | None = None,
        tool_choice: Any = None, turn_detection: dict[str, Any] | None = None,
        provider_options: dict[str, Any] | None = None,
    ) -> None:
        if voice is not None or "voice" in (provider_options or {}):
            raise UnsupportedFeatureError("Qwen fixes the voice when the session starts.")
        reject_options(self.model_id, tool_choice=None if tool_choice == "auto" else tool_choice)
        settings = _realtime_settings(instructions, None, tools, turn_detection, provider_options)
        if settings:
            await self.send_native({"type": "session.update", "session": settings})
            if "turn_detection" in settings:
                self._manual = settings["turn_detection"] is None

    async def _parse(self, payload: dict[str, Any]) -> list[RealtimeEvent]:
        kind = payload.get("type")
        ids: dict[str, Any] = {"item_id": payload.get("item_id"), "response_id": payload.get("response_id"),
                               "provider_metadata": payload}
        delta = str(payload.get("delta") or "")
        if kind == "response.audio.delta":
            return [_audio_out(payload)]
        if kind == "response.text.delta":
            return [RealtimeTextDeltaEvent(text_delta=delta, **ids)]
        if kind == "response.audio_transcript.delta":
            return [RealtimeTranscriptEvent(text=delta, **ids)]
        if kind in {"response.audio_transcript.done", "response.text.done"}:
            text = payload.get("transcript", payload.get("text"))
            return [RealtimeTranscriptEvent(text=str(text or ""), is_final=True, **ids)]
        if kind == "conversation.item.input_audio_transcription.delta":
            text = f"{payload.get('text') or ''}{payload.get('stash') or ''}"
            return [RealtimeTranscriptEvent(text=text, role="user", **ids)]
        if kind == "conversation.item.input_audio_transcription.completed":
            return [RealtimeTranscriptEvent(text=str(payload.get("transcript") or ""), role="user", is_final=True, **ids)]
        if kind in {"error", "conversation.item.input_audio_transcription.failed"}:
            return [error_event(payload, "Qwen realtime error.")]
        if kind == "response.function_call_arguments.done":
            call = tool_call(payload)
            self._held[call.id] = call
        if kind == "response.done":
            # Qwen rejects response.create until the current response ends.
            response = obj(payload.get("response"))
            for item in map(obj, items(response.get("output"))):
                if item.get("type") == "function_call" and item.get("call_id") not in self._held:
                    call = tool_call(item)
                    self._held[call.id] = call
            calls, self._held = list(self._held.values()), {}
            status = str(response.get("status") or "completed")
            if status != "completed":
                return [RealtimeResponseCompletedEvent(reason=status, provider_metadata=payload)]
            self._pending.update(call.id for call in calls)
            return [*(RealtimeToolCallEvent(tool_call=call) for call in calls),
                    RealtimeResponseCompletedEvent(reason="tool-calls" if calls else status, provider_metadata=payload)]
        return []


_LIVE_CONTEXT = {"commentary": "commentary", "thinking": "thinking", "instructions": "instruction"}


class QwenAudioLiveSession(_QwenVoiceSession):
    """Beta Qwen Audio Live session. Delegation events arrive on `native_event_stream()`."""

    final_event: dict[str, Any] | None = None

    def _event(self, kind: str, **fields: Any) -> dict[str, Any]:
        return {"type": kind, "event_id": uuid4().hex, **fields}

    def _close_payload(self) -> dict[str, Any]:
        return self._event("session.close")

    async def send_audio(self, frame: AudioFrame) -> None:
        await self.send_native(self._event("session.input_audio.append", audio=_b64(pcm_frame(frame, 16000))))

    async def send_text(self, text: str) -> None:
        await self.send_native(self._event("session.item.create", item=_user_message(text)))

    async def send_tool_result(self, result: ToolExecutionResult) -> None:
        await self.send_native(self._event("session.item.create", item=_tool_item(result)))
        await self._tool_result_sent(result)

    async def set_muted(self, muted: bool) -> None:
        await self.send_native(self._event("session.input_audio.mute" if muted else "session.input_audio.unmute"))

    async def append_context(
        self, content: str, *, delegation_id: str | None = None, kind: str = "commentary",
        error: dict[str, Any] | None = None,
    ) -> None:
        """Report progress (`thinking`), a question (`instructions`) or a result (`commentary`)."""
        if kind not in _LIVE_CONTEXT:
            raise ValidationError("kind must be commentary, thinking or instructions.")
        fields: dict[str, Any] = {"content": required_text(content, "content")}
        if delegation_id is not None or kind != "commentary":
            fields["delegation_id"] = required_text(delegation_id, "delegation_id")
        if error is not None:
            fields["error"] = error
        await self.send_native(self._event(f"session.{_LIVE_CONTEXT[kind]}.append", **fields))

    async def _parse(self, payload: dict[str, Any]) -> list[RealtimeEvent]:
        kind = payload.get("type")
        if kind == "session.output_audio.delta":
            return [_audio_out(payload)]
        if kind in {"session.input_transcript.delta", "session.output_transcript.delta"}:
            return [RealtimeTranscriptEvent(
                text=str(payload.get("delta") or ""), provider_metadata=payload,
                role="user" if kind == "session.input_transcript.delta" else "assistant",
            )]
        if kind == "session.event":
            event = obj(payload.get("event"))
            item = obj(event.get("item"))
            if event.get("type") == "response.output_item.done" and item.get("type") == "function_call":
                return [RealtimeToolCallEvent(tool_call=tool_call(item))]
        if kind == "error":
            return [error_event(payload, "Qwen Live error.")]
        if kind == "session.closed":
            self.final_event = payload
            return [RealtimeSessionEndedEvent(reason=str(payload.get("reason") or "provider-close"),
                                              provider_metadata=payload)]
        return []


def _envelope(action: str, task_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"header": {"action": action, "task_id": task_id, "streaming": "duplex"},
            "payload": payload or {"input": {}}}


def _run_task(task_id: str, model: str, parameters: dict[str, Any], context: list[Any]) -> dict[str, Any]:
    if parameters["format"] not in _ASR_FORMATS:
        raise UnsupportedFeatureError(f'{model} cannot read "{parameters["format"]}" audio.')
    return _envelope("run-task", task_id, {
        "task_group": "audio", "task": "asr", "function": "recognition", "model": model,
        "parameters": parameters, "input": {"context": context} if context else {},
    })


def _task_event(payload: dict[str, Any]) -> str:
    header = obj(payload.get("header"))
    if header.get("event") == "task-failed":
        raise provider_failure("qwen", "streaming transcription", header)
    return str(header.get("event"))


def _sentence(payload: dict[str, Any]) -> dict[str, Any]:
    sentence = obj(obj(obj(payload.get("payload")).get("output")).get("sentence"))
    return {} if sentence.get("heartbeat") else sentence


class QwenStreamingASRSession(MediaRealtimeSession):
    """Beta streaming recognition. `finish()` or a final frame drains the remaining results."""

    _close_timeout = 30.0

    def __init__(self, model: MediaRealtimeModel, prepared: Any, connection: RealtimeConnection) -> None:
        config, parameters, context = prepared
        super().__init__(provider=model.provider, model_id=model.model_id, capabilities=model.capabilities,
                         config=config, connection=connection)
        self.task_id = str(uuid4())
        self._format = parameters["format"]
        self._start_event = _run_task(self.task_id, model.model_id, parameters, context)

    async def _handshake(self) -> RealtimeSessionStartedEvent:
        await self._connection.send_json(self._start_event)
        payload = await self._read()
        if _task_event(payload) != "task-started":
            raise ParseError("Qwen did not start the transcription task.")
        return RealtimeSessionStartedEvent(session_id=self.task_id, provider_metadata=payload)

    def _close_payload(self) -> dict[str, Any]:
        return _envelope("finish-task", self.task_id)

    async def send_audio(self, frame: AudioFrame) -> None:
        self._ensure_open()
        if self._closing:
            raise ValidationError("The transcription task is finishing.")
        if frame.data or not frame.is_final:
            data = pcm_frame(frame, self.config.input_sample_rate_hz) if self._format == "pcm" else input_bytes(frame.data)
            await send_bytes(self._connection, data)
        if frame.is_final:
            await self.finish()

    async def finish(self) -> None:
        if not self._closing:
            await self.send_native(self._close_payload())
            self._closing = True

    async def update_context(self, context: list[dict[str, Any]]) -> None:
        await self.send_native(_envelope("continue-task", self.task_id, {"input": {"context": context}}))

    async def _parse(self, payload: dict[str, Any]) -> list[RealtimeEvent]:
        event = _task_event(payload)
        if event == "task-finished":
            return [RealtimeSessionEndedEvent(reason="task-finished", provider_metadata=payload)]
        sentence = _sentence(payload) if event == "result-generated" else {}
        if not sentence.get("text"):
            return []
        return [RealtimeTranscriptEvent(
            text=str(sentence["text"]), role="user", is_final=sentence.get("sentence_end") is True,
            item_id=str(sentence["sentence_id"]) if "sentence_id" in sentence else None, provider_metadata=payload,
        )]


def _asr_format(audio: AudioInput, override: Any) -> str:
    return "opus" if override is None and base_media_type(audio.media_type) == "audio/ogg" else audio_format(audio, override)


class QwenAudioRealtimeModel(MediaRealtimeModel):
    def __init__(
        self, model_id: str, url: str, headers: dict[str, str], factory: RealtimeConnectionFactory | None,
    ) -> None:
        self._family = qwen_audio_family(model_id)
        streaming = self._family == "streaming"
        super().__init__("qwen", model_id, STREAMING_ASR_CAPABILITIES if streaming else VOICE_CAPABILITIES,
                         url, headers, factory)
        if self._family != "realtime":
            self._live_agent_unsupported = f"{model_id} has no per-turn completion for stream_live_agent()."

    def _prepare(self, config: RealtimeSessionConfig) -> Any:
        if self._family == "streaming":
            reject_options(self.model_id, voice=config.voice, tools=config.tools or None,
                           turn_detection=config.turn_detection)
            context, parameters = asr_parameters(config.instructions, None, config.provider_options)
            probe = AudioInput(data=b"", media_type=config.input_audio_media_type or "audio/pcm")
            parameters["format"] = _asr_format(probe, parameters.get("format"))
            parameters.setdefault("sample_rate", config.input_sample_rate_hz or 16000)
            _run_task("", self.model_id, parameters, context)
            resolved = pcm_config(
                replace(config, input_audio_media_type=None, input_sample_rate_hz=None),
                self.model_id, parameters["sample_rate"], None,
            )
            return replace(resolved, input_audio_media_type=probe.media_type), parameters, context

        config = pcm_config(config, self.model_id, 16000, 24000)
        if self._family == "realtime":
            return config, _realtime_settings(
                config.instructions, config.voice, config.tools, config.turn_detection, config.provider_options,
            )
        if not config.auto_response:
            raise UnsupportedFeatureError(f"{self.model_id} always responds automatically.")
        legacy = self.model_id.startswith("qwen-audio-3")
        settings: dict[str, Any] = (
            {"model": "qwen-audio-4.0-realtime-preview", "turn_detection": {"type": "duplex"},
             "delegation": {"type": "client"}} if legacy else {"delegation": {"type": "none"}}
        )
        settings.update(deepcopy(options_dict(config.provider_options)))
        for key, value in (("instructions", config.instructions), ("voice", config.voice),
                           ("turn_detection", config.turn_detection)):
            if value is not None:
                settings[key] = value
        if config.tools:
            settings["tools"] = [{"type": "function", **tool} for tool in function_tools(config.tools)]
        return config, settings

    def _session(self, prepared: Any, connection: RealtimeConnection) -> MediaRealtimeSession:
        kind: Callable[..., MediaRealtimeSession] = {
            "streaming": QwenStreamingASRSession, "realtime": QwenAudioRealtimeSession,
        }.get(self._family or "", QwenAudioLiveSession)
        return kind(self, prepared, connection)


@dataclass(slots=True)
class QwenStreamingTranscriptionModel:
    """One-shot transcription of a recording through a streaming model."""

    provider: str
    model_id: str
    url: str
    headers: dict[str, str] = field(repr=False)
    connection_factory: RealtimeConnectionFactory | None = field(default=None, repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: TRANSCRIPTION_CAPABILITIES)

    async def transcribe(
        self, *, audio: AudioInput, prompt: str | None = None, language: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> TranscriptionOutput:
        data = input_bytes(audio.data)
        context, parameters = asr_parameters(prompt, language, provider_options)
        parameters["format"] = _asr_format(audio, parameters.get("format"))
        if "sample_rate" not in parameters:
            parameters["sample_rate"] = 16000
            if parameters["format"] == "wav":
                try:
                    with wave.open(io.BytesIO(data)) as recording:
                        parameters["sample_rate"] = recording.getframerate()
                except (wave.Error, EOFError):
                    raise ValidationError('Pass provider_options["sample_rate"] for this WAV file.') from None
        task_id = str(uuid4())
        start = _run_task(task_id, self.model_id, parameters, context)
        limit = timeout_seconds(options)
        sentences: list[dict[str, Any]] = []
        async with asyncio.timeout(limit):
            connection = await open_connection(
                "qwen", self.connection_factory, self.url, dict(self.headers),
                RealtimeConnectOptions(timeout_ms=int(limit * 1000)),
            )
            sender: asyncio.Task[None] | None = None

            async def send() -> None:
                for offset in range(0, len(data), 3200):
                    await send_bytes(connection, data[offset:offset + 3200])
                await connection.send_json(_envelope("finish-task", task_id))

            try:
                await connection.send_json(start)
                if _task_event(await receive_event(connection, "qwen")) != "task-started":
                    raise ParseError("Qwen did not start the transcription task.")
                sender = asyncio.create_task(send())
                while True:
                    receiver = asyncio.create_task(receive_event(connection, "qwen"))
                    try:
                        await asyncio.wait({receiver, sender}, return_when=asyncio.FIRST_COMPLETED)
                        if sender.done():
                            sender.result()
                        payload = await receiver
                    finally:
                        receiver.cancel()
                    event = _task_event(payload)
                    if event == "task-finished":
                        break
                    sentence = _sentence(payload)
                    if event == "result-generated" and sentence.get("sentence_end") is True:
                        sentences.append(sentence)
            finally:
                if sender is not None:
                    sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)
                await close_quietly(connection)
        return TranscriptionOutput(
            text="".join(str(sentence.get("text") or "") for sentence in sentences), audio=audio,
            raw_response={"task_id": task_id, "sentences": sentences,
                          "usage": obj(payload.get("payload")).get("usage")},
        )
