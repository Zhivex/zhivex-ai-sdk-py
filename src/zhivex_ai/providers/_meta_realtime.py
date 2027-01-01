"""Meta streaming transcription and Muse Realtime Voice over WebSocket."""

from __future__ import annotations

import asyncio
import base64
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from ..errors import UnsupportedFeatureError, ValidationError
from ..realtime import RealtimeConnection, RealtimeConnectionFactory
from ..types import (
    AudioFrame, RealtimeAudioOutputEvent, RealtimeErrorEvent, RealtimeEvent, RealtimeResponseCompletedEvent,
    RealtimeSessionConfig, RealtimeSessionStartedEvent, RealtimeToolCallEvent, RealtimeTranscriptEvent, ToolCall,
    ToolExecutionResult,
)
from ._media import (
    decode_base64, function_tools, items, media_capabilities, obj, options_dict, provider_failure, required_text,
    send_bytes, tool_call, tool_output,
)
from ._media_realtime import MediaRealtimeModel, MediaRealtimeSession, pcm_config, pcm_frame

VOICE_CAPABILITIES = media_capabilities(
    tools=True, audio_input=True, audio_output=True, realtime=True, realtime_audio_input=True,
    realtime_audio_output=True, realtime_tools=True,
)
ASR_CAPABILITIES = media_capabilities(audio_input=True, realtime=True, realtime_audio_input=True)
_ASR_ENCODINGS = {24000: "PCM_24KHZ", 16000: "PCM_16KHZ"}


class _MetaSession(MediaRealtimeSession):
    def __init__(self, model: MetaRealtimeModel, prepared: Any, connection: RealtimeConnection) -> None:
        config, self._handshake_body = prepared
        super().__init__(provider="meta", model_id=model.model_id, capabilities=model.capabilities,
                         config=config, connection=connection)

    async def _open(self) -> dict[str, Any]:
        await self._connection.send_json(self._handshake_body)
        self._handshake_body = {}  # Holds the API key.
        return await self._read()


class MetaTranscriptionSession(_MetaSession):
    """Beta streaming transcription. Pace audio at about real time."""

    _close_timeout = 15.0

    def __init__(self, model: MetaRealtimeModel, prepared: Any, connection: RealtimeConnection) -> None:
        super().__init__(model, prepared, connection)
        self._turns = self._handshake_body.get("mode", "PUSH_TO_TALK") != "PUSH_TO_TALK"
        self._turn: str | None = None
        self._speakers: dict[str | None, str] = {}
        self._failed = False

    async def _handshake(self) -> RealtimeSessionStartedEvent:
        payload = await self._open()
        if "sessionId" not in payload or payload.get("type") == "error":
            raise provider_failure("meta", "transcription setup", payload)
        return RealtimeSessionStartedEvent(session_id=payload["sessionId"], provider_metadata=payload)

    def _close_payload(self) -> dict[str, Any]:
        return {"type": "endStream"}

    def _clean_close(self, error: ConnectionError) -> bool:
        return not self._failed and type(error.__cause__).__name__ != "ConnectionClosedError"

    async def finish(self) -> None:
        if not self._closing:
            await self.send_native(self._close_payload())
            self._closing = True

    async def send_audio(self, frame: AudioFrame) -> None:
        self._ensure_open()
        if self._closing:
            raise ValidationError("The transcription stream is finishing.")
        if frame.data or not frame.is_final:
            await send_bytes(self._connection, pcm_frame(frame, self.config.input_sample_rate_hz))
        if frame.is_final:
            await self.finish()

    async def _parse(self, payload: dict[str, Any]) -> list[RealtimeEvent]:
        kind = payload.get("type")
        text = str(payload.get("transcript") or "")
        if kind == "speechStart":
            self._turn = str(payload.get("turnId"))
        elif kind == "speaker":
            self._speakers[self._turn] = str(payload.get("label"))
        elif kind == "transcript":
            return [RealtimeTranscriptEvent(text=text, role="user", item_id=self._turn, provider_metadata=payload,
                                            is_final=not self._turns and payload.get("final") is True)]
        elif kind == "speechComplete":
            turn = str(payload.get("turnId"))
            speaker = self._speakers.pop(turn, None)
            return [RealtimeTranscriptEvent(text=text, role="user", is_final=True, item_id=turn,
                                            provider_metadata={**payload, "speaker": speaker} if speaker else payload)]
        elif kind == "error":
            self._failed = True
            return [RealtimeErrorEvent(message=str(payload.get("message") or "Meta transcription error."),
                                       provider_metadata=payload)]
        return []


def _event(kind: str, **fields: Any) -> dict[str, Any]:
    return {"event_id": f"evt_{uuid4().hex}", "type": kind, "message": {"type": kind, **fields}}


def _text(value: str) -> list[dict[str, str]]:
    return [{"type": "input_text", "text": required_text(value, "text")}]


@dataclass(slots=True)
class _Step:
    calls: list[ToolCall] = field(default_factory=list)
    results: dict[str, ToolExecutionResult] = field(default_factory=dict)
    sent: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class MetaVoiceSession(_MetaSession):
    """Beta Muse Realtime Voice session. Keep sending audio, including silence."""

    def __init__(self, model: MetaRealtimeModel, prepared: Any, connection: RealtimeConnection) -> None:
        super().__init__(model, prepared, connection)
        detection = self._handshake_body["session"]["audio"]["input"]["turn_detection"]
        self._manual = obj(detection.get("vad_settings")).get("type") == "manual_endpointing"
        self._held: dict[str, _Step] = {}
        self._steps: dict[str, _Step] = {}

    async def _handshake(self) -> RealtimeSessionStartedEvent:
        payload = await self._open()
        if payload.get("type") != "session.created":
            raise provider_failure("meta", "realtime setup", obj(payload.get("message")).get("error") or payload)
        session = obj(obj(payload.get("message")).get("session"))
        return RealtimeSessionStartedEvent(session_id=session.get("id"), provider_metadata=payload)

    async def _send(self, kind: str, **fields: Any) -> None:
        await self.send_native(_event(kind, **fields))

    async def create_response(self) -> None:
        await self._send("response.create")

    async def cancel_response(self) -> None:
        await self._send("response.cancel")

    async def _respond(self) -> None:
        if self.config.auto_response:
            await self.create_response()

    async def send_audio(self, frame: AudioFrame) -> None:
        if frame.data or not (frame.is_final and self._manual):
            audio = base64.b64encode(pcm_frame(frame, 24000)).decode()
            await self._send("input_audio_buffer.append", audio=audio)
        if frame.is_final and self._manual:
            await self._send("input_audio_buffer.commit")

    async def add_instruction(self, text: str) -> None:
        """Add a developer instruction without asking for a reply."""
        await self._send("conversation.item.create",
                         item={"type": "instruction", "role": "developer", "content": _text(text)})

    async def send_text(self, text: str) -> None:
        await self.add_instruction(text)
        await self._respond()

    async def send_delegation_result(self, delegation_id: str, text: str) -> None:
        await self._send("conversation.item.create", item={
            "type": "commentary", "role": "delegation_output",
            "delegation_id": required_text(delegation_id, "delegation_id"), "content": _text(text),
        })
        await self._respond()

    async def send_tool_result(self, result: ToolExecutionResult) -> None:
        self._ensure_open()
        step = self._steps.get(result.tool_call_id)
        if step is None or result.tool_call_id in step.results:
            raise ValidationError(f'No pending Meta tool call "{result.tool_call_id}".')
        step.results[result.tool_call_id] = result
        await self._tool_result_sent(result)
        # Meta requires outputs in call order, then one continuation per step.
        async with step.lock:
            while step.sent < len(step.calls) and step.calls[step.sent].id in step.results:
                call_id = step.calls[step.sent].id
                step.sent += 1
                del self._steps[call_id]
                await self._send("delegation.item.create", item={
                    "type": "function_call_output", "call_id": call_id,
                    "output": {"type": "text", "value": tool_output(step.results[call_id])},
                })
                if step.sent == len(step.calls):
                    await self._send("delegation.response.create")

    async def _parse(self, payload: dict[str, Any]) -> list[RealtimeEvent]:
        kind, message = payload.get("type"), obj(payload.get("message"))
        ids: dict[str, Any] = {"item_id": message.get("item_id"), "response_id": message.get("response_id")}
        delegation = str(message.get("delegation_id") or "")
        if kind == "response.output_audio.delta":
            return [RealtimeAudioOutputEvent(audio=decode_base64(message.get("delta"), "Meta audio"),
                                             media_type="audio/pcm", sample_rate_hz=24000, channels=1, **ids)]
        transcripts: dict[Any, tuple[Any, str, bool]] = {
            "conversation.item.input_audio_transcription.delta": ("user", "delta", False),
            "conversation.item.input_audio_transcription.completed": ("user", "transcript", True),
            "response.output_audio_transcript.delta": ("assistant", "delta", False),
            "response.output_audio_transcript.done": ("assistant", "transcript", True),
        }
        if kind in transcripts:
            role, key, final = transcripts[kind]
            return [RealtimeTranscriptEvent(text=str(message.get(key) or ""), role=role, is_final=final,
                                            provider_metadata=payload, **ids)]
        if kind == "response.done":
            status = obj(message.get("response")).get("status") or message.get("status") or "completed"
            return [RealtimeResponseCompletedEvent(reason=str(status), provider_metadata=payload)]
        if kind == "delegation.tool_call":
            self._held.setdefault(delegation, _Step()).calls.append(tool_call(message))
        elif kind == "delegation.response.done":
            step = self._held.pop(delegation, None)
            if step and not message.get("output_text") and message.get("status") not in {
                    "cancelled", "superseded", "failed"}:
                self._steps.update((call.id, step) for call in step.calls)
                return [RealtimeToolCallEvent(tool_call=call) for call in step.calls]
        elif kind == "error":
            return [RealtimeErrorEvent(message=str(obj(message.get("error")).get("message") or "Meta realtime error."),
                                       provider_metadata=payload)]
        elif kind == "safety_violation":
            return [RealtimeErrorEvent(message="Meta safety checks blocked this turn.", provider_metadata=payload)]
        return []


def _voice_session(config: RealtimeSessionConfig) -> dict[str, Any]:
    session = deepcopy(options_dict(config.provider_options))
    audio = session["audio"] = options_dict(session.get("audio"), "audio")
    source = audio["input"] = options_dict(audio.get("input"), "audio.input")
    output = audio["output"] = options_dict(audio.get("output"), "audio.output")
    source["format"] = {"type": "audio/pcm", "rate": 24000}
    output["format"] = {"type": "audio/pcm", "rate": 24000}
    detection = options_dict(config.turn_detection or source.get("turn_detection"), "turn_detection")
    detection.setdefault("create_response", config.auto_response)
    detection.setdefault("vad_settings", {"type": "native_vad"})
    source["turn_detection"] = detection
    if config.instructions is not None:
        session["instructions"] = config.instructions
    if config.voice is not None:
        output["voice"] = config.voice
    if config.tools:
        delegation = options_dict(session.get("delegation"), "delegation")
        backend = options_dict(delegation.get("responses"), "delegation.responses")
        if delegation.get("type") != "RESPONSES" or not backend.get("model"):
            raise ValidationError(
                'Meta runs tools through a backend model. Set provider_options["delegation"] to '
                '{"type": "RESPONSES", "responses": {"model": ...}}.')
        backend["tools"] = [*items(backend.get("tools")),
                            *({"type": "function", **tool} for tool in function_tools(config.tools))]
        session["delegation"] = {**delegation, "responses": backend}
    return session


class MetaRealtimeModel(MediaRealtimeModel):
    def __init__(self, model_id: str, url: str, api_key: str, factory: RealtimeConnectionFactory | None) -> None:
        self._asr = url.endswith("/asr/realtime")
        super().__init__("meta", model_id, ASR_CAPABILITIES if self._asr else VOICE_CAPABILITIES, url, {}, factory)
        self._api_key = api_key
        self._live_agent_unsupported = (
            f"{model_id} delegates work in the background; use connect() directly instead of stream_live_agent().")

    def _prepare(self, config: RealtimeSessionConfig) -> Any:
        if not self._asr:
            config = pcm_config(config, self.model_id, 24000, 24000)
            return config, {"model": self.model_id, "authorization": {"access_token": self._api_key},
                            "session": _voice_session(config)}
        rate = config.input_sample_rate_hz or 24000
        if rate not in _ASR_ENCODINGS:
            raise ValidationError(f"{self.model_id} accepts 16 or 24 kHz PCM.")
        config = pcm_config(config, self.model_id, rate, None, "instructions", "voice", "tools", "turn_detection")
        body = options_dict(config.provider_options)
        if "audioEncoding" in body:
            raise UnsupportedFeatureError("Select the encoding with input_sample_rate_hz.")
        return config, {**body, "authorization": {"accessToken": f"Bearer {self._api_key}"},
                        "audioEncoding": _ASR_ENCODINGS[rate], "model": self.model_id}

    def _session(self, prepared: Any, connection: RealtimeConnection) -> MediaRealtimeSession:
        return (MetaTranscriptionSession if self._asr else MetaVoiceSession)(self, prepared, connection)
