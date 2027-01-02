"""Amazon Nova Sonic bidirectional streaming protocol."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib
import json
import os
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from ..errors import ConfigurationError, UnsupportedFeatureError, ValidationError, ZhivexAIError
from ..messages import is_callable_tool_definition, serialize_json_value
from ..realtime import (
    CallbackRealtimeSession,
    RealtimeConnection,
    RealtimeConnectionFactory,
    RealtimeSessionCallbacks,
    encode_audio_frame,
    tool_result_payload,
    unsupported_browser_token,
)
from ..schema import create_schema_adapter
from ..types import (
    AudioFrame,
    ModelCapabilities,
    RealtimeAudioOutputEvent,
    RealtimeConnectOptions,
    RealtimeEvent,
    RealtimeModel,
    RealtimeResponseCompletedEvent,
    RealtimeSession,
    RealtimeSessionConfig,
    RealtimeSessionEndedEvent,
    RealtimeTextDeltaEvent,
    RealtimeTokenResult,
    RealtimeToolCallEvent,
    RealtimeTranscriptEvent,
    ToolCall,
    ToolChoiceName,
    ToolExecutionResult,
)
from ._bedrock_profiles import REALTIME_CAPABILITIES, base_model_id
from ._payload import drop_none

_SONIC = re.compile(r"amazon\.nova-(?:[2-9]|[1-9]\d)(?:-\d+)?-sonic")
_RATES = (8000, 16000, 24000)
_MEDIA = ("audio/pcm", "audio/lpcm", "audio/l16")
_OPTIONS = ("inferenceConfiguration", "history", "realtime_url", "headers", "protocol")
_DEFAULT_INSTRUCTIONS = "You are a helpful voice assistant. Keep your responses short and conversational."
_END: dict[str, Any] = {"event": {"streamEnd": {}}}
_SILENCE_SECONDS = 0.064


def is_sonic_model(model_id: str) -> bool:
    return bool(_SONIC.match(base_model_id(model_id)))


def _event(name: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"event": {name: body or {}}}


def _rate(value: int | None, default: int) -> int:
    if value is None:
        return default
    if value not in _RATES:
        raise ValidationError("Nova Sonic audio sample rates are 8000, 16000, or 24000 Hz.")
    return value


def _check_media(media_type: str | None, channels: int | None) -> None:
    if media_type and media_type.split(";")[0].strip().lower() not in _MEDIA:
        raise ValidationError('Nova Sonic accepts 16-bit linear PCM audio ("audio/pcm").')
    if channels not in (None, 1):
        raise ValidationError("Nova Sonic accepts mono audio only.")


def _audio_format(rate: int) -> dict[str, Any]:
    return {"mediaType": "audio/lpcm", "sampleRateHertz": rate, "sampleSizeBits": 16, "channelCount": 1,
            "encoding": "base64", "audioType": "SPEECH"}


def _json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _tool_configuration(config: RealtimeSessionConfig) -> dict[str, Any] | None:
    if not config.tools or config.tool_choice == "none":
        return None
    tools = []
    for definition in config.tools.values():
        if not is_callable_tool_definition(definition):
            raise UnsupportedFeatureError("Nova Sonic accepts client function tools only.")
        tools.append({"toolSpec": {
            "name": definition.name, "description": definition.description or definition.name,
            "inputSchema": {"json": json.dumps(create_schema_adapter(definition.schema).json_schema())},
        }})
    choice = config.tool_choice
    mapped: dict[str, Any] | None = None
    if isinstance(choice, ToolChoiceName):
        mapped = {"tool": {"name": choice.tool_name}}
    elif choice == "required":
        mapped = {"any": {}}
    elif choice == "auto":
        mapped = {"auto": {}}
    return drop_none({"tools": tools, "toolChoice": mapped})


class _SonicProtocol:
    def __init__(self, config: RealtimeSessionConfig) -> None:
        options = dict(config.provider_options or {})
        unknown = sorted(set(options) - set(_OPTIONS))
        if unknown:
            raise ValidationError(f"Unknown Nova Sonic provider options: {', '.join(unknown)}.")
        if config.translation_target_language_code is not None:
            raise UnsupportedFeatureError("Nova Sonic does not support translation_target_language_code.")
        _check_media(config.input_audio_media_type, config.channels)
        _check_media(config.output_audio_media_type, None)
        self.input_rate = _rate(config.input_sample_rate_hz, 16000)
        self.output_rate = _rate(config.output_sample_rate_hz, 24000)
        self.prompt = str(uuid.uuid4())
        self.audio: str | None = None
        self.live_audio = False
        self.closed = False
        self._blocks: dict[str, dict[str, Any]] = {}
        self._usage: dict[str, Any] | None = None
        self._active = False
        self.initial = self._initial(config, options)

    def _content(self, name: str, block: str, /, **fields: Any) -> list[dict[str, Any]]:
        ids = {"promptName": self.prompt, "contentName": block}
        return [_event(name, {**ids, **fields})]

    def _block(self, start: dict[str, Any], name: str, content: str) -> list[dict[str, Any]]:
        block = str(uuid.uuid4())
        return [*self._content("contentStart", block, **start), *self._content(name, block, content=content),
                *self._content("contentEnd", block)]

    def _text(self, role: str, text: str, interactive: bool) -> list[dict[str, Any]]:
        return self._block({"type": "TEXT", "interactive": interactive, "role": role,
                            "textInputConfiguration": {"mediaType": "text/plain"}}, "textInput", text)

    def _initial(self, config: RealtimeSessionConfig, options: dict[str, Any]) -> list[dict[str, Any]]:
        turn = None
        if config.turn_detection:
            sensitivity = str(config.turn_detection.get("endpointingSensitivity") or "").upper()
            if set(config.turn_detection) != {"endpointingSensitivity"} or sensitivity not in ("HIGH", "MEDIUM", "LOW"):
                raise ValidationError('Nova Sonic turn_detection is {"endpointingSensitivity": "HIGH" | "MEDIUM" | "LOW"}.')
            turn = {"endpointingSensitivity": sensitivity}
        inference = {"maxTokens": 1024, "topP": 0.9, "temperature": 0.7, **(options.get("inferenceConfiguration") or {})}
        tools = _tool_configuration(config)
        events = [
            _event("sessionStart", drop_none({"inferenceConfiguration": inference, "turnDetectionConfiguration": turn})),
            _event("promptStart", drop_none({
                "promptName": self.prompt,
                "textOutputConfiguration": {"mediaType": "text/plain"},
                "audioOutputConfiguration": {**_audio_format(self.output_rate), "voiceId": config.voice or "matthew"},
                "toolUseOutputConfiguration": {"mediaType": "application/json"} if tools else None,
                "toolConfiguration": tools,
            })),
            *self._text("SYSTEM", config.instructions or _DEFAULT_INSTRUCTIONS, False),
        ]
        for turn_item in options.get("history") or []:
            role = str(turn_item.get("role") or "").upper() if isinstance(turn_item, dict) else ""
            if role not in ("USER", "ASSISTANT") or not isinstance(turn_item.get("text"), str):
                raise ValidationError('Nova Sonic history items are {"role": "user" | "assistant", "text": str}.')
            events.extend(self._text(role, turn_item["text"], False))
        return events

    def _open_audio(self, rate: int) -> list[dict[str, Any]]:
        if self.audio is not None:
            return []
        self.audio, self.input_rate = str(uuid.uuid4()), rate
        return self._content("contentStart", self.audio, type="AUDIO", interactive=True, role="USER",
                             audioInputConfiguration=_audio_format(rate))

    def _close_audio(self) -> list[dict[str, Any]]:
        if self.audio is None:
            return []
        block, self.audio = self.audio, None
        return self._content("contentEnd", block)

    def audio_payloads(self, frame: AudioFrame, _config: RealtimeSessionConfig) -> list[dict[str, Any]]:
        _check_media(frame.media_type, frame.channels)
        rate = _rate(frame.sample_rate_hz, self.input_rate)
        if self.audio is not None and rate != self.input_rate:
            raise ValidationError("Nova Sonic keeps one input sample rate per audio stream.")
        self.live_audio = not frame.is_final
        events = self._open_audio(rate)
        encoded = encode_audio_frame(frame)
        if encoded:
            events.extend(self._content("audioInput", str(self.audio), content=encoded))
        if frame.is_final:
            events.extend(self._close_audio())
        return events

    def text_payloads(self, text: str, _config: RealtimeSessionConfig) -> list[dict[str, Any]]:
        if not text:
            raise ValidationError("Nova Sonic text input cannot be empty.")
        return [*self._open_audio(self.input_rate), *self._text("USER", text, True)]

    def silence(self) -> list[dict[str, Any]]:
        if self.live_audio or self.audio is None or self.closed:
            return []
        data = bytes(int(self.input_rate * _SILENCE_SECONDS) * 2)
        return self._content("audioInput", self.audio, content=base64.b64encode(data).decode("ascii"))

    def tool_payloads(self, result: ToolExecutionResult, _config: RealtimeSessionConfig) -> list[dict[str, Any]]:
        output = serialize_json_value(tool_result_payload(result))
        if not isinstance(output, dict):
            output = {"result": output}
        return self._block({"type": "TOOL", "interactive": False, "role": "TOOL", "toolResultInputConfiguration": {
            "toolUseId": result.tool_call_id, "type": "TEXT", "textInputConfiguration": {"mediaType": "text/plain"},
        }}, "toolResult", json.dumps(output, ensure_ascii=False))

    def update_payloads(self, _config: RealtimeSessionConfig) -> list[dict[str, Any]]:
        raise UnsupportedFeatureError("Nova Sonic fixes its configuration when the session starts. Open a new session.")

    def close_payloads(self, _config: RealtimeSessionConfig) -> list[dict[str, Any]]:
        self.closed = True
        return [*self._close_audio(), _event("promptEnd", {"promptName": self.prompt}), _event("sessionEnd")]

    def _complete(self, reason: str, body: dict[str, Any]) -> list[RealtimeEvent]:
        if not self._active:
            return []
        self._active = False
        return [RealtimeResponseCompletedEvent(
            reason=reason, provider_metadata=drop_none({**body, "usage": self._usage}))]

    def parse(self, payload: dict[str, Any]) -> list[RealtimeEvent]:
        event = payload.get("event")
        if not isinstance(event, dict) or not event:
            return []
        name, body = next(iter(event.items()))
        if not isinstance(body, dict):
            return []
        item, response = body.get("contentId"), body.get("completionId")
        meta = {key: value for key, value in body.items() if key != "content"}
        block = self._blocks.get(str(item), {})
        if name == "streamEnd":
            return [RealtimeSessionEndedEvent(reason="stream-closed")]
        if name == "usageEvent":
            self._usage = body
        elif name == "contentStart":
            extra = _json(body.get("additionalModelFields"))
            self._blocks[str(item)] = {
                "role": body.get("role"), "type": body.get("type"), "text": "",
                "stage": extra.get("generationStage") if isinstance(extra, dict) else None,
                "rate": (body.get("audioOutputConfiguration") or {}).get("sampleRateHertz") or self.output_rate,
            }
        elif name == "textOutput":
            text = str(body.get("content") or "")
            marker = _json(text) if "interrupted" in text else None
            if isinstance(marker, dict) and marker.get("interrupted") is True:
                return self._complete("INTERRUPTED", body)
            if block.get("role") == "USER":
                return [RealtimeTranscriptEvent(text=text, role="user", is_final=True, item_id=item,
                                                response_id=response, provider_metadata=meta)]
            self._active = True
            if block.get("stage") == "FINAL":
                block["text"] += text
                return []
            return [RealtimeTextDeltaEvent(text_delta=text, item_id=item, response_id=response, provider_metadata=meta)]
        elif name == "audioOutput":
            self._active = True
            return [RealtimeAudioOutputEvent(
                audio=base64.b64decode(body.get("content") or ""), sample_rate_hz=block.get("rate", self.output_rate),
                channels=1, item_id=item, response_id=response, provider_metadata=meta)]
        elif name == "toolUse":
            arguments = _json(body.get("content") or "{}")
            if not isinstance(arguments, dict):
                raise ValidationError("Nova Sonic returned invalid tool arguments.")
            return [RealtimeToolCallEvent(tool_call=ToolCall(
                id=str(body.get("toolUseId") or ""), name=str(body.get("toolName") or ""), input=arguments,
                provider_metadata={"provider": "bedrock"}))]
        elif name == "contentEnd":
            self._blocks.pop(str(item), None)
            events: list[RealtimeEvent] = []
            if block.get("text"):
                events.append(RealtimeTranscriptEvent(text=block["text"], role="assistant", is_final=True,
                                                      item_id=item, response_id=response, provider_metadata=meta))
            if block.get("role") == "ASSISTANT" and body.get("stopReason") in ("END_TURN", "INTERRUPTED"):
                events.extend(self._complete(body["stopReason"], body))
            return events
        elif name == "completionEnd":
            return self._complete(str(body.get("stopReason") or "END_TURN"), body)
        return []


class _SonicSession(CallbackRealtimeSession):
    """Serializes event groups and keeps text-only sessions streaming."""

    def __init__(self, protocol: _SonicProtocol, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._protocol = protocol
        self._lock = asyncio.Lock()
        self._pump: asyncio.Task[None] | None = None

    async def _send_payloads(self, payloads: list[dict[str, Any]]) -> None:
        async with self._lock:
            await super()._send_payloads(payloads)

    async def send_text(self, text: str) -> None:
        await super().send_text(text)
        if not self._protocol.live_audio and (self._pump is None or self._pump.done()):
            self._pump = asyncio.create_task(self._keep_alive())

    async def _keep_alive(self) -> None:
        # Nova Sonic processes text input only while audio keeps arriving.
        with contextlib.suppress(Exception):
            while True:
                async with self._lock:
                    payloads = self._protocol.silence()
                    if not payloads:
                        return
                    await super()._send_payloads(payloads)
                await asyncio.sleep(_SILENCE_SECONDS)

    async def aclose(self) -> None:
        if self._pump is not None:
            self._pump.cancel()
            await asyncio.gather(self._pump, return_exceptions=True)
        if self._ended and not self._closed:
            self._callbacks.build_close_payloads = None
        await super().aclose()


class _EndAwareConnection:
    """Turns the end of the event stream into a session end."""

    def __init__(self, connection: RealtimeConnection) -> None:
        self._connection = connection

    async def send_json(self, payload: dict[str, Any]) -> None:
        await self._connection.send_json(payload)

    async def recv_json(self) -> Any:
        payload = await self._connection.recv_json()
        return _END if payload is None else payload

    async def close(self) -> None:
        await self._connection.close()


class _AwsStreamConnection:
    def __init__(self, client: Any, stream: Any, models: Any) -> None:
        self._client, self._stream, self._models = client, stream, models
        self._output: Any = None

    async def send_json(self, payload: dict[str, Any]) -> None:
        part = self._models.BidirectionalInputPayloadPart(bytes_=json.dumps(payload).encode())
        await self._stream.input_stream.send(self._models.InvokeModelWithBidirectionalStreamInputChunk(value=part))

    async def recv_json(self) -> Any:
        if self._output is None:
            _, self._output = await self._stream.await_output()
        while True:
            event = await self._output.receive()
            if event is None:
                return None
            value = getattr(event, "value", None)
            if value is None:
                continue
            if not hasattr(value, "bytes_"):
                raise ZhivexAIError(f"Bedrock stream failed: {getattr(value, 'message', None) or value}")
            if value.bytes_:
                return json.loads(value.bytes_)

    async def close(self) -> None:
        try:
            with contextlib.suppress(Exception):
                async with asyncio.timeout(3):
                    await self._stream.input_stream.close()
                    await self._stream.close()
        finally:
            await self._client.close()


async def _open_aws_stream(model_id: str, region: str | None) -> RealtimeConnection:
    try:
        aio = importlib.import_module("aws_sdk_bedrock_runtime.aio")
        models = importlib.import_module("aws_sdk_bedrock_runtime.models")
        transport = importlib.import_module("smithy_http.aio.crt").AWSCRTHTTPClient()
        client_type = aio.AsyncBedrockRuntimeClient
    except Exception as error:
        raise ConfigurationError(
            'Nova Sonic requires pip install "aws-sdk-bedrock-runtime[awscrt]~=0.16.0" on Python 3.12 or later, '
            "or an injected realtime_connection_factory."
        ) from error
    client = client_type(transport=transport, **drop_none({"region": region}))
    try:
        stream = await client.invoke_model_with_bidirectional_stream(
            models.InvokeModelWithBidirectionalStreamOperationInput(model_id=model_id))
    except BaseException:
        await client.close()
        raise
    return _AwsStreamConnection(client, stream, models)


@dataclass(slots=True)
class BedrockSonicModel(RealtimeModel):
    model_id: str
    region: str | None = None
    connection_factory: RealtimeConnectionFactory | None = None
    legacy: Callable[[], RealtimeModel] | None = None
    provider: str = "bedrock"
    capabilities: ModelCapabilities = field(default_factory=lambda: REALTIME_CAPABILITIES)

    async def connect(
        self,
        config: RealtimeSessionConfig | None = None,
        options: RealtimeConnectOptions | None = None,
    ) -> RealtimeSession:
        config = config or RealtimeSessionConfig()
        extra = config.provider_options or {}
        if extra.get("protocol") == "legacy" and self.legacy is not None:
            return await self.legacy().connect(config, options)
        protocol = _SonicProtocol(config)
        region = self.region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        opening: Awaitable[RealtimeConnection]
        if self.connection_factory is not None:
            url = extra.get("realtime_url") or (
                f"https://bedrock-runtime.{region or 'us-east-1'}.amazonaws.com/model/"
                f"{quote(self.model_id, safe='')}/invoke-with-bidirectional-stream")
            opening = self.connection_factory(str(url), dict(extra.get("headers") or {}), options)
        else:
            opening = _open_aws_stream(self.model_id, region)
        timeout = options.timeout_ms / 1000 if options and options.timeout_ms is not None else None
        async with asyncio.timeout(timeout):
            connection = await opening
        session = _SonicSession(
            protocol, provider=self.provider, model_id=self.model_id, capabilities=self.capabilities, config=config,
            connection=_EndAwareConnection(connection),
            callbacks=RealtimeSessionCallbacks(
                parse_event=protocol.parse, build_audio_payloads=protocol.audio_payloads,
                build_text_payloads=protocol.text_payloads, build_tool_result_payloads=protocol.tool_payloads,
                build_update_payloads=protocol.update_payloads,
                build_initial_payloads=lambda _: protocol.initial, build_close_payloads=protocol.close_payloads,
            ),
        )
        await session.initialize()
        return session

    async def create_browser_token(
        self,
        config: RealtimeSessionConfig | None = None,
        options: RealtimeConnectOptions | None = None,
    ) -> RealtimeTokenResult:
        return await unsupported_browser_token(config=config, options=options)
