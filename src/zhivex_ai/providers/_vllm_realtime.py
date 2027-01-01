"""vLLM realtime transcription protocol.

vLLM expects a top-level ``model`` in ``session.update``, a non-final commit to
start generation, and a final commit to end the utterance.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from ..errors import UnsupportedFeatureError, ValidationError
from ..realtime import (
    CallbackRealtimeSession,
    RealtimeSessionCallbacks,
    encode_audio_frame,
    open_websocket_connection,
    unsupported_browser_token,
)
from ..types import (
    AgentCapabilities,
    AudioFrame,
    ModelCapabilities,
    RealtimeConnectOptions,
    RealtimeResponseCompletedEvent,
    RealtimeSession,
    RealtimeSessionConfig,
    RealtimeTokenResult,
)
from ._payload import drop_none
from .openai_compat import (
    OPENAI_COMPAT_TRANSCRIPTION_CAPABILITIES,
    OpenAICompatibleRealtimeModel,
    _openai_realtime_headers,
    _openai_realtime_parse_event,
    _openai_realtime_url,
)

VLLM_REALTIME_CAPABILITIES = replace(
    OPENAI_COMPAT_TRANSCRIPTION_CAPABILITIES,
    realtime=True,
    realtime_audio_input=True,
    agent_capabilities=AgentCapabilities(),
)
_PCM_TYPES = {"audio/pcm", "audio/pcm16", "audio/l16", "audio/x-pcm"}


def _check_audio(media_type: str | None, sample_rate_hz: int | None, channels: int | None) -> None:
    if (
        (media_type is not None and media_type.split(";")[0].strip().lower() not in _PCM_TYPES)
        or sample_rate_hz not in (None, 16000)
        or channels not in (None, 1)
    ):
        raise ValidationError("vLLM realtime requires mono 16 kHz PCM16 audio (audio/pcm).")


def _session_update(model_id: str, config: RealtimeSessionConfig) -> dict[str, Any]:
    if config.tools or config.tool_choice is not None or config.voice or config.output_audio_media_type:
        raise UnsupportedFeatureError("vLLM realtime supports transcription only, without tools or audio output.")
    _check_audio(config.input_audio_media_type, config.input_sample_rate_hz, config.channels)
    options = config.provider_options or {}
    return drop_none({
        "type": "session.update",
        "model": model_id,
        "language": options.get("language"),
        "prompt": options.get("prompt"),
    })


def _unsupported(*_: Any) -> list[dict[str, Any]]:
    raise UnsupportedFeatureError("vLLM realtime accepts audio input only.")


def _parse_event(payload: dict[str, Any]) -> list[Any]:
    events = _openai_realtime_parse_event(payload)
    if payload.get("type") == "transcription.done":
        events.append(RealtimeResponseCompletedEvent(reason="transcription.done", provider_metadata=payload))
    return events


class _Utterance:
    def __init__(self) -> None:
        self.active = False

    def build(self, frame: AudioFrame, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
        _check_audio(frame.media_type, frame.sample_rate_hz, frame.channels)
        audio = encode_audio_frame(frame)
        payloads: list[dict[str, Any]] = []
        if not self.active and (audio or frame.is_final):
            payloads.append({"type": "input_audio_buffer.commit", "final": False})
            self.active = True
        if audio:
            payloads.append({"type": "input_audio_buffer.append", "audio": audio})
        if frame.is_final:
            payloads.append({"type": "input_audio_buffer.commit", "final": True})
            self.active = False
        return payloads


@dataclass(slots=True)
class VllmRealtimeModel(OpenAICompatibleRealtimeModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: VLLM_REALTIME_CAPABILITIES)

    async def connect(
        self,
        config: RealtimeSessionConfig | None = None,
        options: RealtimeConnectOptions | None = None,
    ) -> RealtimeSession:
        resolved = config or RealtimeSessionConfig()
        _session_update(self.model_id, resolved)
        headers = _openai_realtime_headers(
            self.api_key, auth_header=self.auth_header, auth_prefix=self.auth_prefix,
            extra_headers=dict((resolved.provider_options or {}).get("headers") or {}),
        )
        url = self.realtime_url or _openai_realtime_url(self.base_url, self.model_id, resolved.provider_options)
        factory = self.connection_factory or (lambda u, h, o: open_websocket_connection(u, headers=h, options=o))
        connection = await factory(url, headers, options)

        def update(session_config: RealtimeSessionConfig) -> list[dict[str, Any]]:
            return [_session_update(self.model_id, session_config)]

        session = CallbackRealtimeSession(
            provider=self.provider,
            model_id=self.model_id,
            capabilities=self.capabilities,
            config=resolved,
            connection=connection,
            callbacks=RealtimeSessionCallbacks(
                parse_event=_parse_event,
                build_audio_payloads=_Utterance().build,
                build_text_payloads=_unsupported,
                build_tool_result_payloads=_unsupported,
                build_update_payloads=update,
                build_initial_payloads=update,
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
