"""OpenAI-compatible realtime protocol mapping."""

from __future__ import annotations

import base64
import json
from typing import Any
from urllib.parse import urlencode, urlparse, urlunparse

from ..errors import UnsupportedFeatureError
from ..messages import is_callable_tool_definition
from ..realtime import encode_audio_frame, tool_result_payload
from ..schema import create_schema_adapter
from ..types import (
    AudioFrame,
    RealtimeAudioOutputEvent,
    RealtimeErrorEvent,
    RealtimeResponseCompletedEvent,
    RealtimeSessionConfig,
    RealtimeSessionEndedEvent,
    RealtimeTextDeltaEvent,
    RealtimeToolCallEvent,
    RealtimeTranscriptEvent,
    ToolCall,
    ToolExecutionResult,
)
from ._openai_compat_requests import _map_tool_choice as _map_tool_choice
from ._payload import drop_none


def _openai_realtime_url(base_url: str, model_id: str, provider_options: dict[str, Any] | None = None) -> str:
    override = (provider_options or {}).get("realtime_url")
    if isinstance(override, str) and override:
        return override
    parsed = urlparse(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/")
    query = dict((provider_options or {}).get("realtime_query") or {})
    query.setdefault("model", model_id)
    return urlunparse((scheme, parsed.netloc, f"{path}/realtime", "", urlencode(query), ""))


def _openai_realtime_headers(
    api_key: str,
    *,
    auth_header: str,
    auth_prefix: str,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    value = api_key if not auth_prefix else f"{auth_prefix}{api_key}"
    headers = {auth_header: value}
    headers.update(dict(extra_headers or {}))
    return headers


def _openai_realtime_tools(config: RealtimeSessionConfig) -> list[dict[str, Any]] | None:
    if not config.tools:
        return None
    tools = []
    for tool in config.tools.values():
        if not is_callable_tool_definition(tool):
            raise UnsupportedFeatureError("Normalized realtime tools must be callable function definitions.")
        # Realtime has its own declaration schema, without Responses' strict,
        # output_schema, allowed_callers or defer_loading fields.
        tools.append({
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": create_schema_adapter(tool.schema).json_schema(),
        })
    return tools


def _openai_realtime_provider_options(provider_options: dict[str, Any] | None) -> dict[str, Any]:
    if not provider_options:
        return {}
    return {
        key: value
        for key, value in provider_options.items()
        if key not in {"headers", "realtime_url", "realtime_query", "expires_after"}
    }


def _openai_realtime_audio_format(media_type: str | None, sample_rate_hz: int | None) -> dict[str, Any] | None:
    if media_type is None and sample_rate_hz is None:
        return None
    return drop_none({"type": media_type, "rate": sample_rate_hz})


def _openai_realtime_session_config(config: RealtimeSessionConfig, *, model_id: str | None = None) -> dict[str, Any]:
    audio = drop_none(
        {
            "input": drop_none(
                {
                    "format": _openai_realtime_audio_format(config.input_audio_media_type, config.input_sample_rate_hz),
                    "turn_detection": config.turn_detection,
                }
            ),
            "output": drop_none(
                {
                    "format": _openai_realtime_audio_format(config.output_audio_media_type, config.output_sample_rate_hz),
                    "voice": config.voice,
                }
            ),
        }
    )
    session: dict[str, Any] = {
        "type": "realtime",
        "model": model_id,
        "instructions": config.instructions,
        "output_modalities": ["audio"] if config.output_audio_media_type or config.voice else ["text"],
        "tools": _openai_realtime_tools(config),
        "tool_choice": _map_tool_choice(config.tool_choice, provider_name="openai") if config.tool_choice is not None else None,
        "audio": audio or None,
        **_openai_realtime_provider_options(config.provider_options),
    }
    payload = drop_none(session)
    if config.turn_detection == {"type": "none"}:
        payload.setdefault("audio", {}).setdefault("input", {})["turn_detection"] = None
    return payload


def _openai_realtime_session_payload(config: RealtimeSessionConfig) -> dict[str, Any]:
    return {"type": "session.update", "session": _openai_realtime_session_config(config)}


def _openai_realtime_build_audio(frame: AudioFrame, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    payloads = [{"type": "input_audio_buffer.append", "audio": encode_audio_frame(frame)}]
    if frame.is_final:
        payloads.append({"type": "input_audio_buffer.commit"})
        if config.auto_response:
            payloads.append({"type": "response.create"})
    return payloads


def _openai_realtime_build_text(text: str, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    payloads = [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        }
    ]
    if config.auto_response:
        payloads.append({"type": "response.create"})
    return payloads


def _openai_realtime_build_tool_result(result: ToolExecutionResult, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    payloads = [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": result.tool_call_id,
                "output": json.dumps(tool_result_payload(result)),
            },
        }
    ]
    if config.auto_response:
        payloads.append({"type": "response.create"})
    return payloads


def _openai_realtime_build_update(config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    return [_openai_realtime_session_payload(config)]


def _openai_realtime_parse_event(payload: dict[str, Any]) -> list[Any]:
    event_type = str(payload.get("type") or "")
    if event_type in {"response.text.delta", "response.output_text.delta"}:
        return [
            RealtimeTextDeltaEvent(
                text_delta=str(payload.get("delta") or ""),
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type in {"response.audio.delta", "response.output_audio.delta"}:
        delta = payload.get("delta")
        audio = base64.b64decode(delta) if isinstance(delta, str) and delta else b""
        return [
            RealtimeAudioOutputEvent(
                audio=audio,
                media_type=str(payload.get("media_type") or "audio/pcm"),
                sample_rate_hz=payload.get("sample_rate_hz"),
                channels=payload.get("channels"),
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type in {"conversation.item.input_audio_transcription.completed", "input_audio_buffer.transcription.completed"}:
        return [
            RealtimeTranscriptEvent(
                text=str(payload.get("transcript") or ""),
                role="user",
                is_final=True,
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type == "transcription.delta":
        return [
            RealtimeTranscriptEvent(
                text=str(payload.get("delta") or payload.get("text") or ""),
                role="user",
                is_final=False,
                provider_metadata=payload,
            )
        ]
    if event_type == "transcription.done":
        return [
            RealtimeTranscriptEvent(
                text=str(payload.get("text") or payload.get("transcript") or ""),
                role="user",
                is_final=True,
                provider_metadata=payload,
            )
        ]
    if event_type in {
        "response.audio_transcript.delta",
        "response.audio_transcription.delta",
        "response.output_audio_transcript.delta",
    }:
        return [
            RealtimeTranscriptEvent(
                text=str(payload.get("delta") or ""),
                role="assistant",
                is_final=False,
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type in {
        "response.audio_transcript.done",
        "response.audio_transcription.done",
        "response.output_audio_transcript.done",
        "response.output_text.done",
    }:
        text = payload.get("transcript")
        if text is None:
            text = payload.get("text")
        return [
            RealtimeTranscriptEvent(
                text=str(text or ""),
                role="assistant",
                is_final=True,
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type in {"response.output_item.done", "response.function_call_arguments.done"}:
        item = dict(payload.get("item") or {})
        if not item and payload.get("name"):
            item = payload
        if item.get("type") == "function_call" or item.get("name"):
            arguments = item.get("arguments") or "{}"
            return [
                RealtimeToolCallEvent(
                    tool_call=ToolCall(
                        id=item.get("call_id") or item.get("id", ""),
                        name=item.get("name", ""),
                        input=json.loads(arguments),
                    )
                )
            ]
    if event_type == "error":
        return [RealtimeErrorEvent(message="Realtime provider reported an error.")]
    if event_type in {"response.done", "response.completed", "response.incomplete", "response.failed"}:
        response = dict(payload.get("response") or {})
        if event_type in {"response.incomplete", "response.failed"} or response.get("status") in {
            "failed", "cancelled", "incomplete",
        }:
            return [RealtimeErrorEvent(message="Realtime response did not complete successfully.")]
        tool_only = any(
            isinstance(item, dict) and item.get("type") == "function_call"
            for item in response.get("output") or []
        )
        return [RealtimeResponseCompletedEvent(
            reason="tool-calls" if tool_only else event_type, provider_metadata=payload,
        )]
    if event_type == "session.closed":
        return [RealtimeSessionEndedEvent(reason=event_type, provider_metadata=payload)]
    return []


# Keep historical pickle paths and module identity.
for _moved in (
    _openai_realtime_url,
    _openai_realtime_headers,
    _openai_realtime_tools,
    _openai_realtime_provider_options,
    _openai_realtime_audio_format,
    _openai_realtime_session_config,
    _openai_realtime_session_payload,
    _openai_realtime_build_audio,
    _openai_realtime_build_text,
    _openai_realtime_build_tool_result,
    _openai_realtime_build_update,
    _openai_realtime_parse_event,
):
    _moved.__module__ = "zhivex_ai.providers.openai_compat"
del _moved
