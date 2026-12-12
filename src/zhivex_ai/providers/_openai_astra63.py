"""GPT-6.3 Astra media inputs and native Responses constraints."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from ..errors import UnsupportedFeatureError, ValidationError
from ..messages import validate_file_part
from ..types import FilePart

ASTRA_63 = "gpt-6.3-astra"
_AUDIO_TYPES = {"audio/wav", "audio/mpeg", "audio/mp4", "audio/webm", "audio/ogg", "audio/pcm"}


def astra_media_input(part: FilePart, role: str) -> dict[str, Any] | None:
    media_type = (part.media_type or "").strip().lower()
    if not media_type.startswith(("audio/", "video/")):
        return None
    validate_file_part(part)
    if role != "user":
        raise UnsupportedFeatureError("Astra audio and video inputs require a user message.")
    if media_type.startswith("video/"):
        if not part.file_id:
            raise UnsupportedFeatureError("Hosted video understanding requires an uploaded video file_id.")
        return {"type": "input_video_reference", "execution": "server", "file_id": part.file_id}

    item: dict[str, Any] = {"type": "input_audio"}
    if part.file_id:
        item["file_id"] = part.file_id
    else:
        if not part.data or media_type not in _AUDIO_TYPES:
            raise UnsupportedFeatureError("Use a supported inline audio format or an uploaded audio file_id.")
        prefix = f"data:{media_type};base64,"
        data = part.data.removeprefix(prefix)
        if not data or len(prefix) + len(data) > 50 * 1024 * 1024:
            raise ValidationError("Inline audio requires a non-empty data URL of at most 50 MiB.")
        try:
            base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error) as error:
            raise ValidationError("Inline audio requires base64 matching its media_type.") from error
        item["audio_url"] = prefix + data
    if media_type == "audio/pcm":
        rate = part.provider_metadata.get("sample_rate")
        if type(rate) is not int or not 8000 <= rate <= 48000:
            raise ValidationError("PCM audio requires provider_metadata.sample_rate from 8000 to 48000 Hz.")
        item["format"] = {"type": media_type, "sample_rate": rate}
    return item


def validate_astra_options(body: dict[str, Any], reasoning: dict[str, Any]) -> None:
    if body.get("service_tier") == "ultrafast" or reasoning.get("mode") == "pro":
        raise UnsupportedFeatureError("GPT-6.3 Astra does not support Ultrafast or Pro mode.")

    tools = [tool for tool in body.get("tools") or [] if isinstance(tool, dict)]
    experimental = reasoning.get("experimental")
    if isinstance(experimental, dict) and "persistent" in experimental:
        persistent = experimental["persistent"]
        if not isinstance(persistent, dict) or persistent.get("deadline") != "24h":
            raise ValidationError("Persistent reasoning requires a 24h deadline.")
        if reasoning.get("effort") is not None or not any(tool.get("type") == "clock" for tool in tools):
            raise ValidationError("Persistent reasoning requires the clock tool and no fixed effort.")

    inputs = body.get("input")
    if isinstance(inputs, list) and any(
        isinstance(part, dict) and part.get("type") == "input_video_reference" and part.get("execution") == "server"
        for message in inputs if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    ) and not any(tool.get("type") == "video_read" and tool.get("execution") == "server" for tool in tools):
        raise ValidationError("Uploaded videos require a video_read tool with execution='server'.")
