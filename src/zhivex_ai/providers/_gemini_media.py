"""Gemini live video frames and Interactions-backed video and music."""

from __future__ import annotations

import base64
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from ..errors import ParseError, UnsupportedFeatureError, ValidationError
from ..realtime import CallbackRealtimeSession
from ..types import GeneratedMedia, MediaResult, RetryOptions, VideoOperation
from ._media import (
    MediaHTTP, base_media_type, decode_base64, download, input_bytes, is_http_url, items, obj, options_dict, path_id,
    poll, provider_failure, required_text, split_data_url,
)

OPERATION_PREFIX = "interactions/"
_PENDING = {"in_progress", "queued", "pending"}
# `store` also exists on generateContent, so it does not select the route.
_MUSIC_OPTIONS = {"api_mode", "previous_interaction_id", "response_format"}
_VIDEO_FORMAT = {"aspect_ratio", "resolution", "duration", "delivery", "gcs_uri"}
_VEO_ALIASES = {"aspectRatio": "aspect_ratio", "durationSeconds": "duration", "storageUri": "gcs_uri"}
_FILE = re.compile(r"files/([A-Za-z0-9_-]+)")
_FILE_URI = re.compile(r"files/([A-Za-z0-9_-]+)(?::download)?")


class GeminiLiveSession(CallbackRealtimeSession):
    """Gemini or Vertex live session that also accepts video frames (Beta)."""

    _frame_types: tuple[str, ...] = ("image/jpeg", "image/png")

    def _frame(self, media_type: str, data: str) -> dict[str, Any]:
        return {"realtimeInput": {"video": {"mimeType": media_type, "data": data}}}

    async def send_image(self, data: bytes | bytearray | memoryview | str, *, media_type: str = "image/jpeg") -> None:
        """Send one video frame. Google accepts up to one frame per second."""
        if not self.capabilities.vision:
            raise UnsupportedFeatureError(f"{self.model_id} does not accept video input.")
        inline = split_data_url(data)
        kind = base_media_type(inline[0] if inline else media_type)
        if kind not in self._frame_types:
            raise UnsupportedFeatureError(f"{self.model_id} video frames must be {' or '.join(self._frame_types)}.")
        encoded = base64.b64encode(input_bytes(data, "image")).decode("ascii")
        await self._send_payloads([self._frame(kind, encoded)])


def _content(part: Any, map_part: Callable[[Any], dict[str, Any]], kinds: tuple[str, ...]) -> dict[str, Any]:
    if isinstance(part, dict):
        content = dict(part)
    elif not hasattr(part, "type"):
        raise ValidationError("Media input must be a message part or an Interactions content object.")
    else:
        mapped = map_part(part)
        if "text" in mapped:
            return {"type": "text", "text": mapped["text"]}
        source = obj(mapped.get("inlineData") or mapped.get("fileData"))
        mime = str(source.get("mimeType") or "")
        content = {"type": mime.split("/", 1)[0], "mime_type": mime}
        content.update({"data": source["data"]} if "data" in source else {"uri": source.get("fileUri")})
    if content.get("type") not in ("text", *kinds):
        raise UnsupportedFeatureError(f"This model accepts {' and '.join(('text', *kinds))} input only.")
    return content


def _input(prompt: str, parts: Any, map_part: Callable[[Any], dict[str, Any]],
           kinds: tuple[str, ...]) -> list[dict[str, Any]]:
    return [{"type": "text", "text": required_text(prompt, "prompt")},
            *(_content(part, map_part, kinds) for part in parts or ())]


def _output(payload: dict[str, Any]) -> list[dict[str, Any]]:
    steps = [obj(part) for step in map(obj, items(payload.get("steps"))) if step.get("type") == "model_output"
             for part in items(step.get("content"))]
    return steps or [obj(part) for part in items(payload.get("outputs"))]


def _media(provider: str, payload: dict[str, Any], kind: str, default: str) -> list[GeneratedMedia]:
    media = []
    for part in _output(payload):
        data, uri = part.get("data"), part.get("uri")
        if part.get("type") != kind or not (data or uri):
            continue
        mime = str(part.get("mime_type") or default)
        media.append(GeneratedMedia(
            provider, b64_data=data or None, url=uri or None,
            file_uri=uri if isinstance(uri, str) and uri.startswith(("gs://", "files/")) else None,
            media_type="audio/mpeg" if mime == "audio/mp3" else mime,
            metadata={**part, "interaction_id": payload.get("id")},
        ))
    return media


def _error(payload: dict[str, Any]) -> dict[str, Any]:
    errors = items(payload.get("errors"))
    status = str(payload.get("status") or "unknown")
    return obj(payload.get("error")) or obj(errors[0] if errors else None) or {
        "code": status, "message": f"Interaction ended with status {status} and no media.",
    }


def _reject_stream(body: dict[str, Any]) -> None:
    if body.get("stream"):
        raise UnsupportedFeatureError("Use interactions().create for streaming Interactions.")


def _operation(provider: str, payload: dict[str, Any]) -> VideoOperation:
    status = str(payload.get("status") or "").lower()
    media = _media(provider, payload, "video", "video/mp4")
    done = status not in _PENDING
    succeeded = done and status in ("completed", "") and bool(media)
    for item in media:
        if provider == "gemini" and item.url and (identifier := _file_id(item.url)):
            # A resource name keeps the API key on this API when downloaded.
            item.url = item.file_uri = f"files/{identifier}"
    interaction_id = payload.get("id")
    if not done and not interaction_id:
        raise ParseError(f"{provider} returned a pending interaction without an ID.")
    return VideoOperation(
        name=OPERATION_PREFIX + str(interaction_id) if interaction_id else "", done=done,
        response=dict(payload) if succeeded else None, error=_error(payload) if done and not succeeded else None,
        raw_response={**payload, "generated_media": media},
    )


async def generate_video(
    http: MediaHTTP, map_part: Callable[[Any], dict[str, Any]], *, prompt: str, model: str,
    config: dict[str, Any] | None, extra_body: dict[str, Any] | None, options: RetryOptions | None,
) -> VideoOperation:
    vertex = http.provider == "vertex"
    body = options_dict(extra_body, "extra_body")
    _reject_stream(body)
    settings = {_VEO_ALIASES.get(key, key): value for key, value in options_dict(config, "config").items()}
    unknown = settings.keys() - _VIDEO_FORMAT - {"task"}
    if unknown:
        raise UnsupportedFeatureError(f"{model} does not support config: {', '.join(sorted(unknown))}.")
    task = settings.pop("task", None)
    if task is not None:
        generation = options_dict(body.get("generation_config"), "generation_config")
        generation["video_config"] = {**options_dict(generation.get("video_config"), "video_config"), "task": task}
        body["generation_config"] = generation
    duration = settings.get("duration")
    if isinstance(duration, int) and not isinstance(duration, bool):
        settings["duration"] = f"{duration}s"
    if "gcs_uri" in settings:
        settings.setdefault("delivery", "uri")
    if settings:
        given = body.get("response_format")
        given = given[0] if isinstance(given, list) and len(given) == 1 else given
        merged = {**options_dict(given, "response_format"), **settings, "type": "video"}
        body["response_format"] = [merged] if vertex else merged
    extra = body.pop("input", None)
    if extra is not None and not isinstance(extra, (list, tuple)):
        raise ValidationError('extra_body["input"] must be a list of media parts.')
    text, *media = _input(prompt, extra, map_part, ("image", "video"))
    content = [*media, text]
    body.update(model=model.removeprefix("models/"), input=content if vertex or len(content) > 1 else prompt)
    return _operation(http.provider, await http.json("/interactions", body, options=options))


async def get_video(http: MediaHTTP, name: str, options: RetryOptions | None = None) -> VideoOperation:
    path = "/interactions/" + path_id(name.removeprefix(OPERATION_PREFIX))
    return _operation(http.provider, await http.json(path, method="GET", options=options))


def _file_id(uri: str) -> str | None:
    path = urlsplit(uri).path if is_http_url(uri) else uri
    match = _FILE_URI.fullmatch("/".join(path.split("/")[-2:]))
    return match[1] if match else None


def handles_download(uri: str) -> bool:
    return uri.startswith(OPERATION_PREFIX) or _FILE.fullmatch(uri) is not None


async def download_video(http: MediaHTTP, name: str, options: RetryOptions | None) -> bytes:
    if name.startswith(OPERATION_PREFIX):
        media = (await get_video(http, name, options)).raw_response["generated_media"]
        if not media:
            raise ValidationError(f'"{name}" has no video to download.')
        if media[0].b64_data:
            return decode_base64(media[0].b64_data, "Gemini video")
        name = media[0].url
    identifier = _file_id(name)
    if identifier is None:
        raise ValidationError("Expected a Gemini Files API URI.")
    timeout = options.timeout_ms if options and options.timeout_ms else 300_000
    state = await poll(lambda: http.json(f"/files/{identifier}", method="GET", options=options),
                       lambda current: current.get("state") != "PROCESSING",
                       label=f'Gemini file "{identifier}"', poll_interval_ms=5_000, timeout_ms=timeout)
    if state.get("state") == "FAILED":
        raise provider_failure(http.provider, "video processing", state.get("error") or state)
    response = await http.request(f"/files/{identifier}:download", method="GET", params={"alt": "media"},
                                  options=options)
    if 300 <= response.status_code < 400:
        location = {key.lower(): value for key, value in (response.headers or {}).items()}.get("location", "")
        if not location.startswith("https://"):
            raise ParseError("Gemini redirected the video download to an unsafe URL.")
        return await download(http, location, options)
    return await response.read()


def uses_music_interactions(provider_options: dict[str, Any] | None) -> bool:
    options = provider_options or {}
    mode = options.get("api_mode")
    if mode not in (None, "interactions"):
        raise ValidationError('generate_music accepts api_mode="interactions" only.')
    return bool(_MUSIC_OPTIONS.intersection(options))


async def generate_music(
    http: MediaHTTP, map_part: Callable[[Any], dict[str, Any]], *, prompt: str, model: str, parts: list[Any] | None,
    provider_options: dict[str, Any] | None, options: RetryOptions | None, lyria_4: bool,
) -> MediaResult:
    body = options_dict(provider_options)
    body.pop("api_mode", None)
    _reject_stream(body)
    if body.get("background"):
        raise UnsupportedFeatureError("Use interactions().create for background music generation.")
    if "previous_interaction_id" in body:
        required_text(body["previous_interaction_id"], "previous_interaction_id")
        if not lyria_4:
            raise UnsupportedFeatureError(f"{model} is single-turn; editing requires lyria-4 or later.")
    content = _input(prompt, parts, map_part, ("audio",) if lyria_4 else ("image",))
    if lyria_4 and sum(part["type"] == "audio" for part in content) > 1:
        raise ValidationError(f"{model} accepts one audio reference per call.")
    requested = obj(body.get("response_format")).get("mime_type")
    if isinstance(body.get("response_format"), dict):
        body["response_format"] = {"type": "audio", **body["response_format"]}
        if requested == "audio/mpeg":
            body["response_format"]["mime_type"] = "audio/mp3"
    body.update(model=model, input=content if len(content) > 1 else prompt)
    payload = await http.json("/interactions", body, options=options, headers={"Api-Revision": "2026-05-20"})
    media = _media(http.provider, payload, "audio", requested or "audio/mpeg")
    if not media:
        raise provider_failure(http.provider, "music generation", _error(payload))
    text = "".join(str(part.get("text") or "") for part in _output(payload) if part.get("type") == "text")
    return MediaResult(media=media, text=text or None, raw_response=payload)
