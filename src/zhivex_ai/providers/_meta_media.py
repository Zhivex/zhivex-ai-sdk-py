"""Meta Model API image, video, segmentation and transcription clients."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .._http import Fetcher
from ..errors import ParseError, UnsupportedFeatureError, ValidationError
from ..realtime import RealtimeConnectionFactory
from ..types import AudioInput, ModelCapabilities, RealtimeModel, RetryOptions, TranscriptionOutput
from ._media import (
    TRANSCRIPTION_CAPABILITIES, MediaHTTP, audio_format, audio_upload, data_url, image_urls, items, obj,
    options_dict, provider_failure, register_client, reject_options, required_text, websocket_url,
)
from ._media_clients import JobVideosClient, JSONImagesClient
from ._meta_realtime import MetaRealtimeModel
from .base import ProviderAdapter

_LANGUAGES = dict(pair.split(":") for pair in (
    "ar:Arabic bn:Bengali nl:Dutch en:English fr:French de:German he:Hebrew hi:Hindi id:Indonesian it:Italian "
    "ja:Japanese kn:Kannada ko:Korean ms:Malay zh:Mandarin_Chinese mr:Marathi pl:Polish pt:Portuguese es:Spanish "
    "tl:Tagalog fil:Tagalog ta:Tamil te:Telugu th:Thai tr:Turkish vi:Vietnamese"
).split())


class MetaImagesClient(JSONImagesClient):
    default_model = "muse-image-2.0"
    supported = frozenset({"size", "output_format", "moderation", "user"})
    default_format = "webp"


@dataclass(slots=True)
class MetaTranscriptionModel:
    provider: str
    model_id: str
    http: MediaHTTP = field(repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: TRANSCRIPTION_CAPABILITIES)

    async def transcribe(
        self, *, audio: AudioInput, prompt: str | None = None, language: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> TranscriptionOutput:
        reject_options(f'{self.model_id} (use provider_options["keywords"])', prompt=prompt)
        request = options_dict(provider_options)
        session_id = request.pop("sessionId", None)
        if "audioEncoding" not in request:
            encoding = {"wav": "WAV", "ogg": "OGG_OPUS", "opus": "OGG_OPUS"}.get(audio_format(audio))
            if encoding is None:
                raise UnsupportedFeatureError(f"{self.model_id} accepts mono 16 or 24 kHz WAV and Ogg Opus.")
            request["audioEncoding"] = encoding
        if language:
            name = _LANGUAGES.get(language.lower().replace("_", "-").split("-")[0], language)
            request.setdefault("languageBias", [name.replace("_", " ")])
        request["model"] = self.model_id
        payload = await self.http.json("/asr/transcribe", params={"sessionId": session_id}, options=options,
                                       headers={"accept": "application/json"}, body={"files": {
                                           "request": (None, json.dumps(request), "application/json"),
                                           "audio": audio_upload(audio),
                                       }})
        text = payload.get("transcript")
        if not isinstance(text, str):
            raise ParseError("Meta returned no transcript.")
        return TranscriptionOutput(text=text, audio=audio, raw_response=payload)


@dataclass(slots=True)
class MetaSegment:
    """One segmented object. Box corners are inclusive source pixels."""

    frame: int
    object_id: int
    box: tuple[int, int, int, int]
    frame_size: tuple[int, int]
    mask_size: tuple[int, int]
    mask_encoding: str
    mask_payload: str
    confidence: float | None = None


@dataclass(slots=True)
class MetaSegmentation:
    segments: list[MetaSegment]
    text: str
    raw_response: dict[str, Any] = field(repr=False)


_FRAME = re.compile(r"<(\d+)f>")
_RECORD = re.compile(r"(\d+)<\|box;([^|]*)\|><\|mask;(.*?)data=(\d+),(\d+),([~!])(.*?)\|>", re.S)


def parse_segmentation(text: str) -> list[MetaSegment]:
    segments = []
    parts = _FRAME.split(text)
    if parts[0].strip():
        raise ParseError("Unrecognized Meta segmentation output.")
    for frame, body in zip(parts[1::2], parts[2::2], strict=False):
        if _RECORD.sub("", body).strip(" ,\r\n"):
            raise ParseError("Unrecognized Meta segmentation record.")
        for object_id, box, _, rows, columns, marker, payload in _RECORD.findall(body):
            values = dict(pair.split("=", 1) for pair in box.split(";") if "=" in pair)
            try:
                segments.append(MetaSegment(
                    frame=int(frame), object_id=int(object_id),
                    box=(int(values["x1"]), int(values["y1"]), int(values["x2"]), int(values["y2"])),
                    frame_size=(int(values["w"]), int(values["h"])), mask_size=(int(columns), int(rows)),
                    mask_encoding="lossless" if marker == "~" else "one_bit", mask_payload=payload,
                    confidence=float(values["c"]) if "c" in values else None,
                ))
            except (KeyError, ValueError):
                raise ParseError("Invalid Meta segmentation box.") from None
    return segments


@dataclass(slots=True)
class MetaSegmentationClient:
    """Beta Segment Anything client. Masks stay encoded for `meta-sam-parser`."""

    http: MediaHTTP = field(repr=False)

    async def segment(
        self, prompt: str, *, image: Any = None, video: Any = None, video_file_id: str | None = None,
        video_media_type: str = "video/mp4", model: str = "sam-3.1", include_confidence: bool = False,
        mask_encoding: str | None = None, propagation_direction: str | None = None,
        options: RetryOptions | None = None,
    ) -> MetaSegmentation:
        if sum(value is not None for value in (image, video, video_file_id)) != 1:
            raise ValidationError("Pass exactly one of image, video or video_file_id.")
        if image is not None:
            media = {"type": "input_image", "image_url": image_urls(image)[0]}
        elif video is not None:
            media = {"type": "input_video", "video_url": data_url(video, video_media_type, "video")}
        else:
            media = {"type": "input_video", "file_id": required_text(video_file_id, "video_file_id")}
        body: dict[str, Any] = {
            "model": required_text(model, "model"), "store": False,
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": required_text(prompt, "prompt")}, media]}],
        }
        metadata = {key: value for key, value in (
            ("include_confidence", "true" if include_confidence else None), ("mask_encoding", mask_encoding),
            ("propagation_direction", propagation_direction)) if value is not None}
        if metadata:
            body["metadata"] = metadata
        payload = await self.http.json("/responses", body, options=options)
        if payload.get("error") or payload.get("status", "completed") != "completed":
            raise provider_failure("meta", "segmentation", payload.get("error") or {"status": payload.get("status")})
        text = "".join(
            str(obj(part).get("text") or "") for item in items(payload.get("output"))
            for part in items(obj(item).get("content")) if obj(part).get("type") == "output_text"
        )
        return MetaSegmentation(parse_segmentation(text), text, payload)


def install_meta_media(
    native: ProviderAdapter, *, api_key: str, base_url: str, fetch: Fetcher,
    connection_factory: RealtimeConnectionFactory | None,
) -> None:
    http = MediaHTTP("meta", base_url, {"authorization": f"Bearer {api_key}"}, fetch)

    def realtime_model(model_id: str) -> RealtimeModel:
        route = "/asr/realtime" if "transcribe" in model_id else "/voice/realtime"
        return MetaRealtimeModel(model_id, websocket_url(base_url, route), api_key, connection_factory)

    native.images_client_factory = lambda: MetaImagesClient(http)
    native.videos_client_factory = lambda: JobVideosClient(http)
    native.transcription_model_factory = lambda model_id: MetaTranscriptionModel("meta", model_id, http)
    native.realtime_model_factory = realtime_model
    register_client(native, "meta.segmentation", lambda: MetaSegmentationClient(http))
