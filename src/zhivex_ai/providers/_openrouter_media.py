"""OpenRouter image, video, music, speech and transcription clients."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any

from .._http import Fetcher
from .._sse import decode_sse_json, parse_sse, truncated_stream_error
from ..errors import ParseError, UnsupportedFeatureError, ValidationError
from ..types import (
    AudioInput, EmbeddingPart, GeneratedMedia, ImagesResult, MediaResult, ModelCapabilities, RetryOptions, TranscriptionOutput, VideoOperation,
)
from ._gateway_media import AudioSpeechModel, content_type, transcript
from ._media import (
    TRANSCRIPTION_CAPABILITIES, MediaHTTP, audio_format, decode_base64, download, http_url, input_bytes, is_http_url,
    items, json_object, obj, options_dict, provider_failure, required_text,
)
from ._media_clients import JobVideosClient, JSONImagesClient
from .base import ProviderAdapter

_MAX_EVENT_BYTES = 64 * 1024 * 1024


class OpenRouterImagesClient(JSONImagesClient):
    generate_path = edit_path = "/images"
    supported = frozenset({"size", "quality", "background", "output_format", "user"})

    async def _edit(self, body: dict[str, Any], images: list[str]) -> ImagesResult:
        body["input_references"] = [{"type": "image_url", "image_url": {"url": image}} for image in images] + items(
            body.get("input_references"))
        return await self._run(self.edit_path, body)


class OpenRouterVideosClient(JobVideosClient):
    def _operation(self, payload: dict[str, Any]) -> VideoOperation:
        operation = super()._operation(payload)
        prefix = f"{self.http.base_url.rstrip('/')}{self.path}/"
        urls = [url for url in items(payload.get("unsigned_urls")) if is_http_url(url) and url.startswith(prefix)]
        if operation.response is not None and urls:
            operation.raw_response["generated_media"] = [
                GeneratedMedia("openrouter", url=url, media_type="video/mp4") for url in urls]
        return operation

    async def generate(
        self, *, prompt: str, model: str, config: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> VideoOperation:
        body = {**options_dict(extra_body, "extra_body"), **options_dict(config, "config")}
        # Upscaling and some image-driven models take no prompt.
        if prompt == "" and ("input_references" in body or "frame_images" in body):
            body.pop("prompt", None)
            body["model"] = required_text(model, "model")
            return self._operation(await self.http.json(self.path, body, options=options))
        return await super().generate(prompt=prompt, model=model, config=body, options=options)


@dataclass(slots=True)
class OpenRouterSpeechModel(AudioSpeechModel):
    default_format: str = "pcm"

    def _body(self, input: str, voice: str | None, provider_options: dict[str, Any] | None) -> dict[str, Any]:
        body = AudioSpeechModel._body(self, input, voice, provider_options)
        if body.get("separate_tracks"):
            raise UnsupportedFeatureError("generate_speech() returns one clip; track separation is unsupported.")
        if "audio" in body:
            raise ValidationError(
                'provider_options["audio"] applies to chat audio models. '
                f'For "{self.model_id}" use "response_format" and "voice".'
            )
        return body

    async def _json_audio(self, payload: dict[str, Any], options: RetryOptions | None) -> tuple[bytes, str]:
        media_type = str(payload.get("media_type") or "")
        if payload.get("audio"):
            return decode_base64(payload["audio"], "OpenRouter audio"), media_type
        if payload.get("url"):
            return await download(self.http, http_url(payload["url"]), options), media_type
        return await AudioSpeechModel._json_audio(self, payload, options)


@dataclass(slots=True)
class OpenRouterTranscriptionModel:
    provider: str
    model_id: str
    http: MediaHTTP = field(repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: TRANSCRIPTION_CAPABILITIES)

    async def transcribe(
        self, *, audio: AudioInput, prompt: str | None = None, language: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> TranscriptionOutput:
        body = options_dict(provider_options)
        source = {"data": base64.b64encode(input_bytes(audio.data)).decode(),
                  "format": audio_format(audio, body.pop("format", None))}
        body.update({key: value for key, value in (("prompt", prompt), ("language", language)) if value})
        body.update(model=self.model_id, input_audio=source)
        return transcript(self.provider, audio, await self.http.json("/audio/transcriptions", body, options=options))


@dataclass(slots=True)
class OpenRouterMediaClient:
    """Music over streamed Chat Completions audio output."""

    http: MediaHTTP = field(repr=False)

    async def generate_music(
        self, *, prompt: str, model: str = "google/lyria-4", parts: list[EmbeddingPart] | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> MediaResult:
        if parts:
            raise UnsupportedFeatureError("OpenRouter music generation accepts a text prompt only.")
        body = {**options_dict(provider_options), "model": required_text(model, "model"), "stream": True,
                "modalities": ["audio", "text"],
                "messages": [{"role": "user", "content": required_text(prompt, "prompt")}]}
        response = await self.http.request("/chat/completions", json_body=body, options=options)
        if content_type(response) == "application/json":
            payload = await json_object(response, "openrouter")
            raise provider_failure("openrouter", "music generation", payload.get("error") or payload)
        audio, text, summary, finished = bytearray(), [], {}, False
        async for event in parse_sse(response.iter_lines(), max_event_bytes=_MAX_EVENT_BYTES):
            if event.data == "[DONE]":
                finished = True
                break
            if not event.data:
                continue
            chunk = obj(decode_sse_json(event.data))
            choice = obj((items(chunk.get("choices")) or [None])[0])
            reason = choice.get("finish_reason")
            if chunk.get("error") or choice.get("error") or reason not in (None, "stop"):
                raise provider_failure("openrouter", "music generation",
                                       chunk.get("error") or choice.get("error") or {"finish_reason": reason})
            delta = obj(choice.get("delta"))
            sound = obj(delta.get("audio"))
            # Each delta is encoded on its own and may end in padding.
            if sound.get("data"):
                chunk_data = str(sound["data"])
                audio += decode_base64(chunk_data + "=" * (-len(chunk_data) % 4), "OpenRouter audio")
            text.append(str(delta.get("content") or sound.get("transcript") or ""))
            summary.update({key: chunk[key] for key in ("id", "model", "usage") if chunk.get(key)})
            finished = finished or reason == "stop"
        if not audio:
            raise ParseError("OpenRouter returned no music.")
        if not finished:
            raise truncated_stream_error("openrouter")
        media_type = "audio/wav" if audio[:4] == b"RIFF" else "audio/mpeg"
        return MediaResult(media=[GeneratedMedia("openrouter", data=bytes(audio), media_type=media_type)],
                           text="".join(text) or None, raw_response=summary)


def uses_chat_audio(model_id: str) -> bool:
    """Conversational audio and music models speak through Chat Completions."""
    return model_id.removeprefix("~").startswith(("openai/", "google/lyria")) or "/" not in model_id


def install_openrouter_media(native: ProviderAdapter, *, api_key: str, base_url: str, fetch: Fetcher) -> None:
    http = MediaHTTP("openrouter", base_url, {"authorization": f"Bearer {api_key}"}, fetch)
    chat_speech = native.speech_model_factory
    assert chat_speech is not None
    native.speech_model_factory = lambda model_id: (
        chat_speech(model_id) if uses_chat_audio(model_id) else OpenRouterSpeechModel("openrouter", model_id, http))
    native.transcription_model_factory = lambda model_id: OpenRouterTranscriptionModel("openrouter", model_id, http)
    native.images_client_factory = lambda: OpenRouterImagesClient(http)
    native.videos_client_factory = lambda: OpenRouterVideosClient(http)
    native.media_client_factory = lambda: OpenRouterMediaClient(http)
