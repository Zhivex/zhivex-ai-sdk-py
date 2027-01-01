"""Media clients for Azure OpenAI and Ollama, and shared `/audio/*` models."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

from .._http import Fetcher, ResponseLike
from ..errors import ParseError, UnsupportedFeatureError, ValidationError
from ..types import AudioInput, ImagesResult, ModelCapabilities, RetryOptions, SpeechOutput, TranscriptionOutput
from ._media import (
    AUDIO_MEDIA_TYPES, SPEECH_CAPABILITIES, TRANSCRIPTION_CAPABILITIES, MediaHTTP, audio_upload, base_media_type,
    form_value, json_object, options_dict, provider_failure, required_text,
)
from .base import ProviderAdapter
from .openai_compat import OpenAICompatibleImagesClient


def azure_images_client(
    *, api_key: str, base_url: str, fetch: Fetcher, auth_header: str, auth_prefix: str,
) -> "AzureImagesClient":
    async def preview(url: str, **kwargs: Any) -> ResponseLike:
        # Azure publishes the v1 image routes only in its preview API.
        return await fetch(f"{url}?api-version=preview", **kwargs)

    return AzureImagesClient(provider="azure-openai", api_key=api_key, base_url=base_url, fetch=preview,
                             auth_header=auth_header, auth_prefix=auth_prefix)


class AzureImagesClient(OpenAICompatibleImagesClient):
    """Azure `/openai/v1/images` client; `model` names the deployment."""

    def _validate_image_options(self, model: str | None, output_format: str | None, extra: dict[str, Any] | None) -> None:
        options = extra or {}
        if not options.get("model", model):
            raise ValidationError('Azure OpenAI images require the deployment name in "model".')
        if options.get("stream"):
            raise UnsupportedFeatureError("images() returns complete images; streaming is unsupported.")

    async def variation(self, **kwargs: Any) -> ImagesResult:  # type: ignore[override]
        raise UnsupportedFeatureError("Azure OpenAI image models have no variation API. Use edit() with a prompt.")


def content_type(response: ResponseLike) -> str:
    return next((base_media_type(value) for key, value in (response.headers or {}).items()
                 if key.lower() == "content-type"), "")


def transcript(provider: str, audio: AudioInput, payload: dict[str, Any]) -> TranscriptionOutput:
    if payload.get("error"):
        raise provider_failure(provider, "transcription", payload["error"])
    text = payload.get("text")
    if not isinstance(text, str):
        raise ParseError(f"{provider} returned no transcript.")
    return TranscriptionOutput(text=text, audio=audio, raw_response=payload)


def _fix_wav_sizes(audio: bytes) -> bytes:
    """Fill in the sizes that a streamed WAV header marks as unknown."""
    if len(audio) < 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        return audio
    offset = 12
    while offset + 8 <= len(audio):
        size = struct.unpack_from("<I", audio, offset + 4)[0]
        if audio[offset:offset + 4] == b"data":
            # Only placeholders near the 4 GiB limit; a merely short file stays as it is.
            if size < 0x7FFF0000:
                break
            fixed = bytearray(audio)
            struct.pack_into("<I", fixed, 4, len(audio) - 8)
            struct.pack_into("<I", fixed, offset + 4, len(audio) - offset - 8)
            return bytes(fixed)
        offset += 8 + size + (size & 1)
    return audio


@dataclass(slots=True)
class AudioSpeechModel:
    """Text to speech over `/audio/speech`."""

    provider: str
    model_id: str
    http: MediaHTTP = field(repr=False)
    default_format: str = "wav"
    capabilities: ModelCapabilities = field(default_factory=lambda: SPEECH_CAPABILITIES)

    def _format_options(self, audio_format: str) -> dict[str, Any]:
        return {"response_format": audio_format}

    def _body(self, input: str, voice: str | None, provider_options: dict[str, Any] | None) -> dict[str, Any]:
        body = options_dict(provider_options)
        if body.get("stream_format", "audio") != "audio":
            raise UnsupportedFeatureError("generate_speech() returns complete audio; SSE output is unsupported.")
        body.update(model=self.model_id, input=required_text(input, "input"))
        if voice:
            body["voice"] = voice
        return body

    async def _json_audio(self, payload: dict[str, Any], options: RetryOptions | None) -> tuple[bytes, str]:
        raise provider_failure(self.provider, "speech generation", payload.get("error") or payload)

    async def generate_speech(
        self, *, input: str, voice: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> SpeechOutput:
        body = self._body(input, voice, provider_options)
        response = await self.http.request("/audio/speech", json_body=body, options=options)
        served = content_type(response)
        raw: Any = None
        if served == "application/json":
            raw = await json_object(response, self.provider)
            audio, served = await self._json_audio(raw, options)
        else:
            audio = await response.read()
        if not audio:
            raise ParseError(f"{self.provider} returned no audio.")
        expected = AUDIO_MEDIA_TYPES.get(str(body.get("response_format") or self.default_format))
        media_type = served if served.startswith("audio/") else expected or "application/octet-stream"
        return SpeechOutput(audio=_fix_wav_sizes(audio), media_type=media_type, input=input, raw_response=raw)


@dataclass(slots=True)
class OllamaTranscriptionModel:
    provider: str
    model_id: str
    http: MediaHTTP = field(repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: TRANSCRIPTION_CAPABILITIES)

    async def transcribe(
        self, *, audio: AudioInput, prompt: str | None = None, language: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> TranscriptionOutput:
        fields = options_dict(provider_options)
        if fields.get("stream"):
            raise UnsupportedFeatureError("transcribe_audio() returns a complete transcript; streaming is unsupported.")
        fields.update({key: value for key, value in (("prompt", prompt), ("language", language)) if value})
        fields["model"] = self.model_id
        response = await self.http.request("/audio/transcriptions", options=options, body={
            "data": {key: form_value(value) for key, value in fields.items() if value is not None},
            "files": {"file": audio_upload(audio)},
        })
        if fields.get("response_format") == "text":
            text = await response.text()
            return TranscriptionOutput(text=text, audio=audio, raw_response=text)
        return transcript(self.provider, audio, await json_object(response, self.provider))


def install_ollama_media(native: ProviderAdapter) -> None:
    # Reuse the credentials the adapter resolved.
    model: Any = native.language_model("")
    http = MediaHTTP("ollama", model.base_url, model._headers(json_content=False), model.fetch)
    native.speech_model_factory = lambda model_id: AudioSpeechModel("ollama", model_id, http)
    native.transcription_model_factory = lambda model_id: OllamaTranscriptionModel("ollama", model_id, http)
