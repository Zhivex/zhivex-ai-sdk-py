"""OpenAI speech over the Realtime API, gpt-transcribe and custom voices."""

from __future__ import annotations

import asyncio
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .._http import DEFAULT_MAX_BUFFERED_RESPONSE_BYTES
from ..errors import ParseError, ProviderHTTPError, UnsupportedFeatureError, ValidationError
from ..realtime import RealtimeConnectionFactory
from ..types import (
    AudioInput, ModelCapabilities, RealtimeConnectOptions, RetryOptions, SpeechOutput, TranscriptionOutput,
)
from ._media import (
    SPEECH_CAPABILITIES, TRANSCRIPTION_CAPABILITIES, MediaHTTP, audio_upload, close_quietly, decode_base64,
    form_value, open_connection, path_id, pcm_to_wav, required_text, retrying, timeout_seconds, websocket_url,
)

# Translation and transcription-only Realtime models cannot synthesize speech.
_REALTIME_SPEECH = re.compile(r"gpt-(?:4o-)?(?:mini-)?realtime(?:-(?!translate|whisper|transcribe)[a-z0-9.-]+)?")
_GPT_TRANSCRIBE = re.compile(r"gpt-transcribe(?:-.*)?")
_READ_ALOUD = "Read the supplied text aloud exactly as written."
_PCM = {"type": "audio/pcm", "rate": 24000}
_FORMATS: dict[str, tuple[dict[str, Any], str]] = {
    "wav": (_PCM, "audio/wav"),
    "pcm": (_PCM, "audio/pcm"),
    "pcmu": ({"type": "audio/pcmu"}, "audio/pcmu"),
    "pcma": ({"type": "audio/pcma"}, "audio/pcma"),
}
_FORMAT_ALIASES = {"wave": "wav", "pcm16": "pcm", "ulaw": "pcmu", "alaw": "pcma"}
_UNAVAILABLE_VOICES = {"fable", "nova", "onyx"}
_SPEECH_OPTIONS = {
    "format", "response_format", "instructions", "speed", "voice", "reasoning", "max_output_tokens",
    "safety_identifier",
}


def is_realtime_speech_model(model_id: str) -> bool:
    return _REALTIME_SPEECH.fullmatch(model_id.strip().lower()) is not None


def is_gpt_transcribe(model_id: str) -> bool:
    return _GPT_TRANSCRIBE.fullmatch(model_id.strip().lower()) is not None


def openai_voice(voice: Any) -> str | dict[str, str] | None:
    """Encode custom voice IDs as the object OpenAI expects."""
    if voice is None:
        return None
    if isinstance(voice, dict) and set(voice) == {"id"}:
        return {"id": required_text(voice["id"], "voice.id")}
    name = required_text(voice, "voice")
    return {"id": name} if name.startswith("voice_") else name


def safety_headers(headers: dict[str, str], identifier: Any) -> dict[str, str]:
    if identifier is None:
        return dict(headers)
    value = required_text(identifier, "safety_identifier")
    if len(value) > 128 or any(character in value for character in "\r\n"):
        raise ValidationError("safety_identifier must be one line of at most 128 characters.")
    return {**headers, "OpenAI-Safety-Identifier": value}


def _event_error(provider: str, error: Any) -> ProviderHTTPError:
    detail = error if isinstance(error, dict) else {}
    kind = f"{detail.get('type') or ''} {detail.get('code') or ''}"
    status = 429 if "rate_limit" in kind else 500 if "server_error" in kind else 400
    return ProviderHTTPError(
        f"{provider} Realtime speech failed.", status, response_body=json.dumps(detail or {"message": str(error)}),
    )


@dataclass(slots=True)
class OpenAIRealtimeSpeechModel:
    """One-shot speech synthesis over a short-lived Realtime WebSocket."""

    provider: str
    model_id: str
    base_url: str
    headers: dict[str, str] = field(repr=False)
    realtime_url: str | None = None
    connection_factory: RealtimeConnectionFactory | None = field(default=None, repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: SPEECH_CAPABILITIES)

    def _format_options(self, audio_format: str) -> dict[str, Any]:
        return {"response_format": audio_format}

    async def generate_speech(
        self, *, input: str, voice: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> SpeechOutput:
        required_text(input, "input")
        extra = deepcopy(dict(provider_options or {}))
        unknown = sorted(set(extra) - _SPEECH_OPTIONS)
        if unknown:
            raise UnsupportedFeatureError(f"Realtime speech does not support provider options: {', '.join(unknown)}.")
        requested = str(extra.get("response_format") or extra.get("format") or "wav").lower()
        audio_format = _FORMAT_ALIASES.get(requested, requested)
        if audio_format not in _FORMATS:
            raise UnsupportedFeatureError(
                f'Realtime speech cannot produce "{requested}". Use wav, pcm, pcmu or pcma.'
            )
        wire_format, media_type = _FORMATS[audio_format]
        selected = openai_voice(extra.get("voice", voice))
        if isinstance(selected, str) and selected in _UNAVAILABLE_VOICES:
            raise ValidationError(f'The "{selected}" voice is not available on the Realtime API.')

        instructions = _READ_ALOUD
        if extra.get("instructions") is not None:
            instructions += "\nDelivery: " + required_text(extra["instructions"], "instructions")
        response: dict[str, Any] = {
            "output_modalities": ["audio"],
            "audio": {"output": {"format": dict(wire_format)}},
            "instructions": instructions,
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": input}]}],
        }
        for key in ("reasoning", "max_output_tokens"):
            if extra.get(key) is not None:
                response[key] = extra[key]

        # Speed and custom voices are configured on the session.
        session_output: dict[str, Any] = {}
        if selected is not None:
            session_output["voice"] = selected
        speed = extra.get("speed")
        if speed is not None:
            if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not 0.25 <= speed <= 1.5:
                raise ValidationError("Realtime speech speed must be between 0.25 and 1.5.")
            session_output["speed"] = speed
        events: list[dict[str, Any]] = []
        if session_output:
            events.append({"type": "session.update", "session": {"type": "realtime", "audio": {"output": session_output}}})
        events.append({"type": "response.create", "response": response})

        headers = safety_headers(self.headers, extra.get("safety_identifier"))
        url = self.realtime_url or websocket_url(self.base_url, "/realtime", {"model": self.model_id})
        limit = timeout_seconds(options)

        async def attempt() -> tuple[bytes, dict[str, Any]]:
            async with asyncio.timeout(limit):
                return await self._synthesize(url, headers, events, int(limit * 1000))

        audio, raw = await retrying(attempt, options)
        if not audio or (wire_format is _PCM and len(audio) % 2):
            raise ParseError("Realtime speech returned no complete audio.")
        if audio_format == "wav":
            audio = pcm_to_wav(audio)
        return SpeechOutput(audio=audio, media_type=media_type, input=input, raw_response=raw)

    async def _synthesize(
        self, url: str, headers: dict[str, str], events: list[dict[str, Any]], timeout_ms: int,
    ) -> tuple[bytes, dict[str, Any]]:
        connection = await open_connection(
            self.provider, self.connection_factory, url, headers, RealtimeConnectOptions(timeout_ms=timeout_ms),
        )
        audio = bytearray()
        transcript: list[str] = []
        try:
            for event in events:
                await connection.send_json(event)
            while True:
                try:
                    payload = await connection.recv_json()
                except (ConnectionError, EOFError) as error:
                    raise ParseError("Realtime connection closed before speech completed.") from error
                except Exception as error:
                    if type(error).__name__.startswith("ConnectionClosed"):
                        raise ParseError("Realtime connection closed before speech completed.") from error
                    raise
                if payload is None:
                    raise ParseError("Realtime connection closed before speech completed.")
                if not isinstance(payload, dict):
                    raise ParseError("Realtime speech received a non-object event.")
                kind = payload.get("type")
                if kind == "error":
                    raise _event_error(self.provider, payload.get("error"))
                if kind == "response.output_audio.delta":
                    audio.extend(decode_base64(payload.get("delta"), "Realtime audio"))
                    if len(audio) > DEFAULT_MAX_BUFFERED_RESPONSE_BYTES:
                        raise ParseError("Realtime speech exceeded the maximum audio size.")
                elif kind == "response.output_audio_transcript.done":
                    transcript.append(str(payload.get("transcript") or ""))
                elif kind == "response.done":
                    response = payload.get("response")
                    if not isinstance(response, dict):
                        raise ParseError("Realtime speech completed without a response.")
                    status = response.get("status")
                    details = response.get("status_details") or {}
                    if status == "failed" and isinstance(details, dict) and details.get("error"):
                        raise _event_error(self.provider, details["error"])
                    if status != "completed":
                        reason = details.get("reason") if isinstance(details, dict) else None
                        raise ParseError(
                            f'Realtime speech ended with status "{status}"' + (f" ({reason})." if reason else ".")
                        )
                    return bytes(audio), {**response, "transcript": "".join(transcript)}
        finally:
            await close_quietly(connection)


@dataclass(slots=True)
class OpenAITranscribeModel:
    """gpt-transcribe replaces `language` with the `languages[]` list."""

    provider: str
    model_id: str
    http: MediaHTTP = field(repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: TRANSCRIPTION_CAPABILITIES)

    async def transcribe(
        self, *, audio: AudioInput, prompt: str | None = None, language: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> TranscriptionOutput:
        extra = dict(provider_options or {})
        if extra.get("stream"):
            raise UnsupportedFeatureError("transcribe_audio returns a complete transcript; omit stream.")
        if extra.get("response_format", "json") != "json":
            raise UnsupportedFeatureError(f'{self.model_id} supports only the "json" response format.')
        if "model" in extra or "file" in extra:
            raise ValidationError("provider_options cannot override model or file.")
        single = extra.pop("language", None) or language
        languages = extra.pop("languages", None)
        if single and languages:
            raise ValidationError("Pass language or languages, not both.")
        if single:
            languages = [single]
        data: dict[str, Any] = {"model": self.model_id}
        if prompt:
            data["prompt"] = prompt
        if languages is not None:
            extra["languages"] = languages
        for key, value in extra.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                items = [form_value(item) for item in value]
                if key == "keywords" and any(re.search(r"[<>\r\n]", item) for item in items):
                    raise ValidationError("Transcription keywords cannot contain <, > or line breaks.")
                data[f"{key}[]"] = items
            else:
                data[key] = form_value(value)
        payload = await self.http.json(
            "/audio/transcriptions", body={"data": data, "files": {"file": audio_upload(audio)}}, options=options,
        )
        text = payload.get("text")
        if not isinstance(text, str):
            raise ParseError(f"{self.provider} returned no transcript.")
        return TranscriptionOutput(text=text, audio=audio, raw_response=payload)


_MAX_VOICE_SAMPLE = 10 * 1024 * 1024


def _voice_upload(audio: AudioInput) -> tuple[str, bytes, str]:
    upload = audio_upload(audio)
    if len(upload[1]) > _MAX_VOICE_SAMPLE:
        raise ValidationError("Voice recordings are limited to 10 MiB.")
    return upload


@dataclass(slots=True)
class OpenAIVoicesClient:
    """Beta OpenAI custom voices. Creation is never retried automatically."""

    http: MediaHTTP = field(repr=False)

    async def create_from_prompt(
        self, *, name: str, prompt: str, script_hint: str | None = None, model: str | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        """Create a voice from a description. These voices work only with GPT-Live."""
        body: dict[str, Any] = {
            "type": "prompt", "name": required_text(name, "name"), "prompt": required_text(prompt, "prompt"),
        }
        if script_hint is not None:
            if len(required_text(script_hint, "script_hint")) > 2000:
                raise ValidationError("script_hint is limited to 2000 characters.")
            body["script_hint"] = script_hint
        if model is not None:
            body["model"] = required_text(model, "model")
        return await self.http.json("/audio/voices", body, options=options)

    async def create_from_sample(
        self, *, name: str, audio_sample: AudioInput, consent: str, options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        """Create a voice from a recording and its consent ID (eligible customers)."""
        form = {
            "data": {"name": required_text(name, "name"), "consent": required_text(consent, "consent")},
            "files": {"audio_sample": _voice_upload(audio_sample)},
        }
        return await self.http.json("/audio/voices", body=form, options=options)

    async def delete(self, voice_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        return await self.http.json(f"/audio/voices/{path_id(voice_id)}", method="DELETE", options=options)

    async def create_consent(
        self, *, name: str, language: str, recording: AudioInput, options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        form = {
            "data": {"name": required_text(name, "name"), "language": required_text(language, "language")},
            "files": {"recording": _voice_upload(recording)},
        }
        return await self.http.json("/audio/voice_consents", body=form, options=options)

    async def list_consents(
        self, *, limit: int | None = None, after: str | None = None, options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        return await self.http.json(
            "/audio/voice_consents", method="GET", params={"limit": limit, "after": after}, options=options,
        )

    async def get_consent(self, consent_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        return await self.http.json(f"/audio/voice_consents/{path_id(consent_id)}", method="GET", options=options)

    async def rename_consent(
        self, consent_id: str, name: str, options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        return await self.http.json(
            f"/audio/voice_consents/{path_id(consent_id)}", {"name": required_text(name, "name")}, options=options,
        )

    async def delete_consent(self, consent_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        return await self.http.json(
            f"/audio/voice_consents/{path_id(consent_id)}", method="DELETE", options=options,
        )
