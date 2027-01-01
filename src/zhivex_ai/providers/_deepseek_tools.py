"""DeepSeek standalone Search, Fetch, OCR, ASR and TTS APIs."""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
from collections.abc import AsyncIterable, AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from .._http import Fetcher
from ..errors import ParseError, UnsupportedFeatureError, ValidationError
from ..realtime import RealtimeConnection, RealtimeConnectionFactory, WebSocketRealtimeConnection
from ..types import AudioInput, RealtimeConnectOptions, RetryOptions, SpeechOutput, TranscriptionOutput
from ._deepseek_responses import DeepSeekResponsesClient, DeepSeekResponsesLanguageModel
from ._media import (
    MediaHTTP, audio_upload, close_quietly, http_url, input_bytes, is_http_url, items, obj, open_connection,
    provider_failure, register_client, required_text, websocket_url,
)
from .base import ProviderAdapter


@dataclass(slots=True)
class DeepSeekSearchResult:
    type: str
    results: list[dict[str, Any]]
    raw_response: dict[str, Any] = field(repr=False)


@dataclass(slots=True)
class DeepSeekPage:
    title: str
    content: str


@dataclass(slots=True)
class DeepSeekOCRPage:
    index: int
    text: str
    finish_reason: str | None = None


@dataclass(slots=True)
class DeepSeekOCRResult:
    id: str
    purpose: str
    pages: list[DeepSeekOCRPage]
    raw_response: dict[str, Any] = field(repr=False)

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


def _compact(**values: Any) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


async def _chunks(source: AsyncIterable[str] | Iterable[str]) -> AsyncIterator[str]:
    if isinstance(source, str):
        yield source
    elif isinstance(source, AsyncIterable):
        async for chunk in source:
            yield chunk
    else:
        for chunk in source:
            yield chunk


async def _receive(connection: RealtimeConnection) -> bytes | dict[str, Any]:
    custom = getattr(connection, "recv", None)
    if callable(custom):
        message = await custom()
    elif isinstance(connection, WebSocketRealtimeConnection):
        message = await connection._websocket.recv()
    else:
        raise UnsupportedFeatureError("Streaming DeepSeek speech needs a realtime connection with recv().")
    if isinstance(message, (bytes, bytearray)):
        return bytes(message)
    try:
        payload = json.loads(message) if isinstance(message, str) else message
    except ValueError:
        raise ParseError("deepseek sent an invalid speech event.") from None
    if not isinstance(payload, dict):
        raise ParseError("deepseek sent a non-object speech event.")
    return payload


@dataclass(slots=True)
class DeepSeekToolsClient:
    """Beta client for the `/v1/tools` APIs, which take no model ID."""

    http: MediaHTTP = field(repr=False)
    connection_factory: RealtimeConnectionFactory | None = field(default=None, repr=False)

    async def _call(self, name: str, json_body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        payload = await self.http.json(f"/v1/tools/{name}", json_body, **kwargs)
        if payload.get("error"):
            raise provider_failure("deepseek", name, payload["error"])
        return payload

    async def search(
        self, query: str | None = None, *, type: Literal["text", "text_to_image", "image_to_image"] | None = None,
        image: bytes | bytearray | memoryview | str | None = None, region: dict[str, float] | None = None,
        count: int | None = None, original_question: str | None = None, localization: str | None = None,
        need_content: bool | None = None, options: RetryOptions | None = None,
    ) -> DeepSeekSearchResult:
        """Search the web. `image` is bytes, base64 or an HTTP(S) URL."""
        kind = type or ("text" if image is None else "image_to_image")
        if kind not in {"text", "text_to_image", "image_to_image"}:
            raise ValidationError(f'Unknown DeepSeek search type "{kind}".')
        if (kind == "image_to_image") != (image is not None):
            raise ValidationError('"image" is required for, and only valid with, image_to_image search.')
        if count is not None and not 1 <= count <= 50:
            raise ValidationError('"count" must be between 1 and 50.')
        source: dict[str, Any] | None = None
        if image is not None:
            source = ({"url": http_url(image, "image")} if is_http_url(image)
                      else {"base64": base64.b64encode(input_bytes(image, "image")).decode()})
            source.update(_compact(region=region))
        elif region is not None:
            raise ValidationError('"region" requires an image.')
        if image is None or query is not None:
            required_text(query, "query")
        payload = await self._call("search", _compact(
            type=kind, query=query, image=source, count=count, ori_question=original_question,
            localization=localization, need_content=need_content), options=options)
        if not isinstance(payload.get("results"), list):
            raise ParseError("deepseek returned no search results list.")
        return DeepSeekSearchResult(str(payload.get("type") or kind), [obj(item) for item in payload["results"]],
                                    payload)

    async def fetch(self, url: str, options: RetryOptions | None = None) -> DeepSeekPage:
        payload = await self._call("fetch", {"url": http_url(url)}, options=options)
        if not isinstance(payload.get("content"), str):
            raise ParseError("deepseek returned no page content.")
        return DeepSeekPage(str(payload.get("title") or ""), payload["content"])

    async def ocr(
        self, data: bytes | bytearray | memoryview | str, *, filename: str,
        purpose: Literal["text_recognition", "rich_layout_recognition"] = "text_recognition",
        options: RetryOptions | None = None,
    ) -> DeepSeekOCRResult:
        if purpose not in {"text_recognition", "rich_layout_recognition"}:
            raise ValidationError(f'Unknown DeepSeek OCR purpose "{purpose}".')
        media_type = mimetypes.guess_type(required_text(filename, "filename"))[0] or "application/octet-stream"
        payload = await self._call("ocr", options=options, body={
            "data": {"purpose": purpose}, "files": {"file": (filename, input_bytes(data, "file"), media_type)}})
        if not isinstance(payload.get("pages"), list):
            raise ParseError("deepseek returned no OCR pages.")
        pages = [DeepSeekOCRPage(int(page.get("index", index)), str(page.get("text") or ""), page.get("finish_reason"))
                 for index, page in enumerate(map(obj, items(payload["pages"])))]
        return DeepSeekOCRResult(str(payload.get("id") or ""), str(payload.get("purpose") or purpose), pages, payload)

    async def transcribe(self, audio: AudioInput, options: RetryOptions | None = None) -> TranscriptionOutput:
        """Transcribe up to 120 seconds of 16-bit WAV or Ogg Opus."""
        upload = audio_upload(audio)
        if len(upload[1]) > 8 * 1024 * 1024:
            raise ValidationError("DeepSeek transcription accepts at most 8 MiB of audio.")
        payload = await self._call("asr", options=options, body={"files": {"file": upload}})
        if not isinstance(payload.get("text"), str):
            raise ParseError("deepseek returned no transcript.")
        return TranscriptionOutput(text=payload["text"], audio=audio, raw_response=payload)

    async def generate_speech(
        self, input: str, *, voice: str | None = None, format: Literal["wav", "pcm"] = "wav",
        filter_markdown: bool | None = None, options: RetryOptions | None = None,
    ) -> SpeechOutput:
        if format not in {"wav", "pcm"}:
            raise UnsupportedFeatureError('DeepSeek speech format must be "wav" or "pcm".')
        response = await self.http.request("/v1/tools/tts", options=options, json_body=_compact(
            text=required_text(input, "input"), voice_id=voice, format=format, filter_markdown=filter_markdown))
        audio = await response.read()
        if not audio:
            raise ParseError("deepseek returned no audio.")
        return SpeechOutput(audio=audio, media_type=f"audio/{format}", input=input)

    async def stream_speech(
        self, text: AsyncIterable[str] | Iterable[str], *, voice: str | None = None,
        format: Literal["pcm", "opus"] = "pcm", filter_markdown: bool | None = None,
        options: RealtimeConnectOptions | None = None,
    ) -> AsyncIterator[bytes]:
        """Synthesize text as it arrives. `opus` yields packets without a container."""
        if format not in {"pcm", "opus"}:
            raise UnsupportedFeatureError('DeepSeek streaming speech format must be "pcm" or "opus".')
        url = websocket_url(self.http.base_url, "/v1/tools/tts", _compact(
            voice_id=voice, format=format,
            filter_markdown=None if filter_markdown is None else json.dumps(filter_markdown)))
        connection = await open_connection("deepseek", self.connection_factory, url, dict(self.http.headers), options)

        async def feed() -> None:
            async for chunk in _chunks(text):
                if chunk:
                    await connection.send_json({"event": "text", "text": chunk})
            await connection.send_json({"event": "finish_text"})

        feeder = asyncio.create_task(feed())
        try:
            while True:
                receiving = asyncio.ensure_future(_receive(connection))
                try:
                    if not feeder.done():
                        await asyncio.wait({receiving, feeder}, return_when=asyncio.FIRST_COMPLETED)
                    if feeder.done() and feeder.exception() is not None:
                        feeder.result()
                    message = await receiving
                finally:
                    receiving.cancel()
                    await asyncio.gather(receiving, return_exceptions=True)
                if isinstance(message, bytes):
                    yield message
                elif message.get("event") == "finish":
                    if message.get("code") != "success":
                        raise provider_failure("deepseek", "tts", message)
                    return
        finally:
            feeder.cancel()
            await asyncio.gather(feeder, return_exceptions=True)
            await close_quietly(connection)


def install_deepseek_tools(
    native: ProviderAdapter, *, api_key: str, base_url: str, fetch: Fetcher, api_mode: str,
    connection_factory: RealtimeConnectionFactory | None,
) -> None:
    if api_mode not in {"chat", "responses"}:
        raise ValidationError('DeepSeek api_mode must be "chat" or "responses".')
    root = base_url.removesuffix("/beta")
    if api_mode == "responses":
        chat = native.language_model_factory
        native.language_model_factory = lambda model_id: DeepSeekResponsesLanguageModel.wrap(chat(model_id))
    native.responses_client_factory = lambda: DeepSeekResponsesClient(
        provider="deepseek", model_id="", api_key=api_key, base_url=root, fetch=fetch)
    http = MediaHTTP("deepseek", root.removesuffix("/v1"), {"authorization": f"Bearer {api_key}"}, fetch)
    register_client(native, "deepseek.tools", lambda: DeepSeekToolsClient(http, connection_factory))
