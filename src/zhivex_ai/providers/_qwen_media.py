"""DashScope HTTP APIs for Qwen Audio, Qwen-Image and Wan video."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ..errors import ParseError, UnsupportedFeatureError, ValidationError
from ..types import (
    AudioInput, GeneratedMedia, ImagesResult, ModelCapabilities, ProviderImage, RetryOptions, SpeechOutput,
    TranscriptionOutput, VideoOperation,
)
from ._media import (
    AUDIO_MEDIA_TYPES, SPEECH_CAPABILITIES, TRANSCRIPTION_CAPABILITIES, MediaHTTP, audio_format, data_url,
    decode_base64, download, http_url, image_urls, is_http_url, items, obj, options_dict, path_id, poll,
    provider_failure, reject_options, required_text, split_data_url, timeout_seconds,
)
from ._qwen_rerank import qwen_rerank_base_url

_AUDIO_MODEL = re.compile(r"qwen-audio-(\d+)(?:\.(\d+))?-(.+)")
_GENERATION = "/services/aigc/multimodal-generation/generation"
_ASYNC = {"X-DashScope-Async": "enable"}
_NO_STREAM = {"X-DashScope-SSE": "disable"}
_RUNNING = {"PENDING", "RUNNING"}
_DEFAULT_VOICES = {
    "qwen-audio-4-tts": "longanhuan_v4",
    "qwen-audio-3.1-tts-plus": "longanhuan_v3.1",
    "qwen-audio-3.1-tts-flash": "longanhuan_v3.1",
    "qwen-audio-3.0-tts-plus": "longanlingxin",
    "qwen-audio-3.0-tts-flash": "longanfengyue",
}


def qwen_audio_family(model_id: str) -> str | None:
    """Classify Qwen Audio 3 and later IDs by the API that serves them."""
    match = _AUDIO_MODEL.fullmatch(model_id.strip().lower())
    if not match or int(match[1]) < 3:
        return None
    kind = match[3]
    if kind.startswith("tts"):
        return "audio-generation" if kind.endswith("-next") else "tts"
    if kind.startswith("asr"):
        if "filetrans" in kind:
            return "filetrans"
        return "streaming" if kind.endswith(("-streaming", "-message")) else "asr"
    for family in ("understanding", "realtime", "live"):
        if kind.startswith(family):
            return family
    return None


def qwen_media_origin(base_url: str, region: str, workspace_id: str | None) -> str:
    parsed = urlsplit(base_url)
    if parsed.scheme == "https":
        return qwen_rerank_base_url(base_url, region, workspace_id)
    path = parsed.path.rstrip("/")
    for suffix in ("/compatible-mode/v1", "/api/v1"):
        path = path.removesuffix(suffix)
    return urlunsplit(parsed._replace(path=path)).rstrip("/")


def _context(prompt: str | None, extra: dict[str, Any]) -> list[Any]:
    context = extra.pop("context", None)
    if context is not None and not isinstance(context, list):
        raise ValidationError('"context" must be a list of messages.')
    messages = list(context or [])
    if prompt:
        messages.append({"role": "user", "content": [{"type": "input_text", "text": prompt}]})
    return messages


def asr_parameters(prompt: str | None, language: str | None, options: Any) -> tuple[list[Any], dict[str, Any]]:
    parameters = options_dict(options)
    context = _context(prompt, parameters)
    if language:
        parameters.setdefault("language_hints", [language])
    return context, parameters


@dataclass(slots=True)
class QwenTask:
    """An asynchronous DashScope task."""

    id: str
    status: str
    output: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.status not in _RUNNING

    @property
    def error(self) -> dict[str, Any] | None:
        if not self.done or self.status == "SUCCEEDED":
            return None
        return {"code": self.output.get("code") or self.status,
                "message": self.output.get("message") or f"Task ended with status {self.status}."}


@dataclass(slots=True)
class QwenTasksClient:
    """Beta access to asynchronous Qwen media tasks and their result files."""

    http: MediaHTTP = field(repr=False)
    secure_url: Callable[[str], str] = field(repr=False)

    async def _call(self, path: str, body: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        payload = await self.http.json(path, body, **kwargs)
        if payload.get("code"):
            raise provider_failure("qwen", "request", payload)
        return payload

    @staticmethod
    def _task(payload: dict[str, Any]) -> QwenTask:
        output = obj(payload.get("output"))
        task_id, status = output.get("task_id"), output.get("task_status")
        if not isinstance(task_id, str) or not task_id or not isinstance(status, str):
            raise ParseError("Qwen returned a task without an ID or status.")
        return QwenTask(task_id, status, output, payload)

    async def _submit(self, path: str, body: dict[str, Any], options: RetryOptions | None) -> QwenTask:
        return self._task(await self._call(path, body, headers=_ASYNC, options=options))

    async def get(self, task_id: str, options: RetryOptions | None = None) -> QwenTask:
        return self._task(await self._call(f"/tasks/{path_id(task_id)}", method="GET", options=options))

    async def wait(
        self, task_id: str, *, poll_interval_ms: int = 3000, timeout_ms: int | None = None,
    ) -> QwenTask:
        """Poll until the task ends. A timeout leaves the task running upstream."""
        return await poll(lambda: self.get(task_id), lambda task: task.done, label=f'Qwen task "{task_id}"',
                          poll_interval_ms=poll_interval_ms, timeout_ms=timeout_ms)

    async def cancel(self, task_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        """Cancel a PENDING task."""
        response = await self.http.request(f"/tasks/{path_id(task_id)}/cancel", options=options)
        text = (await response.text()).strip()
        try:
            payload = json.loads(text)
        except ValueError:
            payload = text
        return payload if isinstance(payload, dict) else {"request_id": str(payload)}

    async def download(self, url: str, options: RetryOptions | None = None) -> bytes:
        return await download(self.http, self.secure_url(required_text(url, "url")), options)

    async def submit_transcription(
        self, file_url: str, *, model: str = "qwen-audio-3.1-asr-flash-filetrans", prompt: str | None = None,
        language: str | None = None, provider_options: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> QwenTask:
        context, parameters = asr_parameters(prompt, language, provider_options)
        body: dict[str, Any] = {"file_urls": [http_url(file_url, "file_url")]}
        if context:
            body["context"] = context
        return await self._submit(
            "/services/audio/asr/transcription",
            {"model": required_text(model, "model"), "input": body, "parameters": parameters}, options,
        )

    async def transcript(self, task: QwenTask, options: RetryOptions | None = None) -> TranscriptionOutput:
        """Download the transcript of a finished file transcription task."""
        if not task.done:
            raise ValidationError("The transcription task is still running.")
        if task.error:
            raise provider_failure("qwen", "transcription", task.error)
        results = [obj(result) for result in items(task.output.get("results"))]
        if not results:
            raise ParseError("Qwen returned no transcription results.")
        documents: list[Any] = []
        texts: list[str] = []
        for result in results:
            if result.get("subtask_status") != "SUCCEEDED":
                raise provider_failure("qwen", "transcription", result)
            try:
                document = json.loads(await self.download(result.get("transcription_url") or "", options))
            except ValueError:
                raise ParseError("Qwen returned an invalid transcript file.") from None
            documents.append(document)
            texts.extend(str(obj(entry).get("text") or "") for entry in items(obj(document).get("transcripts")))
        return TranscriptionOutput(
            text="\n".join(texts), raw_response={**task.raw_response, "transcriptions": documents},
        )

    async def submit_image(
        self, *, prompt: str, model: str = "qwen-image-3.5", images: list[Any] | None = None,
        size: str | None = None, background: str | None = None, parameters: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> QwenTask:
        body = _image_body(prompt, model, image_urls(images) if images else [], size, background, parameters)
        if body["parameters"].get("response_format", "url") != "url":
            raise ValidationError("Asynchronous Qwen image tasks only return URLs.")
        return await self._submit("/services/aigc/image-generation/generation", body, options)

    def images(self, task: QwenTask) -> ImagesResult:
        if not task.done:
            raise ValidationError("The image task is still running.")
        if task.error:
            raise provider_failure("qwen", "image generation", task.error)
        return _images(task.raw_response)


@dataclass(slots=True)
class QwenAudioSpeechModel:
    provider: str
    model_id: str
    tasks: QwenTasksClient = field(repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: SPEECH_CAPABILITIES)

    def _format_options(self, audio_format: str) -> dict[str, Any]:
        return {"format": audio_format}

    async def generate_speech(
        self, *, input: str, voice: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> SpeechOutput:
        body = options_dict(provider_options)
        generative = qwen_audio_family(self.model_id) == "audio-generation"
        audio_format = str(body.setdefault("format", "wav")).lower()
        allowed = ("wav", "mp3", "pcm") if generative else ("wav", "mp3", "pcm", "opus")
        if audio_format not in allowed:
            raise UnsupportedFeatureError(f'{self.model_id} cannot produce "{audio_format}". Use {", ".join(allowed)}.')
        body["format"] = audio_format
        if generative:
            reject_options(self.model_id, voice=voice or body.get("voice"))
            body["text_prompt"] = required_text(input, "input")
        else:
            selected = voice or body.get("voice") or _DEFAULT_VOICES.get(self.model_id)
            if not selected:
                raise ValidationError(f'{self.model_id} requires a "voice".')
            body.update(text=required_text(input, "input"), voice=selected)
        payload = await self.tasks._call(
            "/services/audio/tts/SpeechSynthesizer", {"model": self.model_id, "input": body}, options=options,
        )
        audio = obj(obj(payload.get("output")).get("audio"))
        if audio.get("url"):
            data = await self.tasks.download(audio["url"], options)
        elif audio.get("data"):
            data = decode_base64(audio["data"], "Qwen audio")
        else:
            raise ParseError("Qwen returned no audio.")
        return SpeechOutput(audio=data, media_type=AUDIO_MEDIA_TYPES[audio_format], input=input, raw_response=payload)


def _transcript_text(payload: dict[str, Any]) -> str:
    output = obj(payload.get("output"))
    # Audio 4 reports the transcript at the root; 3.x nests it in `output`.
    for source in (payload, output):
        if isinstance(source.get("text"), str):
            return source["text"]
        if items(source.get("sentences")):
            return "".join(str(obj(sentence).get("text") or "") for sentence in source["sentences"])
    choices = items(output.get("choices"))
    if choices:
        content = obj(obj(choices[0]).get("message")).get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(str(obj(part).get("text") or "") for part in content)
    raise ParseError("Qwen returned no transcript.")


@dataclass(slots=True)
class QwenAudioTranscriptionModel:
    provider: str
    model_id: str
    tasks: QwenTasksClient = field(repr=False)
    capabilities: ModelCapabilities = field(default_factory=lambda: TRANSCRIPTION_CAPABILITIES)

    async def transcribe(
        self, *, audio: AudioInput, prompt: str | None = None, language: str | None = None,
        provider_options: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> TranscriptionOutput:
        family = qwen_audio_family(self.model_id)
        if family == "filetrans":
            if not is_http_url(audio.data):
                raise ValidationError(f"{self.model_id} requires a public HTTP(S) URL in audio.data.")
            extra = options_dict(provider_options)
            interval = extra.pop("poll_interval_ms", 3000)
            task = await self.tasks.submit_transcription(
                str(audio.data), model=self.model_id, prompt=prompt, language=language,
                provider_options=extra, options=options,
            )
            task = await self.tasks.wait(
                task.id, poll_interval_ms=interval, timeout_ms=int(timeout_seconds(options) * 1000),
            )
            result = await self.tasks.transcript(task, options)
            result.audio = audio
            return result

        data = data_url(audio.data, audio.media_type, "audio")
        body: dict[str, Any] = {"model": self.model_id}
        if family == "understanding":
            parameters = options_dict(provider_options)
            fmt = audio_format(audio, parameters.pop("format", None))
            if "instruction" in parameters:
                body["instruction"] = parameters.pop("instruction")
            question = prompt or "Transcribe the speech in this recording accurately." + (
                f" The spoken language is {language}." if language else ""
            )
            messages: list[Any] = [{"role": "user", "content": [
                {"type": "text", "text": question},
                {"type": "input_audio", "input_audio": {"data": data, "format": fmt}},
            ]}]
        else:
            messages, parameters = asr_parameters(prompt, language, provider_options)
            parameters["format"] = audio_format(audio, parameters.get("format"))
            if "sample_rate" in parameters:
                parameters["sample_rate"] = str(parameters["sample_rate"])
            messages.append({"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data}}]})
        body.update(input={"messages": messages}, parameters=parameters)
        payload = await self.tasks._call(_GENERATION, body, headers=_NO_STREAM, options=options)
        return TranscriptionOutput(text=_transcript_text(payload), audio=audio, raw_response=payload)


def _image_body(
    prompt: str, model: str, images: list[str], size: str | None, background: str | None, extra: Any,
) -> dict[str, Any]:
    parameters = options_dict(extra, "extra_body")
    if size and size != "auto":
        parameters["size"] = re.sub(r"^(\d+)[xX×](\d+)$", r"\1*\2", size)
    if background == "transparent":
        parameters["force_rgba"] = True
    elif background not in (None, "auto"):
        reject_options("Qwen image generation", background=background)
    if parameters.get("response_format") == "b64_json" and parameters.get("n", 1) != 1:
        raise ValidationError("Qwen returns b64_json for a single image only.")
    content = [*({"image": image} for image in images), {"text": required_text(prompt, "prompt")}]
    return {"model": required_text(model, "model"),
            "input": {"messages": [{"role": "user", "content": content}]}, "parameters": parameters}


def _images(payload: dict[str, Any]) -> ImagesResult:
    images = []
    for choice in items(obj(payload.get("output")).get("choices")):
        for part in items(obj(obj(choice).get("message")).get("content")):
            value = obj(part).get("image")
            inline = split_data_url(value)
            if inline:
                images.append(ProviderImage("qwen", b64_json=inline[1], media_type=inline[0]))
            elif is_http_url(value):
                images.append(ProviderImage("qwen", url=value, media_type="image/png"))
    if not images:
        raise ParseError("Qwen returned no images.")
    return ImagesResult(images=images, raw_response=payload)


@dataclass(slots=True)
class QwenImagesClient:
    """Synchronous Qwen-Image generation and editing."""

    tasks: QwenTasksClient = field(repr=False)
    default_model: str = "qwen-image-3.5"

    async def _run(
        self, prompt: str, images: list[str], model: str | None, size: str | None, background: str | None,
        output_format: str | None, extra_body: Any, **unsupported: Any,
    ) -> ImagesResult:
        reject_options("Qwen image generation", **unsupported)
        if output_format not in (None, "png"):
            reject_options("Qwen image generation", output_format=output_format)
        body = _image_body(prompt, model or self.default_model, images, size, background, extra_body)
        return _images(await self.tasks._call(_GENERATION, body))

    async def generate(
        self, *, prompt: str, model: str | None = None, size: str | None = None, quality: str | None = None,
        background: str | None = None, output_format: str | None = None, moderation: str | None = None,
        user: str | None = None, extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        return await self._run(prompt, [], model, size, background, output_format, extra_body,
                               quality=quality, moderation=moderation, user=user)

    async def edit(
        self, *, prompt: str, image: Any, image_filenames: str | list[str] | None = None,
        image_media_type: str | list[str] | None = None, model: str | None = None,
        mask: bytes | bytearray | memoryview | None = None, mask_filename: str | None = None,
        mask_media_type: str | None = None, size: str | None = None, quality: str | None = None,
        background: str | None = None, output_format: str | None = None, moderation: str | None = None,
        user: str | None = None, extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        return await self._run(
            prompt, image_urls(image, image_media_type, image_filenames), model, size, background, output_format,
            extra_body, mask=mask, quality=quality, moderation=moderation, user=user,
        )

    async def variation(self, **kwargs: Any) -> ImagesResult:
        raise UnsupportedFeatureError("Qwen has no image variation API. Use edit() with a prompt.")


def _video_operation(task: QwenTask) -> VideoOperation:
    succeeded = task.status == "SUCCEEDED"
    url = task.output.get("video_url") if succeeded else None
    media_type = "video/quicktime" if task.output.get("output_format") == "mov" else "video/mp4"
    media = [GeneratedMedia("qwen", url=url, media_type=media_type)] if url else []
    return VideoOperation(
        name=task.id, done=task.done, response=dict(task.output) if succeeded else None, error=task.error,
        raw_response={**task.raw_response, "generated_media": media},
    )


@dataclass(slots=True)
class QwenVideosClient:
    """HappyWan and Wan 3.0 video tasks. `config` maps to `parameters`, `extra_body` to `input`."""

    tasks: QwenTasksClient = field(repr=False)

    async def generate(
        self, *, prompt: str, model: str, config: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> VideoOperation:
        body = options_dict(extra_body, "extra_body")
        if prompt:
            body["prompt"] = prompt
        if not body.get("prompt") and not body.get("media"):
            raise ValidationError('Qwen video generation requires a prompt or extra_body["media"].')
        task = await self.tasks._submit("/services/aigc/video-generation/video-synthesis", {
            "model": required_text(model, "model"), "input": body, "parameters": options_dict(config, "config"),
        }, options)
        return _video_operation(task)

    async def get_operation(self, name: str, options: RetryOptions | None = None) -> VideoOperation:
        return _video_operation(await self.tasks.get(name, options))

    async def wait_operation(
        self, name: str, *, poll_interval_ms: int = 10_000, timeout_ms: int | None = None,
    ) -> VideoOperation:
        return _video_operation(await self.tasks.wait(name, poll_interval_ms=poll_interval_ms, timeout_ms=timeout_ms))

    async def download(self, uri: str, options: RetryOptions | None = None) -> bytes:
        return await self.tasks.download(uri, options)
