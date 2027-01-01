"""Base classes for JSON image and video clients."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from ..errors import ParseError, UnsupportedFeatureError, ValidationError
from ..types import GeneratedMedia, ImagesResult, ProviderImage, RetryOptions, VideoOperation
from ._media import (
    MediaHTTP, download, image_media_type, image_urls, is_http_url, items, obj, options_dict, path_id, poll,
    provider_failure, reject_options, required_text,
)


def _sniff(encoded: str) -> str | None:
    try:
        return image_media_type(base64.b64decode(encoded[:32]))
    except (binascii.Error, ValueError, ValidationError):
        return None


def images_result(provider: str, payload: dict[str, Any], output_format: Any = None) -> ImagesResult:
    """Read an OpenAI-style `{"data": [...]}` image response."""
    if payload.get("error"):
        raise provider_failure(provider, "image generation", payload["error"])
    declared = payload.get("output_format") or output_format
    declared = f"image/{'jpeg' if declared == 'jpg' else declared}" if isinstance(declared, str) else None
    images = []
    for entry in map(obj, items(payload.get("data"))):
        encoded, url = entry.get("b64_json"), entry.get("url")
        if isinstance(encoded, str) and encoded:
            media_type = entry.get("media_type") or _sniff(encoded) or declared
            images.append(ProviderImage(provider, b64_json=encoded, revised_prompt=entry.get("revised_prompt"),
                                        media_type=media_type))
        elif is_http_url(url):
            images.append(ProviderImage(provider, url=url, revised_prompt=entry.get("revised_prompt"),
                                        media_type=entry.get("media_type") or declared))
    if not images:
        raise ParseError(f"{provider} returned no images.")
    return ImagesResult(images=images, raw_response=payload)


class JSONImagesClient:
    """Image client whose options map one-to-one onto request fields."""

    http: MediaHTTP
    default_model: str | None = None
    supported: frozenset[str] = frozenset({"size", "quality", "background", "output_format", "moderation", "user"})
    default_format: str | None = None
    generate_path = "/images/generations"
    edit_path = "/images/edits"

    def __init__(self, http: MediaHTTP) -> None:
        self.http = http

    def _body(self, prompt: str, model: str | None, extra_body: Any, fields: dict[str, Any]) -> dict[str, Any]:
        reject_options(f"{self.http.provider} image generation",
                       **{key: value for key, value in fields.items() if key not in self.supported})
        body = options_dict(extra_body, "extra_body")
        if body.get("stream"):
            raise UnsupportedFeatureError("images() returns complete images; streaming is unsupported.")
        selected = model or body.get("model") or self.default_model
        if not selected:
            raise ValidationError(f'{self.http.provider} image generation requires a "model".')
        body.update({key: value for key, value in fields.items() if value is not None})
        body.update(model=selected, prompt=required_text(prompt, "prompt"))
        return body

    async def _run(self, path: str, body: dict[str, Any]) -> ImagesResult:
        payload = await self.http.json(path, body)
        return images_result(self.http.provider, payload, body.get("output_format") or self.default_format)

    async def _edit(self, body: dict[str, Any], images: list[str]) -> ImagesResult:
        body["images"] = [{"image_url": image} for image in images]
        return await self._run(self.edit_path, body)

    async def generate(
        self, *, prompt: str, model: str | None = None, size: str | None = None, quality: str | None = None,
        background: str | None = None, output_format: str | None = None, moderation: str | None = None,
        user: str | None = None, extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        body = self._body(prompt, model, extra_body, {
            "size": size, "quality": quality, "background": background, "output_format": output_format,
            "moderation": moderation, "user": user,
        })
        return await self._run(self.generate_path, body)

    async def edit(
        self, *, prompt: str, image: Any, image_filenames: str | list[str] | None = None,
        image_media_type: str | list[str] | None = None, model: str | None = None,
        mask: bytes | bytearray | memoryview | None = None, mask_filename: str | None = None,
        mask_media_type: str | None = None, size: str | None = None, quality: str | None = None,
        background: str | None = None, output_format: str | None = None, moderation: str | None = None,
        user: str | None = None, extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        reject_options(f"{self.http.provider} image editing", mask=mask)
        body = self._body(prompt, model, extra_body, {
            "size": size, "quality": quality, "background": background, "output_format": output_format,
            "moderation": moderation, "user": user,
        })
        return await self._edit(body, image_urls(image, image_media_type, image_filenames))

    async def variation(self, **kwargs: Any) -> ImagesResult:
        raise UnsupportedFeatureError(f"{self.http.provider} has no image variation API. Use edit() with a prompt.")


class JobVideosClient:
    """Video jobs at `/videos`, downloaded from `/videos/{id}/content`."""

    path = "/videos"
    content_path = "/content"
    finished = frozenset({"completed", "failed", "cancelled", "expired"})

    def __init__(self, http: MediaHTTP) -> None:
        self.http = http

    def _operation(self, payload: dict[str, Any]) -> VideoOperation:
        job_id, status = payload.get("id"), payload.get("status")
        if not isinstance(job_id, str) or not job_id or not isinstance(status, str):
            raise ParseError(f"{self.http.provider} returned a video job without an ID or status.")
        done, succeeded = status in self.finished, status == "completed"
        url = f"{self.http.base_url.rstrip('/')}{self.path}/{path_id(job_id)}{self.content_path}"
        media = [GeneratedMedia(self.http.provider, url=url, media_type="video/mp4")] if succeeded else []
        error = None
        if done and not succeeded:
            error = obj(payload.get("error")) or {
                "code": status, "message": str(payload.get("error") or f"Video job ended with status {status}."),
            }
        return VideoOperation(name=job_id, done=done, response=dict(payload) if succeeded else None, error=error,
                              raw_response={**payload, "generated_media": media})

    async def generate(
        self, *, prompt: str, model: str, config: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None, options: RetryOptions | None = None,
    ) -> VideoOperation:
        body = {**options_dict(extra_body, "extra_body"), **options_dict(config, "config"),
                "model": required_text(model, "model"), "prompt": required_text(prompt, "prompt")}
        return self._operation(await self.http.json(self.path, body, options=options))

    async def get_operation(self, name: str, options: RetryOptions | None = None) -> VideoOperation:
        return self._operation(await self.http.json(f"{self.path}/{path_id(name)}", method="GET", options=options))

    async def wait_operation(
        self, name: str, *, poll_interval_ms: int = 10_000, timeout_ms: int | None = None,
    ) -> VideoOperation:
        return await poll(lambda: self.get_operation(name), lambda operation: operation.done,
                          label=f'{self.http.provider} video "{name}"', poll_interval_ms=poll_interval_ms,
                          timeout_ms=timeout_ms)

    async def download(self, uri: str, options: RetryOptions | None = None) -> bytes:
        """Download by job ID or by the URL in `generated_media`."""
        prefix = f"{self.http.base_url.rstrip('/')}{self.path}/"
        path = f"{self.path}/{path_id(uri)}{self.content_path}"
        if is_http_url(uri):
            # Credentials only ever go to this API's own content route.
            if not uri.startswith(prefix):
                raise ValidationError(f"Pass a {self.http.provider} video ID or content URL.")
            path = self.path + "/" + uri.removeprefix(prefix)
            if ".." in path:
                raise ValidationError("Invalid video content URL.")
        response = await self.http.request(path, method="GET", options=options)
        if 300 <= response.status_code < 400:
            headers = {key.lower(): value for key, value in (response.headers or {}).items()}
            location = headers.get("location", "")
            if not location.startswith("https://"):
                raise ParseError(f"{self.http.provider} redirected the video download to an unsafe URL.")
            return await download(self.http, location, options)
        return await response.read()
