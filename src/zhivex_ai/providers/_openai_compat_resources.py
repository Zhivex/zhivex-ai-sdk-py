"""OpenAI-compatible resource clients: files, images, uploads, batches, containers, skills and stores."""

from __future__ import annotations

import asyncio
import builtins
import json
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .._http import Fetcher
from ..errors import UnsupportedFeatureError, ValidationError
from ..runtime import _with_response_retry as with_retry
from ..types import (
    BatchesClient,
    ContainersClient,
    FilesClient,
    FileSearchBatch,
    FileSearchDocument,
    FileSearchDocumentListResult,
    FileSearchOperation,
    FileSearchSearchResult,
    FileSearchStore,
    FileSearchStoreListResult,
    FileSearchStoresClient,
    ImagesClient,
    ImagesResult,
    ModerationsClient,
    ProviderFile,
    ProviderImage,
    ProviderUpload,
    ProviderUploadPart,
    RetryOptions,
    SkillsClient,
    UploadsClient,
)
from ._openai_compat_http import _parse_json_error as _parse_json_error
from ._openai_compat_http import _request_url as _request_url
from ._openai_responses_normalization import _image_media_type_from_format
from ._payload import drop_none


def _normalize_binary(data: bytes | bytearray | memoryview) -> bytes:
    if isinstance(data, memoryview):
        return data.tobytes()
    return bytes(data)


def _normalize_openai_file(payload: dict[str, Any], *, provider: str) -> ProviderFile:
    return ProviderFile(
        provider=provider,
        id=str(payload.get("id") or ""),
        filename=payload.get("filename"),
        media_type=payload.get("mime_type"),
        size_bytes=payload.get("bytes"),
        status=payload.get("status"),
        url=payload.get("url"),
        created_at=payload.get("created_at"),
        metadata=dict(payload),
    )


def _normalize_openai_image(payload: dict[str, Any], *, provider: str, default_media_type: str | None = None) -> ProviderImage:
    media_type = payload.get("media_type") or _image_media_type_from_format(payload.get("output_format"), default=default_media_type or "image/png")
    return ProviderImage(
        provider=provider,
        b64_json=payload.get("b64_json"),
        url=payload.get("url"),
        revised_prompt=payload.get("revised_prompt"),
        media_type=media_type,
        metadata=dict(payload),
    )


def _normalize_openai_upload(payload: dict[str, Any], *, provider: str) -> ProviderUpload:
    file_payload = payload.get("file")
    return ProviderUpload(
        provider=provider,
        id=str(payload.get("id") or ""),
        filename=payload.get("filename"),
        purpose=payload.get("purpose"),
        bytes=payload.get("bytes"),
        status=payload.get("status"),
        mime_type=payload.get("mime_type"),
        created_at=payload.get("created_at"),
        expires_at=payload.get("expires_at"),
        completed_at=payload.get("completed_at"),
        cancelled_at=payload.get("cancelled_at"),
        file=_normalize_openai_file(dict(file_payload), provider=provider) if isinstance(file_payload, dict) else None,
        metadata=dict(payload),
    )


def _normalize_openai_upload_part(payload: dict[str, Any], *, provider: str) -> ProviderUploadPart:
    return ProviderUploadPart(
        provider=provider,
        id=str(payload.get("id") or ""),
        upload_id=payload.get("upload_id"),
        created_at=payload.get("created_at"),
        metadata=dict(payload),
    )


def _normalize_openai_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _normalize_openai_vector_store(payload: dict[str, Any]) -> FileSearchStore:
    return FileSearchStore(
        name=str(payload.get("id") or ""),
        display_name=payload.get("name"),
        create_time=_normalize_openai_timestamp(payload.get("created_at")),
        update_time=_normalize_openai_timestamp(payload.get("last_active_at")),
        metadata=dict(payload),
    )


def _normalize_openai_vector_store_attributes(custom_metadata: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if not custom_metadata:
        return None
    attributes: dict[str, Any] = {}
    for item in custom_metadata:
        if not isinstance(item, dict):
            continue
        if "key" in item:
            key = str(item.get("key") or "")
            if not key:
                continue
            if "value" in item:
                attributes[key] = deepcopy(item.get("value"))
                continue
            for value_key in ("string_value", "number_value", "boolean_value", "bool_value"):
                if value_key in item:
                    attributes[key] = deepcopy(item.get(value_key))
                    break
            continue
        for key, value in item.items():
            attributes[str(key)] = deepcopy(value)
    return attributes or None


def _openai_vector_store_file_name(store_id: str, file_id: str) -> str:
    return f"vector_stores/{store_id}/files/{file_id}"


def _openai_vector_store_file_batch_name(store_id: str, batch_id: str) -> str:
    return f"vector_stores/{store_id}/file_batches/{batch_id}"


def _parse_openai_vector_store_file_name(name: str) -> tuple[str, str]:
    parts = [part for part in name.split("/") if part]
    if len(parts) >= 4 and parts[0] == "vector_stores" and parts[2] == "files":
        return parts[1], parts[3]
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValidationError(
        'OpenAI vector store document names must look like "vector_stores/<store_id>/files/<file_id>" or "<store_id>/<file_id>".'
    )


def _parse_openai_vector_store_file_batch_name(name: str) -> tuple[str, str]:
    parts = [part for part in name.split("/") if part]
    if len(parts) >= 4 and parts[0] == "vector_stores" and parts[2] == "file_batches":
        return parts[1], parts[3]
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValidationError(
        'OpenAI vector store batch names must look like "vector_stores/<store_id>/file_batches/<batch_id>" or "<store_id>/<batch_id>".'
    )


def _normalize_openai_vector_store_file(payload: dict[str, Any], *, store_id: str | None = None) -> FileSearchDocument:
    resolved_store_id = store_id or str(payload.get("vector_store_id") or "")
    file_id = str(payload.get("id") or payload.get("file_id") or "")
    name = _openai_vector_store_file_name(resolved_store_id, file_id) if resolved_store_id and file_id else file_id
    size_bytes = payload.get("usage_bytes")
    try:
        parsed_size = int(size_bytes) if size_bytes is not None else None
    except (TypeError, ValueError):
        parsed_size = None
    attributes = payload.get("attributes")
    custom_metadata = [dict(attributes)] if isinstance(attributes, dict) and attributes else []
    return FileSearchDocument(
        name=name,
        display_name=payload.get("filename") or payload.get("display_name") or file_id or None,
        custom_metadata=custom_metadata,
        state=payload.get("status"),
        size_bytes=parsed_size,
        media_type=payload.get("mime_type"),
        create_time=_normalize_openai_timestamp(payload.get("created_at")),
        update_time=_normalize_openai_timestamp(payload.get("last_active_at")),
        metadata=dict(payload),
    )


def _normalize_openai_vector_store_operation(payload: dict[str, Any], *, store_id: str | None = None) -> FileSearchOperation:
    status = str(payload.get("status") or "").lower()
    file_name = None
    resolved_store_id = store_id or str(payload.get("vector_store_id") or "")
    file_id = str(payload.get("id") or payload.get("file_id") or "")
    if resolved_store_id and file_id:
        file_name = _openai_vector_store_file_name(resolved_store_id, file_id)
    return FileSearchOperation(
        name=file_name or str(payload.get("id") or ""),
        done=bool(payload.get("deleted")) or status in {"completed", "failed", "cancelled"},
        metadata=dict(payload),
        response=dict(payload),
        error=dict(payload.get("last_error") or {}) if isinstance(payload.get("last_error"), dict) else None,
        raw_response=payload,
    )


def _normalize_openai_vector_store_batch(payload: dict[str, Any], *, store_id: str | None = None) -> FileSearchBatch:
    resolved_store_id = store_id or str(payload.get("vector_store_id") or "")
    batch_id = str(payload.get("id") or "")
    name = _openai_vector_store_file_batch_name(resolved_store_id, batch_id) if resolved_store_id and batch_id else batch_id
    return FileSearchBatch(
        name=name,
        file_search_store_name=resolved_store_id or None,
        state=payload.get("status"),
        create_time=_normalize_openai_timestamp(payload.get("created_at")),
        metadata=dict(payload),
        raw_response=payload,
    )


@dataclass(slots=True)
class OpenAICompatibleFilesClient(FilesClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "
    default_purpose: str = "assistants"

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    async def upload(
        self,
        *,
        data: bytes | bytearray | memoryview,
        filename: str,
        media_type: str = "application/pdf",
        purpose: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderFile:
        response = await self.fetch(
            f"{self.base_url}/files",
            headers=self._headers(json_content=False),
            body={
                "data": {"purpose": purpose or self.default_purpose, **({"metadata": json.dumps(metadata)} if metadata else {})},
                "files": {"file": (filename, _normalize_binary(data), media_type)},
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_file(await response.json(), provider=self.provider)

    async def list(self) -> list[ProviderFile]:
        response = await self.fetch(
            f"{self.base_url}/files",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return [_normalize_openai_file(dict(item), provider=self.provider) for item in payload.get("data") or []]

    async def get(self, file_id: str) -> ProviderFile:
        response = await self.fetch(
            f"{self.base_url}/files/{file_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_file(await response.json(), provider=self.provider)

    async def download(self, file_id: str) -> bytes:
        response = await self.fetch(
            f"{self.base_url}/files/{file_id}/content",
            method="GET",
            headers=self._headers(json_content=False),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()

    async def delete(self, file_id: str) -> bool:
        response = await self.fetch(
            f"{self.base_url}/files/{file_id}",
            method="DELETE",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return bool(payload.get("deleted"))


@dataclass(slots=True)
class OpenAICompatibleImagesClient(ImagesClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    def _validate_image_options(self, model: str | None, output_format: str | None, extra: dict[str, Any] | None) -> None:
        options = extra or {}
        if self.provider != "openai" or options.get("model", model) not in ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare"):
            return
        if options.get("complexity", "high") not in ("low", "medium", "high"):
            raise ValidationError("GPT-Image 2.6 complexity must be low, medium or high.")
        if options.get("output_format", output_format) == "svg" and (
            options.get("n", 1) != 1 or options.get("stream") or "partial_images" in options or "output_compression" in options
        ):
            raise UnsupportedFeatureError("SVG requires a single non-streaming image without compression or partial images.")

    async def generate(
        self,
        *,
        prompt: str,
        model: str | None = None,
        size: str | None = None,
        quality: str | None = None,
        background: str | None = None,
        output_format: str | None = None,
        moderation: str | None = None,
        user: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        self._validate_image_options(model, output_format, extra_body)
        response = await self.fetch(
            f"{self.base_url}/images/generations",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "prompt": prompt,
                    "model": model,
                    "size": size,
                    "quality": quality,
                    "background": background,
                    "output_format": output_format,
                    "moderation": moderation,
                    "user": user,
                    **deepcopy(extra_body or {}),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return ImagesResult(
            images=[
                _normalize_openai_image(dict(item), provider=self.provider, default_media_type=_image_media_type_from_format((extra_body or {}).get("output_format", output_format)))
                for item in payload.get("data") or []
                if isinstance(item, dict)
            ],
            created_at=payload.get("created"),
            raw_response=payload,
        )

    async def edit(
        self,
        *,
        prompt: str,
        image: bytes | bytearray | memoryview | list[bytes | bytearray | memoryview],
        image_filenames: str | list[str] | None = None,
        image_media_type: str | list[str] | None = None,
        model: str | None = None,
        mask: bytes | bytearray | memoryview | None = None,
        mask_filename: str | None = None,
        mask_media_type: str | None = None,
        size: str | None = None,
        quality: str | None = None,
        background: str | None = None,
        output_format: str | None = None,
        moderation: str | None = None,
        user: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        self._validate_image_options(model, output_format, extra_body)
        images = image if isinstance(image, list) else [image]
        filenames = image_filenames if isinstance(image_filenames, list) else [image_filenames] * len(images)
        media_types = image_media_type if isinstance(image_media_type, list) else [image_media_type] * len(images)
        files_payload: list[tuple[str, tuple[str, bytes, str]]] = []
        for index, image_item in enumerate(images):
            files_payload.append(
                (
                    "image[]",
                    (
                        filenames[index] or f"image-{index + 1}.png",
                        _normalize_binary(image_item),
                        media_types[index] or "image/png",
                    ),
                )
            )
        if mask is not None:
            files_payload.append(
                (
                    "mask",
                    (
                        mask_filename or "mask.png",
                        _normalize_binary(mask),
                        mask_media_type or "image/png",
                    ),
                )
            )
        if isinstance((extra_body or {}).get("markup"), (bytes, bytearray, memoryview)):
            if mask is not None:
                raise ValidationError("Image edits cannot combine markup with mask.")
            extra_body = dict(extra_body or {})
            files_payload.append(("markup", ("markup.png", _normalize_binary(extra_body.pop("markup")), "image/png")))
        response = await self.fetch(
            f"{self.base_url}/images/edits",
            headers=self._headers(json_content=False),
            body={
                "data": drop_none(
                    {
                        "prompt": prompt,
                        "model": model,
                        "size": size,
                        "quality": quality,
                        "background": background,
                        "output_format": output_format,
                        "moderation": moderation,
                        "user": user,
                        **deepcopy(extra_body or {}),
                    }
                ),
                "files": files_payload,
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return ImagesResult(
            images=[
                _normalize_openai_image(dict(item), provider=self.provider, default_media_type=_image_media_type_from_format((extra_body or {}).get("output_format", output_format)))
                for item in payload.get("data") or []
                if isinstance(item, dict)
            ],
            created_at=payload.get("created"),
            raw_response=payload,
        )

    async def variation(
        self,
        *,
        image: bytes | bytearray | memoryview,
        image_filename: str | None = None,
        image_media_type: str | None = None,
        model: str | None = None,
        size: str | None = None,
        quality: str | None = None,
        background: str | None = None,
        output_format: str | None = None,
        user: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        response = await self.fetch(
            f"{self.base_url}/images/variations",
            headers=self._headers(json_content=False),
            body={
                "data": drop_none(
                    {
                        "model": model,
                        "size": size,
                        "quality": quality,
                        "background": background,
                        "output_format": output_format,
                        "user": user,
                        **deepcopy(extra_body or {}),
                    }
                ),
                "files": {
                    "image": (
                        image_filename or "image.png",
                        _normalize_binary(image),
                        image_media_type or "image/png",
                    )
                },
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return ImagesResult(
            images=[
                _normalize_openai_image(dict(item), provider=self.provider, default_media_type=_image_media_type_from_format((extra_body or {}).get("output_format", output_format)))
                for item in payload.get("data") or []
                if isinstance(item, dict)
            ],
            created_at=payload.get("created"),
            raw_response=payload,
        )


@dataclass(slots=True)
class OpenAICompatibleUploadsClient(UploadsClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    async def create(
        self,
        *,
        filename: str,
        bytes: int,
        mime_type: str,
        purpose: str,
        expires_after: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderUpload:
        response = await self.fetch(
            f"{self.base_url}/uploads",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "filename": filename,
                    "bytes": bytes,
                    "mime_type": mime_type,
                    "purpose": purpose,
                    "expires_after": deepcopy(expires_after),
                    "metadata": deepcopy(metadata),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_upload(await response.json(), provider=self.provider)

    async def add_part(
        self,
        *,
        upload_id: str,
        data: bytes | bytearray | memoryview,
        filename: str | None = None,
        media_type: str | None = None,
    ) -> ProviderUploadPart:
        response = await self.fetch(
            f"{self.base_url}/uploads/{upload_id}/parts",
            headers=self._headers(json_content=False),
            body={
                "data": None,
                "files": {
                    "data": (
                        filename or "part.bin",
                        _normalize_binary(data),
                        media_type or "application/octet-stream",
                    )
                },
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_upload_part(await response.json(), provider=self.provider)

    async def complete(
        self,
        upload_id: str,
        *,
        part_ids: list[str],
        md5: str | None = None,
    ) -> ProviderUpload:
        response = await self.fetch(
            f"{self.base_url}/uploads/{upload_id}/complete",
            headers=self._headers(),
            json_body=drop_none({"part_ids": list(part_ids), "md5": md5}),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_upload(await response.json(), provider=self.provider)

    async def cancel(self, upload_id: str) -> ProviderUpload:
        response = await self.fetch(
            f"{self.base_url}/uploads/{upload_id}/cancel",
            headers=self._headers(),
            json_body={},
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_upload(await response.json(), provider=self.provider)

    async def upload_bytes(
        self,
        *,
        data: bytes | bytearray | memoryview,
        filename: str,
        mime_type: str,
        purpose: str,
        part_size_bytes: int = 64 * 1024 * 1024,
        expires_after: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        md5: str | None = None,
    ) -> ProviderFile:
        raw = _normalize_binary(data)
        if part_size_bytes <= 0:
            raise ValidationError('"part_size_bytes" must be greater than zero.')
        upload = await self.create(
            filename=filename,
            bytes=len(raw),
            mime_type=mime_type,
            purpose=purpose,
            expires_after=deepcopy(expires_after),
            metadata=deepcopy(metadata),
        )
        part_ids: list[str] = []
        for index in range(0, len(raw), part_size_bytes):
            part = await self.add_part(
                upload_id=upload.id,
                data=raw[index:index + part_size_bytes],
                filename=f"{filename}.part-{len(part_ids) + 1}",
                media_type="application/octet-stream",
            )
            part_ids.append(part.id)
        completed = await self.complete(upload.id, part_ids=part_ids, md5=md5)
        if completed.file is None:
            raise ValidationError('OpenAI upload completed without returning a created file object.')
        return completed.file


@dataclass(slots=True)
class OpenAICompatibleModerationsClient(ModerationsClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        return {self.auth_header: value, "content-type": "application/json"}

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/moderations",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()


@dataclass(slots=True)
class OpenAICompatibleBatchesClient(BatchesClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        return {self.auth_header: value, "content-type": "application/json"}

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/batches",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve(self, batch_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/batches/{batch_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, "/batches", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def cancel(self, batch_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/batches/{batch_id}/cancel",
                headers=self._headers(),
                json_body={},
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()


@dataclass(slots=True)
class OpenAICompatibleContainersClient(ContainersClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve(self, container_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def delete(self, container_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, "/containers", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def create_file(
        self,
        *,
        container_id: str,
        data: bytes | bytearray | memoryview,
        filename: str,
        media_type: str = "application/octet-stream",
        options: RetryOptions | None = None,
    ) -> ProviderFile:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}/files",
                headers=self._headers(json_content=False),
                body={"data": None, "files": {"file": (filename, _normalize_binary(data), media_type)}},
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_file(await response.json(), provider=self.provider)

    async def list_files(
        self,
        container_id: str,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> builtins.list[ProviderFile]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, f"/containers/{container_id}/files", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return [_normalize_openai_file(dict(item), provider=self.provider) for item in payload.get("data") or []]

    async def retrieve_file(
        self,
        container_id: str,
        file_id: str,
        options: RetryOptions | None = None,
    ) -> ProviderFile:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}/files/{file_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_file(await response.json(), provider=self.provider)

    async def delete_file(
        self,
        container_id: str,
        file_id: str,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}/files/{file_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_file_content(
        self,
        container_id: str,
        file_id: str,
        options: RetryOptions | None = None,
    ) -> bytes:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}/files/{file_id}/content",
                method="GET",
                headers=self._headers(json_content=False),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()


@dataclass(slots=True)
class OpenAICompatibleSkillsClient(SkillsClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve(self, skill_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_content(self, skill_id: str, options: RetryOptions | None = None) -> bytes:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/content",
                method="GET",
                headers=self._headers(json_content=False),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()

    async def update(self, skill_id: str, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def delete(self, skill_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, "/skills", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def create_version(self, skill_id: str, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/versions",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_version(
        self,
        skill_id: str,
        version_id: str,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/versions/{version_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_version_content(
        self,
        skill_id: str,
        version_id: str,
        options: RetryOptions | None = None,
    ) -> bytes:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/versions/{version_id}/content",
                method="GET",
                headers=self._headers(json_content=False),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()

    async def delete_version(
        self,
        skill_id: str,
        version_id: str,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/versions/{version_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list_versions(
        self,
        skill_id: str,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, f"/skills/{skill_id}/versions", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()


@dataclass(slots=True)
class OpenAICompatibleFileSearchStoresClient(FileSearchStoresClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "
    default_purpose: str = "assistants"

    def _headers(self) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        return {
            self.auth_header: value,
            "content-type": "application/json",
        }

    def _files_client(self) -> OpenAICompatibleFilesClient:
        return OpenAICompatibleFilesClient(
            provider=self.provider,
            api_key=self.api_key,
            base_url=self.base_url,
            fetch=self.fetch,
            auth_header=self.auth_header,
            auth_prefix=self.auth_prefix,
            default_purpose=self.default_purpose,
        )

    async def create(
        self,
        *,
        display_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FileSearchStore:
        response = await self.fetch(
            f"{self.base_url}/vector_stores",
            headers=self._headers(),
            json_body=drop_none({"name": display_name, "metadata": deepcopy(metadata)}),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store(await response.json())

    async def list(
        self,
        *,
        page_size: int | None = None,
        page_token: str | None = None,
    ) -> FileSearchStoreListResult:
        response = await self.fetch(
            _request_url(self.base_url, "/vector_stores", {"limit": page_size, "after": page_token}),
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return FileSearchStoreListResult(
            stores=[_normalize_openai_vector_store(dict(item)) for item in payload.get("data") or []],
            next_page_token=(payload.get("last_id") or payload.get("next_page")) if payload.get("has_more") else None,
            raw_response=payload,
        )

    async def get(self, name: str) -> FileSearchStore:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{name}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store(await response.json())

    async def update(
        self,
        name: str,
        *,
        display_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        expires_after: dict[str, Any] | None = None,
    ) -> FileSearchStore:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{name}",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "name": display_name,
                    "metadata": deepcopy(metadata),
                    "expires_after": deepcopy(expires_after),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store(await response.json())

    async def delete(self, name: str, *, force: bool = False) -> bool:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{name}",
            method="DELETE",
            headers=self._headers(),
            json_body=({"force": True} if force else None),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return bool(payload.get("deleted"))

    async def upload(
        self,
        *,
        file_search_store_name: str,
        data: bytes | bytearray | memoryview,
        filename: str,
        media_type: str | None = None,
        display_name: str | None = None,
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchOperation:
        uploaded = await self._files_client().upload(
            data=_normalize_binary(data),
            filename=filename,
            media_type=media_type or "application/octet-stream",
            purpose=self.default_purpose,
        )
        return await self.import_file(
            file_search_store_name=file_search_store_name,
            file_name=uploaded.id,
            custom_metadata=custom_metadata,
            chunking_config=deepcopy(chunking_config),
        )

    async def import_file(
        self,
        *,
        file_search_store_name: str,
        file_name: str,
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchOperation:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{file_search_store_name}/files",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "file_id": file_name,
                    "attributes": _normalize_openai_vector_store_attributes(custom_metadata),
                    "chunking_strategy": deepcopy(chunking_config),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_operation(await response.json(), store_id=file_search_store_name)

    async def list_documents(
        self,
        *,
        file_search_store_name: str,
        page_size: int | None = None,
        page_token: str | None = None,
    ) -> FileSearchDocumentListResult:
        response = await self.fetch(
            _request_url(
                self.base_url,
                f"/vector_stores/{file_search_store_name}/files",
                {"limit": page_size, "after": page_token},
            ),
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return FileSearchDocumentListResult(
            documents=[
                _normalize_openai_vector_store_file(dict(item), store_id=file_search_store_name)
                for item in payload.get("data") or []
            ],
            next_page_token=(payload.get("last_id") or payload.get("next_page")) if payload.get("has_more") else None,
            raw_response=payload,
        )

    async def get_document(self, name: str) -> FileSearchDocument:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_file(await response.json(), store_id=store_id)

    async def download_document(self, name: str) -> bytes:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}/content",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()

    async def delete_document(self, name: str) -> bool:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}",
            method="DELETE",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return bool(payload.get("deleted"))

    async def update_document(
        self,
        name: str,
        *,
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchDocument:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "attributes": _normalize_openai_vector_store_attributes(custom_metadata),
                    "chunking_strategy": deepcopy(chunking_config),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_file(await response.json(), store_id=store_id)

    async def search(
        self,
        *,
        file_search_store_name: str,
        query: str | builtins.list[str],
        filters: dict[str, Any] | None = None,
        max_num_results: int | None = None,
        ranking_options: dict[str, Any] | None = None,
        rewrite_query: bool | None = None,
    ) -> FileSearchSearchResult:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{file_search_store_name}/search",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "query": deepcopy(query),
                    "filters": deepcopy(filters),
                    "max_num_results": max_num_results,
                    "ranking_options": deepcopy(ranking_options),
                    "rewrite_query": rewrite_query,
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return FileSearchSearchResult(results=list(payload.get("data") or []), raw_response=payload)

    async def create_batch(
        self,
        *,
        file_search_store_name: str,
        file_names: builtins.list[str],
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchBatch:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{file_search_store_name}/file_batches",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "file_ids": list(file_names),
                    "attributes": _normalize_openai_vector_store_attributes(custom_metadata),
                    "chunking_strategy": deepcopy(chunking_config),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_batch(await response.json(), store_id=file_search_store_name)

    async def get_batch(self, name: str) -> FileSearchBatch:
        store_id, batch_id = _parse_openai_vector_store_file_batch_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/file_batches/{batch_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_batch(await response.json(), store_id=store_id)

    async def cancel_batch(self, name: str) -> FileSearchBatch:
        store_id, batch_id = _parse_openai_vector_store_file_batch_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/file_batches/{batch_id}/cancel",
            headers=self._headers(),
            json_body={},
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_batch(await response.json(), store_id=store_id)

    async def list_batch_documents(
        self,
        *,
        name: str,
        page_size: int | None = None,
        page_token: str | None = None,
        state_filter: str | None = None,
    ) -> FileSearchDocumentListResult:
        store_id, batch_id = _parse_openai_vector_store_file_batch_name(name)
        response = await self.fetch(
            _request_url(
                self.base_url,
                f"/vector_stores/{store_id}/file_batches/{batch_id}/files",
                {"limit": page_size, "after": page_token, "filter": state_filter},
            ),
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return FileSearchDocumentListResult(
            documents=[_normalize_openai_vector_store_file(dict(item), store_id=store_id) for item in payload.get("data") or []],
            next_page_token=(payload.get("last_id") or payload.get("next_page")) if payload.get("has_more") else None,
            raw_response=payload,
        )

    async def wait_batch(
        self,
        name: str,
        *,
        poll_interval_ms: int = 500,
        timeout_ms: int | None = None,
    ) -> FileSearchBatch:
        deadline = None if timeout_ms is None else time.monotonic() + max(0, timeout_ms) / 1000
        while True:
            batch = await self.get_batch(name)
            state = str(batch.state or "").lower()
            if state in {"completed", "failed", "cancelled"}:
                return batch
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'OpenAI vector store batch "{name}" did not finish before timeout.')
                await asyncio.sleep(min(max(poll_interval_ms, 0) / 1000, remaining))
            else:
                await asyncio.sleep(max(poll_interval_ms, 0) / 1000)

    async def get_operation(self, name: str) -> FileSearchOperation:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_operation(await response.json(), store_id=store_id)

    async def wait_operation(
        self,
        name: str,
        *,
        poll_interval_ms: int = 500,
        timeout_ms: int | None = None,
    ) -> FileSearchOperation:
        deadline = None if timeout_ms is None else time.monotonic() + max(0, timeout_ms) / 1000
        while True:
            operation = await self.get_operation(name)
            if operation.done:
                return operation
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'OpenAI vector store operation "{name}" did not finish before timeout.')
                await asyncio.sleep(min(max(poll_interval_ms, 0) / 1000, remaining))
            else:
                await asyncio.sleep(max(poll_interval_ms, 0) / 1000)


# Keep historical pickle paths and module identity.
for _moved in (
    _normalize_binary,
    _normalize_openai_file,
    _normalize_openai_image,
    _normalize_openai_upload,
    _normalize_openai_upload_part,
    _normalize_openai_timestamp,
    _normalize_openai_vector_store,
    _normalize_openai_vector_store_attributes,
    _openai_vector_store_file_name,
    _openai_vector_store_file_batch_name,
    _parse_openai_vector_store_file_name,
    _parse_openai_vector_store_file_batch_name,
    _normalize_openai_vector_store_file,
    _normalize_openai_vector_store_operation,
    _normalize_openai_vector_store_batch,
    OpenAICompatibleFilesClient,
    OpenAICompatibleImagesClient,
    OpenAICompatibleUploadsClient,
    OpenAICompatibleModerationsClient,
    OpenAICompatibleBatchesClient,
    OpenAICompatibleContainersClient,
    OpenAICompatibleSkillsClient,
    OpenAICompatibleFileSearchStoresClient,
):
    _moved.__module__ = "zhivex_ai.providers.openai_compat"
del _moved
