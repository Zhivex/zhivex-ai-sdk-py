"""DeepSeek Files API client and file input mapping."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import quote, urlencode

from ..errors import UnsupportedFeatureError, ValidationError
from ..types import FilePart, ProviderFile
from .openai_compat import OpenAICompatibleFilesClient, _normalize_binary, _normalize_openai_file, _parse_json_error

_PURPOSES = ("user_data", "text_recognition", "rich_layout_recognition")
_PARSED_EXTENSIONS = (".pdf", ".doc", ".docx", ".ppt", ".pptx")
_PARSED_MEDIA_TYPES = frozenset({
    "application/pdf",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
})
_INLINE_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})


def deepseek_file_content(part: FilePart) -> dict[str, Any]:
    if part.file_id:
        return {"type": "file", "file_id": part.file_id}
    media_type = (part.media_type or "").strip().lower()
    if part.data and media_type in _INLINE_IMAGE_TYPES:
        data = part.data if part.data.startswith("data:") else f"data:{media_type};base64,{part.data}"
        block = {"type": "file", "file_data": data}
        if part.filename:
            block["filename"] = part.filename
        return block
    raise UnsupportedFeatureError(
        "DeepSeek accepts documents only by file_id. Upload the file with provider.files().upload(...) "
        "and pass FilePart(file_id=...). Inline data is limited to JPEG, PNG, GIF and WebP images."
    )


def _default_purpose(filename: str, media_type: str) -> str:
    name = filename.lower()
    if name.endswith(_PARSED_EXTENSIONS):
        return "text_recognition"
    # The FilesClient signature defaults media_type to PDF, so trust a known extension first.
    if "." not in name and media_type.lower() in _PARSED_MEDIA_TYPES:
        return "text_recognition"
    return "user_data"


def _file(payload: dict[str, Any]) -> ProviderFile:
    return replace(_normalize_openai_file(payload, provider="deepseek"), downloadable=False)


@dataclass(slots=True)
class DeepSeekFilesClient(OpenAICompatibleFilesClient):
    default_purpose: str = "user_data"

    async def _json(self, path: str, method: str = "GET", **kwargs: Any) -> dict[str, Any]:
        response = await self.fetch(
            f"{self.base_url}{path}", method=method, headers=self._headers(json_content=False),
            timeout_ms=None, **kwargs,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text())
        return await response.json()

    async def upload(
        self,
        *,
        data: bytes | bytearray | memoryview,
        filename: str,
        media_type: str = "application/pdf",
        purpose: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderFile:
        resolved = purpose or _default_purpose(filename, media_type)
        if resolved not in _PURPOSES:
            raise ValidationError(f"DeepSeek files purpose must be one of: {', '.join(_PURPOSES)}.")
        extra = dict(metadata or {})
        expires = extra.pop("expires_after_seconds", None)
        if extra:
            raise UnsupportedFeatureError('DeepSeek file metadata only accepts "expires_after_seconds".')
        # Form fields precede the file, which DeepSeek requires for documents.
        fields = {"purpose": resolved}
        if expires is not None:
            if type(expires) is not int or not 3600 <= expires <= 2_592_000:
                raise ValidationError("DeepSeek expires_after_seconds must be an integer from 3600 to 2592000.")
            fields["expires_after[anchor]"] = "created_at"
            fields["expires_after[seconds]"] = str(expires)
        body = {"data": fields, "files": {"file": (filename, _normalize_binary(data), media_type)}}
        return _file(await self._json("/files", "POST", body=body))

    async def list(self) -> list[ProviderFile]:
        files: list[ProviderFile] = []
        after: str | None = None
        while True:
            query = urlencode({"limit": 1000, **({"after": after} if after else {})})
            payload = await self._json(f"/files?{query}")
            files.extend(_file(dict(item)) for item in payload.get("data") or [])
            cursor = payload.get("last_id")
            if not payload.get("has_more") or not cursor or cursor == after:
                return files
            after = cursor

    async def get(self, file_id: str) -> ProviderFile:
        return _file(await self._json(f"/files/{quote(file_id, safe='')}"))

    async def download(self, file_id: str) -> bytes:
        raise UnsupportedFeatureError("DeepSeek does not allow downloading uploaded files.")

    async def delete(self, file_id: str) -> bool:
        return bool((await self._json(f"/files/{quote(file_id, safe='')}", "DELETE")).get("deleted"))
