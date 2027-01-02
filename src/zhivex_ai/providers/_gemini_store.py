"""Request-level logging control for the Gemini Generate Content API."""

from __future__ import annotations

from typing import Any, cast
from urllib.parse import urlparse

from .._http import Fetcher, ResponseLike
from ..errors import ConfigurationError, ValidationError


def _with_store(body: dict[str, Any], default: bool | None) -> dict[str, Any]:
    store = body.get("store")
    if store is None:
        return body if default is None else {**body, "store": default}
    if not isinstance(store, bool):
        raise ValidationError('Gemini "store" must be a boolean.')
    return body


def _batch_with_store(body: dict[str, Any], default: bool | None) -> dict[str, Any]:
    """Each inline request carries its own store flag; the batch envelope has none."""
    batch = body.get("batch")
    if not isinstance(batch, dict):
        return body
    updated = dict(batch)
    for key in ("inputConfig", "input_config"):
        config = batch.get(key)
        wrapper = config.get("requests") if isinstance(config, dict) else None
        entries = wrapper.get("requests") if isinstance(wrapper, dict) else None
        if not isinstance(config, dict) or not isinstance(wrapper, dict) or not isinstance(entries, list):
            continue
        mapped = [
            {**entry, "request": _with_store(entry["request"], default)}
            if isinstance(entry, dict) and isinstance(entry.get("request"), dict) else entry
            for entry in entries
        ]
        updated[key] = {**config, "requests": {**wrapper, "requests": mapped}}
    return {**body, "batch": updated}


def with_store_default(fetch: Fetcher, default: bool | None) -> Fetcher:
    """Apply the store default to every Generate Content request sent through ``fetch``."""
    if default is not None and not isinstance(default, bool):
        raise ConfigurationError('create_gemini "store" must be True, False or None.')

    async def send(url: str, **kwargs: Any) -> ResponseLike:
        body = kwargs.get("json_body")
        if isinstance(body, dict):
            path = urlparse(url).path
            action = path.rpartition(":")[2]
            if "/publishers/" not in path:
                if action in ("generateContent", "streamGenerateContent"):
                    kwargs["json_body"] = _with_store(body, default)
                elif action == "batchGenerateContent":
                    kwargs["json_body"] = _batch_with_store(body, default)
        return await fetch(url, **kwargs)

    return cast(Fetcher, send)
