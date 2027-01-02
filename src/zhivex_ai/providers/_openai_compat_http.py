"""Shared HTTP helpers for OpenAI-compatible clients."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlencode

from ..errors import ProviderHTTPError, _response_headers


def _parse_json_error(provider_name: str, status_code: int, body: str, *, response: Any = None) -> ProviderHTTPError:
    return ProviderHTTPError(
        f"{provider_name} request failed with status {status_code}.", status_code,
        response_body=body, response_headers=_response_headers(response),
    )


def _request_url(base_url: str, path: str, params: dict[str, Any] | None = None) -> str:
    if not params:
        return f"{base_url}{path}"
    pairs: list[tuple[str, str]] = []
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            pairs.extend((key, str(item)) for item in value if item is not None)
            continue
        pairs.append((key, str(value)))
    query = urlencode(pairs)
    return f"{base_url}{path}" if not query else f"{base_url}{path}?{query}"


# Keep historical pickle paths and module identity.
for _moved in (
    _parse_json_error,
    _request_url,
):
    _moved.__module__ = "zhivex_ai.providers.openai_compat"
del _moved
