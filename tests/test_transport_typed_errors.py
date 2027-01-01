"""Typed transport errors on the streaming response helpers."""
from __future__ import annotations

import json

import httpx
import pytest

from zhivex_ai import ProviderConnectionError, create_openai, to_sse_stream
from zhivex_ai._http import _connection_error
from zhivex_ai.errors import _provider_json_error
from zhivex_ai.types import StreamErrorEvent


async def test_sse_reports_typed_transport_errors():
    async def source():
        yield StreamErrorEvent(error=_connection_error(httpx.ConnectError("private")))
        yield StreamErrorEvent(error=_provider_json_error(json.JSONDecodeError("private", "x", 0)))

    errors = [json.loads(frame.decode().removeprefix("data: "))["error"] async for frame in to_sse_stream(source())]
    assert errors == [
        {"type": "ProviderConnectionError", "message": "Stream failed.", "retryable": True},
        {"type": "ProviderResponseError", "message": "Stream failed.", "retryable": False},
    ]


async def test_streaming_example_maps_connection_errors(monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    from examples.integrations import fastapi_streaming_api as example

    async def fetch(url, **kwargs):
        raise ProviderConnectionError("down")

    provider = create_openai(api_key="test", fetch=fetch)
    monkeypatch.setattr(example, "create_openai", lambda: provider)
    with pytest.raises(fastapi.HTTPException) as caught:
        await example.stream_chat(example.StreamRequest(prompt="hi"))
    assert caught.value.status_code == 503
