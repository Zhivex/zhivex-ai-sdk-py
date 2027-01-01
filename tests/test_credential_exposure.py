"""Provider credentials stay out of repr() output, URLs and HTTP logs."""
from __future__ import annotations

import dataclasses
import importlib
import inspect
import logging
import pkgutil
from typing import Any

import httpx
import pytest

from zhivex_ai import (
    AudioInput,
    HTTPTransport,
    ProviderHTTPError,
    create_anthropic,
    create_azure_openai,
    create_deepseek,
    create_gemini,
    create_kimi,
    create_meta,
    create_openai,
    create_qwen,
    create_vertex,
    create_vllm,
    generate_grounded_text,
    generate_text,
    providers,
    stream_text,
)
from zhivex_ai._http import BufferedResponse
from zhivex_ai.experimental.providers import create_ollama, create_openrouter

SECRET = "synthetic-credential-value"

_CLIENTS = (
    "files", "images", "uploads", "moderations", "batches", "videos", "media", "interactions",
    "containers", "skills", "tokens", "file_search_stores", "responses", "conversations", "formulas", "caches",
)
_MODEL_FACTORIES = ("embedding_model", "transcription_model", "speech_model", "grounded_language_model", "realtime_model")

_PROVIDERS = {
    "openai": (lambda: create_openai(api_key=SECRET), "gpt-5.6-terra"),
    "anthropic": (lambda: create_anthropic(api_key=SECRET), "claude-opus-5"),
    "azure-key": (lambda: create_azure_openai(api_key=SECRET, endpoint="https://example.openai.azure.com"), "gpt-5.6-terra"),
    "azure-entra": (lambda: create_azure_openai(entra_token=SECRET, endpoint="https://example.openai.azure.com"), "gpt-5.6-terra"),
    "gemini": (lambda: create_gemini(api_key=SECRET), "gemini-3.5-flash"),
    "vertex": (lambda: create_vertex(access_token=SECRET, project_id="project"), "gemini-3.5-flash"),
    "vertex-key": (lambda: create_vertex(api_key=SECRET, express_mode=True), "gemini-3.5-flash"),
    "qwen": (lambda: create_qwen(api_key=SECRET), "qwen3.8-max"),
    "kimi": (lambda: create_kimi(api_key=SECRET), "kimi-k2"),
    "deepseek": (lambda: create_deepseek(api_key=SECRET), "deepseek-v4-flash"),
    "meta": (lambda: create_meta(api_key=SECRET), "muse-spark-1.2"),
    "vllm": (lambda: create_vllm(api_key=SECRET), "local-model"),
    "ollama": (lambda: create_ollama(api_key=SECRET), "llama3"),
    "openrouter": (lambda: create_openrouter(api_key=SECRET), "openai/gpt-6.2-sol"),
}


@pytest.mark.parametrize("name", list(_PROVIDERS))
def test_provider_models_and_clients_hide_credentials_in_repr(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GCLOUD_PROJECT", raising=False)
    create, model_id = _PROVIDERS[name]
    provider = create()
    native = getattr(provider, "native", provider)
    built: list[Any] = [provider, native, native.language_model(model_id)]
    attempts = [(getattr(native, factory), (model_id,)) for factory in _MODEL_FACTORIES if hasattr(native, factory)]
    attempts += [(getattr(native, client), ()) for client in _CLIENTS if hasattr(native, client)]
    for factory, args in attempts:
        try:
            built.append(factory(*args))
        except Exception:  # noqa: BLE001 - unsupported resources vary per provider
            continue
    for item in built:
        assert SECRET not in repr(item), type(item).__name__
        assert SECRET not in str(item), type(item).__name__


def test_every_provider_dataclass_excludes_credential_fields_from_repr() -> None:
    checked = 0
    for module_info in pkgutil.iter_modules(providers.__path__):
        module = importlib.import_module(f"{providers.__name__}.{module_info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__ or not dataclasses.is_dataclass(cls):
                continue
            for item in dataclasses.fields(cls):
                if item.name in {"api_key", "access_token", "entra_token", "entra_token_provider", "headers"}:
                    checked += 1
                    assert not item.repr, f"{cls.__name__}.{item.name} is exposed in repr()"
    assert checked > 30


def test_credential_attribute_remains_readable() -> None:
    model = create_gemini(api_key=SECRET).native.language_model("gemini-3.5-flash")
    assert model.api_key == SECRET  # type: ignore[attr-defined]


async def test_gemini_key_is_absent_from_httpx_logs(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[httpx.Request] = []
    payload = {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.params.get("alt") == "sse":
            return httpx.Response(200, text='data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}\n\n')
        return httpx.Response(200, json=payload)

    caplog.set_level(logging.DEBUG)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = create_gemini(api_key=SECRET, fetch=HTTPTransport(client=client))("gemini-3.5-flash")
        first = await generate_text(model=model, prompt="hi")
        await generate_text(model=model, messages=first.messages)
        streamed = await stream_text(model=model, prompt="hi").collect()

    assert streamed.text == "ok"
    assert len(seen) == 3
    assert str(seen[2].url).endswith(":streamGenerateContent?alt=sse")
    for request in seen:
        assert SECRET not in str(request.url)
        assert request.headers["x-goog-api-key"] == SECRET
    assert "HTTP Request" in caplog.text
    assert SECRET not in caplog.text


_GEMINI_CALLS = {
    "embedding": lambda p: p.embedding_model("gemini-embedding-2").embed(["a"]),
    "embedding-batch": lambda p: p.embedding_model("gemini-embedding-2").embed(["a", "b"]),
    "grounded": lambda p: generate_grounded_text(model=p.grounded_language_model("gemini-3.5-flash"), prompt="hi"),
    "speech": lambda p: p.native.speech_model("gemini-2.5-flash-preview-tts").generate_speech(input="hi"),
    "transcription": lambda p: p.native.transcription_model("gemini-3.5-flash").transcribe(audio=AudioInput(data=b"abc", media_type="audio/wav")),
    "files-upload": lambda p: p.files().upload(data=b"abc", filename="a.pdf"),
    "files-list": lambda p: p.files().list(),
    "files-get": lambda p: p.files().get("files/a"),
    "files-delete": lambda p: p.files().delete("files/a"),
    "tokens": lambda p: p.tokens().count(model_id="gemini-3.5-flash", prompt="hi"),
    "stores-list": lambda p: p.file_search_stores().list(page_size=5),
    "stores-delete": lambda p: p.file_search_stores().delete("fileSearchStores/a", force=True),
    "stores-upload": lambda p: p.file_search_stores().upload(file_search_store_name="fileSearchStores/a", data=b"abc", filename="a.pdf"),
    "stores-documents": lambda p: p.file_search_stores().list_documents(file_search_store_name="fileSearchStores/a", page_size=5),
    "images": lambda p: p.images().generate(prompt="draw", model="gemini-3.1-flash-image"),
    "imagen": lambda p: p.images().generate(prompt="draw", model="imagen-4.0-generate-001"),
    "videos": lambda p: p.videos().generate(model="veo-3.1-fast-generate-preview", prompt="video"),
    "videos-operation": lambda p: p.videos().get_operation("operations/a"),
    "videos-download": lambda p: p.videos().download("files/a:download?alt=media"),
    "media": lambda p: p.media().generate_music(prompt="song"),
    "batches": lambda p: p.batches().list(limit=5),
    "interactions": lambda p: p.interactions().create({"model": "gemini-3.5-flash", "input": "hi"}),
    "interactions-get": lambda p: p.interactions().retrieve("int-1"),
    "caches": lambda p: p.caches().list(page_size=5),
    "browser-token": lambda p: p.realtime_model("gemini-live-2.5-flash").create_browser_token(),
}


def _recording_fetch(seen: list[tuple[str, dict[str, str]]]):
    async def fetch(url: str, *, headers: dict[str, str], **_: Any) -> BufferedResponse:
        seen.append((url, dict(headers)))
        return BufferedResponse(status_code=400, body_bytes=b"{}")
    return fetch


@pytest.mark.parametrize("name", list(_GEMINI_CALLS))
async def test_gemini_clients_send_key_in_header(name: str) -> None:
    seen: list[tuple[str, dict[str, str]]] = []
    provider = create_gemini(api_key=SECRET, fetch=_recording_fetch(seen))
    with pytest.raises(ProviderHTTPError):
        await _GEMINI_CALLS[name](provider)
    url, headers = seen[0]
    assert SECRET not in url
    assert "&" not in url.split("?", 1)[0]
    assert headers["x-goog-api-key"] == SECRET


async def test_gemini_key_is_not_sent_to_caller_supplied_urls() -> None:
    seen: list[tuple[str, dict[str, str]]] = []
    provider = create_gemini(api_key=SECRET, fetch=_recording_fetch(seen), auth_token_url="https://tokens.example/mint")
    for call in (
        provider.videos().download("https://storage.example/video.mp4"),
        provider.videos().get_operation("https://storage.example/operation"),
        provider.realtime_model("gemini-live-2.5-flash").create_browser_token(),
    ):
        with pytest.raises(ProviderHTTPError):
            await call
    assert all("x-goog-api-key" not in headers for _, headers in seen)


class _Stop(Exception):
    pass


async def test_gemini_realtime_sends_key_in_header() -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    async def connect(url: str, headers: dict[str, str], options: Any) -> Any:
        seen.append((url, headers))
        raise _Stop

    for overrides in ({}, {"realtime_url": "wss://proxy.example/live"}):
        provider = create_gemini(api_key=SECRET, realtime_connection_factory=connect, **overrides)
        with pytest.raises(_Stop):
            await provider.realtime_model("gemini-3.1-flash-live-preview").connect()
    assert SECRET not in seen[0][0]
    assert seen[0][1]["x-goog-api-key"] == SECRET
    assert "x-goog-api-key" not in seen[1][1]
