"""Offline regressions for current DeepSeek, Gemini, Qwen, Claude, OpenRouter, Ollama and vLLM contracts."""

from unittest.mock import AsyncMock

import pytest

from tests.test_deepseek_responses_tools import answer, deepseek
from tests.test_gemini_4 import client, json_response, segment, sse
from tests.test_model_families import chat, claude, lookup_tools, responses
from tests.test_realtime import FakeRealtimeConnection
from zhivex_ai import (
    AudioFrame,
    FilePart,
    ModelMessage,
    ReasoningConfig,
    RealtimeSessionConfig,
    ToolChoiceName,
    UnsupportedFeatureError,
    create_anthropic,
    create_deepseek,
    create_qwen,
    create_vllm,
    generate_text,
    hosted_tool,
    stream_text,
)
from zhivex_ai.errors import ValidationError
from zhivex_ai.experimental import create_ollama, create_openrouter
from zhivex_ai.providers._model_families import is_later_deepseek, is_qwen4_family
from zhivex_ai.types import ModelGenerateInput


def body(fetch):
    return fetch.await_args.kwargs["json_body"]


def attach(part):
    return [ModelMessage(role="user", parts=[part])]


def test_family_matching():
    assert all(map(is_later_deepseek, ["deepseek-v5", "deepseek-v4.2-pro", "deepseek-pro", "deepseek-flash-lite"]))
    assert not any(map(is_later_deepseek, ["deepseek-v4-pro", "deepseek-v3.2", "deepseek-chat", "deepseek-ocr", "deepseek-r1", "custom"]))
    assert all(map(is_qwen4_family, ["qwen4-plus", "qwen4.5-max", "qwen5-flash-2027-03-01"]))
    assert not any(map(is_qwen4_family, ["qwen3.8-max", "qwen4-omni-flash", "qwen4-tts", "qwen-plus", "custom"]))


@pytest.mark.parametrize("model_id", ["deepseek-flash", "deepseek-v4-pro", "deepseek-v5"])
@pytest.mark.parametrize("choice", ["auto", "none"])
async def test_deepseek_keeps_thinking_with_unforced_tools(model_id, choice):
    fetch = AsyncMock(return_value=chat())
    model = create_deepseek(api_key="test", fetch=fetch)(model_id)
    await generate_text(model=model, prompt="q", tools=lookup_tools([]), tool_choice=choice)
    assert "thinking" not in body(fetch) and body(fetch)["tool_choice"] == choice
    await generate_text(model=model, prompt="q", tools=lookup_tools([]), tool_choice=choice,
                        reasoning=ReasoningConfig(effort="minimal"))
    assert body(fetch)["reasoning_effort"] == "low"
    await generate_text(model=model, prompt="q", tools=lookup_tools([]), tool_choice="required")
    assert body(fetch)["thinking"] == {"type": "disabled"}


async def test_deepseek_options_and_limits():
    fetch = AsyncMock(return_value=chat())
    native = create_deepseek(api_key="test", fetch=fetch).native
    model = native.language_model("deepseek-v4-pro")
    await model.generate(ModelGenerateInput(provider_options={"reasoning_effort": "none"}))
    assert body(fetch)["thinking"] == {"type": "disabled"} and "reasoning_effort" not in body(fetch)
    await model.generate(ModelGenerateInput(provider_options={"tool_choice": "auto"}))
    assert "thinking" not in body(fetch)
    with pytest.raises(ValidationError, match="393216"):
        await model.generate(ModelGenerateInput(max_tokens=400_000))
    later = native.language_model("deepseek-v5")
    search = {"s": hosted_tool(name="s", type="deepseek_web_search", provider="deepseek")}
    await later.generate(ModelGenerateInput(tools=search, max_tokens=400_000, provider_options={"top_p": 0.9}))
    assert body(fetch)["tools"] == [{"type": "deepseek_web_search"}] and "thinking" not in body(fetch)
    assert later.capabilities.vision and later.capabilities.files
    assert not model.capabilities.files


async def test_deepseek_file_inputs():
    fetch = AsyncMock(return_value=chat())
    model = create_deepseek(api_key="test", fetch=fetch)("deepseek-flash")
    await generate_text(model=model, messages=attach(FilePart(file_id="file-api-1")))
    assert body(fetch)["messages"][0]["content"] == [{"type": "file", "file_id": "file-api-1"}]
    await generate_text(model=model, messages=attach(FilePart(data="AA==", media_type="image/png", filename="a.png")))
    assert body(fetch)["messages"][0]["content"] == [
        {"type": "file", "file_data": "data:image/png;base64,AA==", "filename": "a.png"}]
    with pytest.raises(UnsupportedFeatureError, match="file_id"):
        await generate_text(model=model, messages=attach(FilePart(data="AA==", media_type="application/pdf")))


async def test_deepseek_files_client():
    stored = {"id": "file-api-1", "filename": "a.pdf", "bytes": 3, "purpose": "text_recognition"}
    fetch = AsyncMock(side_effect=[json_response(p) for p in (
        stored, stored,
        {"data": [stored], "has_more": True, "last_id": "file-api-1"},
        {"data": [{**stored, "id": "file-api-2"}], "has_more": False},
        stored, {"deleted": True},
    )])
    files = create_deepseek(api_key="test", base_url="https://api.deepseek.com/beta", fetch=fetch).files()
    uploaded = await files.upload(data=b"pdf", filename="a.pdf")
    assert uploaded.id == "file-api-1" and uploaded.downloadable is False
    assert fetch.await_args.args[0] == "https://api.deepseek.com/files"
    assert fetch.await_args.kwargs["body"]["data"] == {"purpose": "text_recognition"}
    await files.upload(data=b"txt", filename="a.txt", metadata={"expires_after_seconds": 3600})
    assert fetch.await_args.kwargs["body"]["data"] == {
        "purpose": "user_data", "expires_after[anchor]": "created_at", "expires_after[seconds]": "3600"}
    assert [item.id for item in await files.list()] == ["file-api-1", "file-api-2"]
    assert "after=file-api-1" in fetch.await_args.args[0]
    assert (await files.get("file-api-1")).size_bytes == 3
    assert await files.delete("file-api-1")
    assert fetch.await_args.kwargs["method"] == "DELETE"
    with pytest.raises(UnsupportedFeatureError):
        await files.download("file-api-1")
    with pytest.raises(ValidationError):
        await files.upload(data=b"x", filename="a.pdf", purpose="batch")
    with pytest.raises(ValidationError):
        await files.upload(data=b"x", filename="a.pdf", metadata={"expires_after_seconds": 5})


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_hydrogen_long_decode(host):
    fetch = AsyncMock(side_effect=[
        json_response(segment("a", "CONTINUATION", "next")), json_response(segment("b", "STOP")),
    ])
    result = await generate_text(model=client(host, fetch)("gemini-4-hydrogen"), prompt="q", max_tokens=100_000)
    assert result.text == "ab" and result.finish_reason == "stop"
    assert body(fetch)["continuationToken"] == "next"


@pytest.mark.parametrize("model_id", ["qwen4-max", "qwen4-35b-a3b", "qwen4-plus"])
async def test_qwen4_pdf_input(model_id):
    url = "https://example.com/a.pdf"
    fetch = AsyncMock(return_value=responses())
    model = create_qwen(api_key="test", fetch=fetch).native.language_model(model_id)
    await generate_text(model=model, messages=attach(FilePart(url=url)))
    assert body(fetch)["input"][0]["content"] == [{"type": "input_file", "file_url": url}]
    fetch.return_value = chat()
    await generate_text(model=model, messages=attach(FilePart(url=url, media_type="application/pdf")), max_tokens=100)
    assert body(fetch)["messages"][0]["content"] == [{"type": "file", "file": {"file_url": url}}]
    inline = attach(FilePart(data="AA==", media_type="application/pdf", filename="a.pdf"))
    await generate_text(model=model, messages=inline)
    assert fetch.await_args.args[0].endswith("/chat/completions")
    assert body(fetch)["messages"][0]["content"] == [
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,AA==", "filename": "a.pdf"}}]
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=model, messages=inline, provider_options={"api_mode": "responses"})


async def test_unprofiled_qwen4_leaves_upper_limits_to_provider():
    fetch = AsyncMock(return_value=chat())
    model = create_qwen(api_key="test", fetch=fetch)("qwen4.5-max")
    await generate_text(model=model, prompt="q", max_tokens=500_000, reasoning=ReasoningConfig(budget_tokens=300_000))
    assert body(fetch)["thinking_budget"] == 300_000 and body(fetch)["preserve_thinking"] is True


async def test_haiku_55_can_disable_thinking():
    fetch = AsyncMock(return_value=claude())
    model = create_anthropic(api_key="test", fetch=fetch).native.language_model("claude-haiku-5-5")
    await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(effort="none"))
    assert body(fetch)["thinking"] == {"type": "disabled"}
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=model, prompt="q", provider_options={
            "thinking": {"type": "disabled"}, "output_config": {"effort": "max"}})


@pytest.mark.parametrize("base_url,key,expected", [
    ("https://ollama.com/v1", None, "cloud"),
    ("https://ollama.com/v1", "explicit", "explicit"),
    ("http://ollama.com/v1", None, "ollama"),
    ("http://localhost:11434/v1", None, "ollama"),
])
async def test_ollama_environment_key_only_reaches_cloud(monkeypatch, base_url, key, expected):
    monkeypatch.setenv("OLLAMA_API_KEY", "cloud")
    fetch = AsyncMock(return_value=responses())
    model = create_ollama(api_key=key, base_url=base_url, fetch=fetch).native.language_model("m")
    await generate_text(model=model, prompt="q")
    assert fetch.await_args.kwargs["headers"]["authorization"] == f"Bearer {expected}"


async def test_ollama_tool_choice():
    fetch = AsyncMock(return_value=responses())
    model = create_ollama(fetch=fetch).native.language_model("m")
    await generate_text(model=model, prompt="q", tools=lookup_tools([]), tool_choice="auto")
    assert "tools" in body(fetch) and not {"tool_choice", "parallel_tool_calls"} & body(fetch).keys()
    await generate_text(model=model, prompt="q", tools=lookup_tools([]), tool_choice="none")
    assert "tools" not in body(fetch)
    for choice in ("required", ToolChoiceName("lookup")):
        with pytest.raises(UnsupportedFeatureError):
            await generate_text(model=model, prompt="q", tools=lookup_tools([]), tool_choice=choice)


async def test_openrouter_sol_respects_explicit_routing():
    fetch = AsyncMock(return_value=chat("{}"))
    model = create_openrouter(api_key="test", fetch=fetch).native.language_model("openai/gpt-6.2-sol")
    await model.generate(ModelGenerateInput(provider_options={
        "response_format": {"type": "json_object"}, "provider": {"require_parameters": False}}))
    assert body(fetch)["provider"] == {"require_parameters": False}


async def test_vllm_budget_and_streamed_reasoning():
    fetch = AsyncMock(return_value=responses())
    model = create_vllm(fetch=fetch)("m")
    await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(budget_tokens=512))
    assert body(fetch)["thinking_token_budget"] == 512 and "reasoning" not in body(fetch)
    delta = {"type": "response.reasoning_text.delta", "delta": "hmm"}
    fetch.return_value = sse(delta, {"type": "response.completed", "response": {"status": "completed"}})
    events = [event async for event in stream_text(model=model, prompt="q").event_stream()]
    assert any(getattr(event, "data", None) == delta for event in events)


async def test_vllm_realtime_utterances_and_limits():
    connection = FakeRealtimeConnection([])

    async def connect(url, headers, options):
        return connection

    model = create_vllm(realtime_connection_factory=connect).realtime_model("asr")
    assert not model.capabilities.realtime_tools and not model.capabilities.realtime_browser_tokens
    with pytest.raises(UnsupportedFeatureError):
        await model.create_browser_token()
    with pytest.raises(UnsupportedFeatureError):
        await model.connect(RealtimeSessionConfig(voice="alloy"))
    session = await model.connect(RealtimeSessionConfig(provider_options={"language": "es"}))
    for final in (False, True, True):
        await session.send_audio(AudioFrame(data=b"\x00\x01", media_type="audio/pcm", is_final=final))
    assert [event.get("final", event["type"]) for event in connection.sent] == [
        "session.update", False, "input_audio_buffer.append", "input_audio_buffer.append", True,
        False, "input_audio_buffer.append", True]
    assert connection.sent[0] == {"type": "session.update", "model": "asr", "language": "es"}
    await session.update(provider_options={"prompt": "names"})
    assert connection.sent[-1] == {"type": "session.update", "model": "asr", "prompt": "names"}
    with pytest.raises(UnsupportedFeatureError):
        await session.send_text("hi")
    with pytest.raises(ValidationError):
        await session.send_audio(AudioFrame(data=b"\x00\x01", media_type="audio/pcm", sample_rate_hz=24000))
    await session.aclose()


async def test_deepseek_responses_file_inputs_and_reasoning_rules():
    provider, http = deepseek(*[answer()] * 3)
    model = provider("deepseek-flash")
    await generate_text(model=model, messages=attach(FilePart(file_id="file-api-1")))
    assert http.last["json"]["input"][0]["content"] == [{"type": "input_file", "file_id": "file-api-1"}]
    await generate_text(model=model, messages=attach(FilePart(data="AA==", media_type="image/png", filename="a.png")))
    assert http.last["json"]["input"][0]["content"] == [
        {"type": "input_image", "image_url": "data:image/png;base64,AA=="}]
    await generate_text(model=provider("deepseek-v4-pro"), prompt="q", tools=lookup_tools([]), tool_choice="auto",
                        reasoning=ReasoningConfig(effort="low"))
    assert http.last["json"]["reasoning"] == {"effort": "low"}
    with pytest.raises(ValidationError, match="393216"):
        await generate_text(model=model, prompt="q", max_tokens=400_000)
