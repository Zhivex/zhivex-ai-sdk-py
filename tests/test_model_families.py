"""Offline contracts for late-December models and family-based fallbacks."""

import json
import pickle
from datetime import date
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, ConfigDict

from zhivex_ai import (
    ConfigurationError,
    ImagePart,
    ModelCatalogEntry,
    ReasoningConfig,
    RealtimeSessionConfig,
    ToolExecutionResult,
    UnsupportedFeatureError,
    create_anthropic,
    create_kimi,
    create_meta,
    create_openai,
    create_qwen,
    generate_grounded_text,
    generate_object,
    generate_text,
    stream_object,
    stream_text,
    tool,
    user,
)
from zhivex_ai._http import BufferedResponse
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.errors import ValidationError, ZhivexAIError
from zhivex_ai.providers._model_families import (
    gpt6_base, gpt6_kind, is_gpt6_family, is_kimi_k3_family, is_later_claude, is_later_gemini,
)
from zhivex_ai.types import ModelGenerateInput
from scripts.check_catalog_freshness import retirement_alerts
from tests.test_gemini_4 import client, json_response, segment
from tests.test_realtime import FakeRealtimeConnection


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str


def lookup_tools(calls):
    return {"lookup": tool(name="lookup", schema=Answer, execute=lambda arg: calls.append(arg.value) or "found")}


def responses(text="ok"):
    return json_response({"status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]},
    ]})


def chat(text="ok"):
    return json_response({"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]})


def claude(*content, reason="end_turn"):
    return json_response({"content": list(content) or [{"type": "text", "text": "ok"}], "stop_reason": reason})


def claude_stream(reason, *blocks):
    events = []
    for index, block in enumerate(blocks):
        if block["type"] == "text":
            events += [("content_block_start", {"index": index, "content_block": {"type": "text", "text": ""}})]
            middle = len(block["text"]) // 2
            for chunk in (block["text"][:middle], block["text"][middle:]):
                events.append(("content_block_delta", {"index": index, "delta": {"type": "text_delta", "text": chunk}}))
        elif block["type"] == "tool_use":
            events += [
                ("content_block_start", {"index": index, "content_block": {**block, "input": {}}}),
                ("content_block_delta", {"index": index, "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}}),
            ]
        else:
            events.append(("content_block_start", {"index": index, "content_block": block}))
        events.append(("content_block_stop", {"index": index}))
    events += [("message_delta", {"delta": {"stop_reason": reason}}), ("message_stop", {})]
    return BufferedResponse(200, "".join(f"event: {e}\ndata: {json.dumps(p)}\n\n" for e, p in events).encode())


CALL = {"type": "tool_use", "id": "call-1", "name": "lookup", "input": {"value": "a"}}
THINKING = {"type": "thinking", "thinking": "", "signature": "signed"}


def test_family_matching_keeps_older_models_apart():
    assert gpt6_base("gpt-6.2-sol-2026-11-17") == "gpt-6.2-sol"
    assert gpt6_base("gpt-6.2-solar") is None
    assert all(map(is_gpt6_family, ["gpt-6.4-nova", "gpt-7", "GPT-6.2-cyber"]))
    assert not any(map(is_gpt6_family, ["gpt-6.1-sol", "gpt-5.6", "gpt-oss-120b", "custom"]))
    assert [gpt6_kind(m) for m in ("gpt-6.4-nova-2027-02-01", "gpt-6.2-sol-healthcare", "gpt-6.3-astra-law")] == [
        "general", "domain", "domain"]
    assert {gpt6_kind(m) for m in ("gpt-6.2-cyber", "gpt-6.4-cyber", "gpt-6.3-astra-finance", "gpt-6.4-nova-law")} == {
        "restricted"}
    assert all(map(is_kimi_k3_family, ["kimi-k3.2-flash", "kimi-k4"]))
    assert not any(map(is_kimi_k3_family, ["kimi-k2.6", "moonshot-v1-8k"]))
    assert all(map(is_later_claude, ["claude-opus-5-6", "claude-fable-5-3", "claude-haiku-6"]))
    assert not any(map(is_later_claude, ["claude-opus-5-5", "claude-fable-5-2", "claude-opus-5-20260801", "claude-3-opus"]))
    assert all(map(is_later_gemini, ["gemini-lithium", "gemini-4.5-nova", "models/gemini-5"]))
    assert not any(map(is_later_gemini, ["gemini-2.5-flash", "gemini-pro", "gemini-exp-1206", "gemma-4", "custom", "gemini-embedding-2", "gemini-5-tts", "gemini-nano-banana-3"]))


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_helium_thinking_and_continuation(host):
    fetch = AsyncMock(side_effect=[
        json_response(segment("a", "CONTINUATION", "next")), json_response(segment("b", "STOP")),
    ])
    model = client(host, fetch)("gemini-helium")
    result = await generate_text(model=model, prompt="q", max_tokens=100_000, reasoning=ReasoningConfig(effort="minimal"))
    assert result.text == "ab"
    first, second = (call.kwargs["json_body"] for call in fetch.await_args_list)
    assert first["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "MINIMAL"
    assert second["continuationToken"] == "next"
    if host == "vertex":
        assert "/v1beta1/" in fetch.await_args.args[0]
        with pytest.raises(ConfigurationError, match="global, or us"):
            client(host, fetch, location="eu")("gemini-helium")


@pytest.mark.parametrize("host", ["gemini", "vertex"])
@pytest.mark.parametrize("model_id", ["gemini-lithium", "gemini-4.5-nova"])
async def test_unprofiled_gemini_forwards_thinking_level(host, model_id):
    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    model = client(host, fetch)(model_id)
    await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(effort="high"))
    assert fetch.await_args.kwargs["json_body"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "high"}
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(effort="none"))
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=client(host, fetch)("gemini-2.5-flash"), prompt="q", reasoning=ReasoningConfig(effort="high"))


async def test_vertex_live_translate():
    connection = FakeRealtimeConnection([])
    provider = client("vertex", AsyncMock(), realtime_connection_factory=AsyncMock(return_value=connection))
    model = provider.realtime_model("gemini-4-live-translate")
    session = await model.connect(RealtimeSessionConfig(translation_target_language_code="es"))
    try:
        setup = connection.sent[0]["setup"]
        assert setup["model"].endswith("/locations/global/publishers/google/models/gemini-4-live-translate")
        assert setup["generationConfig"]["translationConfig"] == {"targetLanguageCode": "es"}
        with pytest.raises(UnsupportedFeatureError):
            await session.send_tool_result(ToolExecutionResult(tool_call_id="a", tool_name="lookup", output="ok"))
    finally:
        await session.aclose()


@pytest.mark.parametrize("model_id", ["kimi-k3.2-flash", "kimi-k4"])
async def test_kimi_family_uses_reasoning_effort(model_id):
    fetch = AsyncMock(return_value=chat())
    provider = create_kimi(api_key="test", fetch=fetch)
    await generate_text(model=provider(model_id), prompt="q", reasoning=ReasoningConfig(effort="medium"))
    body = fetch.await_args.kwargs["json_body"]
    assert body["reasoning_effort"] == "medium" and "thinking" not in body
    with pytest.raises(ZhivexAIError):
        await generate_text(model=provider("kimi-k3.1-pro"), prompt="q", reasoning=ReasoningConfig(effort="medium"))


@pytest.mark.parametrize("model_id", ["claude-opus-5-6", "claude-sonnet-5-6", "claude-opus-6"])
async def test_later_claude_request_contract(model_id):
    fetch = AsyncMock(return_value=claude())
    provider = create_anthropic(api_key="test", fetch=fetch)
    model = provider.native.language_model(model_id)
    await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(effort="high"),
                        provider_options={"tools": [{"type": "web_fetch_20260318", "name": "web_fetch"}]})
    body = fetch.await_args.kwargs["json_body"]
    assert body["thinking"] == {"type": "adaptive"} and body["tools"][0]["name"] == "web_fetch"
    for invalid in (
        {"tool_choice": "required"},
        {"reasoning": ReasoningConfig(effort="none")},
        {"provider_options": {"tools": [{"type": "computer_20251124", "name": "computer"}]}},
        {"provider_options": {"thinking": {"type": "between_tools"}}},
    ):
        with pytest.raises(UnsupportedFeatureError):
            await model.generate(ModelGenerateInput(messages=[user("q")], **invalid))
    with pytest.raises(UnsupportedFeatureError):
        await provider.native.messages().create({"model": model_id, "tool_choice": {"type": "any"}})
    fetch.assert_awaited_once()


async def test_claude_56_advisors():
    fetch = AsyncMock(return_value=claude())
    messages = create_anthropic(api_key="test", fetch=fetch).native.messages()

    def request(model, advisor):
        return messages.create({"model": model, "tools": [{"type": "advisor_20260301", "name": "advisor", "model": advisor}]})

    await request("claude-opus-5-6", "claude-fable-5-2")
    await request("claude-sonnet-5-6", "claude-sonnet-5-6")
    for model, advisor in (("claude-opus-5-6", "claude-sonnet-5-6"), ("claude-sonnet-5-6", "claude-sonnet-5-5")):
        with pytest.raises(UnsupportedFeatureError):
            await request(model, advisor)


@pytest.mark.parametrize("streaming", [False, True])
async def test_claude_56_runs_tools_only_after_tool_use(streaming):
    def reply(reason, *blocks):
        return claude_stream(reason, *blocks) if streaming else claude(*blocks, reason=reason)

    async def run(model, calls):
        options = dict(model=model, prompt="q", tools=lookup_tools(calls), max_steps=2)
        return await stream_text(**options).collect() if streaming else await generate_text(**options)

    calls = []
    fetch = AsyncMock(side_effect=[reply("tool_use", THINKING, CALL), reply("end_turn", {"type": "text", "text": "done"})])
    model = create_anthropic(api_key="test", fetch=fetch)("claude-opus-5-6")
    assert (await run(model, calls)).text == "done"
    assert calls == ["a"]
    replay = fetch.await_args.kwargs["json_body"]["messages"][1]["content"]
    assert replay[0] == THINKING and replay[1]["type"] == "tool_use"

    for reason, expected in (("max_tokens", "length"), ("schema_enforcement_failed", "error")):
        fetch.side_effect = [reply(reason, THINKING, CALL)]
        result = await run(model, calls)
        assert calls == ["a"]
        assert (result.finish_reason, result.provider_finish_reason) == (expected, reason)
        assert "signed" in repr(result.messages)


@pytest.mark.parametrize("streaming", [False, True])
async def test_claude_56_structured_output_uses_last_block(streaming):
    def reply(reason, *blocks):
        return claude_stream(reason, *blocks) if streaming else claude(*blocks, reason=reason)

    async def run(model):
        options = dict(model=model, prompt="q", schema=Answer)
        return await stream_object(**options).collect() if streaming else await generate_object(**options)

    output = {"type": "text", "text": '{"value":"ok"}'}
    fetch = AsyncMock(side_effect=[
        reply("end_turn", {"type": "text", "text": "Let me check."}, output),
        reply("schema_enforcement_failed", output),
    ])
    model = create_anthropic(api_key="test", fetch=fetch)("claude-sonnet-5-6")
    assert (await run(model)).object == Answer(value="ok")
    with pytest.raises(ZhivexAIError):
        await run(model)


@pytest.mark.parametrize("model_id", ["gpt-6.2-cyber", "gpt-6.4-cyber", "gpt-6.3-astra-finance"])
async def test_specialized_gpt6_keeps_structured_output_without_tools(model_id):
    fetch = AsyncMock(side_effect=[responses('{"value":"ok"}'), responses()])
    provider = create_openai(api_key="test", fetch=fetch)
    model = provider(model_id)
    assert model.capabilities.structured_output
    assert not (model.capabilities.tools or model.capabilities.vision or model.capabilities.web_search)
    assert (await generate_object(model=model, prompt="q", schema=Answer)).object == Answer(value="ok")
    assert fetch.await_args.kwargs["json_body"]["text"]["format"]["type"] == "json_schema"
    native = provider.native.language_model(model_id)
    access = {"access_programs": {"cyber": "daybreak_red"}}
    await generate_text(model=native, prompt="q", provider_options=access, reasoning=ReasoningConfig(effort="high"))
    assert fetch.await_args.kwargs["json_body"]["access_programs"] == access["access_programs"]
    for invalid in (
        {"tools": lookup_tools([])},
        {"provider_options": {"tools": [{"type": "web_search"}]}},
        {"provider_options": {"api_mode": "chat"}},
        {"messages": [user([ImagePart(image="data:image/png;base64,AAAA")])]},
    ):
        with pytest.raises(UnsupportedFeatureError):
            await native.generate(ModelGenerateInput(**{"messages": [user("q")], **invalid}))
    with pytest.raises(UnsupportedFeatureError):
        await generate_grounded_text(model=provider.grounded_language_model(model_id), prompt="q")
    assert fetch.await_count == 2


@pytest.mark.parametrize("model_id", ["gpt-6.3-astra-healthcare", "gpt-6.2-astra-healthcare", "gpt-6.2-sol-healthcare", "gpt-6.1-terra-healthcare",
                         "gpt-6.3-astra-law", "gpt-6.2-astra-law", "gpt-6.4-nova"])
async def test_gpt6_family_keeps_tools_and_structured_output(model_id):
    calls = []
    fetch = AsyncMock(side_effect=[
        json_response({"status": "completed", "output": [
            {"type": "function_call", "id": "fc", "call_id": "c1", "name": "lookup", "arguments": '{"value":"a"}'},
        ]}),
        responses("done"),
        responses('{"value":"ok"}'),
    ])
    provider = create_openai(api_key="test", fetch=fetch)
    model = provider(model_id)
    assert model.capabilities.web_search and not model.capabilities.audio_input
    result = await generate_text(model=model, prompt="q", tools=lookup_tools(calls), max_steps=2,
                                 reasoning=ReasoningConfig(effort="high"))
    assert (result.text, calls) == ("done", ["a"])
    assert fetch.await_args.args[0].endswith("/responses")
    assert (await generate_object(model=model, prompt="q", schema=Answer)).object == Answer(value="ok")
    if model_id != "gpt-6.4-nova":
        with pytest.raises(UnsupportedFeatureError):
            await generate_text(model=provider.native.language_model(model_id), prompt="q", provider_options={"api_mode": "chat"})


async def test_gpt_live_12_session():
    fetch = AsyncMock(return_value=json_response({"id": "session"}))
    await create_openai(api_key="test", fetch=fetch).native.live().create(
        session={"model": "gpt-live-1.2"}, transport={"type": "webrtc", "sdp": "offer"})
    assert fetch.await_args.kwargs["json_body"]["session"]["model"] == "gpt-live-1.2"


async def test_qwen4_open_model_uses_qwen4_route():
    fetch = AsyncMock(return_value=chat('{"value":"ok"}'))
    model = create_qwen(api_key="test", fetch=fetch)("qwen4-35b-a3b")
    result = await generate_object(model=model, prompt="q", schema=Answer, reasoning=ReasoningConfig(effort="high"))
    assert result.object == Answer(value="ok")
    body = fetch.await_args.kwargs["json_body"]
    assert body["preserve_thinking"] is True and body["reasoning_effort"] == "high"


@pytest.mark.parametrize("model_id", ["muse-wonder-1.0", "muse-ember-1.1", "muse-ember-1.0"])
async def test_new_muse_models(model_id):
    fetch = AsyncMock(return_value=chat())
    result = await generate_text(model=create_meta(api_key="test", fetch=fetch)(model_id), prompt="q",
                                 reasoning=ReasoningConfig(effort="high"))
    assert result.text == "ok" and fetch.await_args.kwargs["json_body"]["model"] == model_id


def test_retirement_dates():
    find = default_model_catalog.find
    assert find("qwen", "qwen3-coder-plus").availability == "retired"
    plus = find("qwen", "qwen3.5-plus")
    assert (plus.availability, plus.retirement_date, plus.replacement_model_id) == ("deprecated", "2027-01-19", "qwen3.8-flash")
    assert find("azure-openai", "gpt-image-2").retirement_date == "2027-03-01"
    assert find("openai", "gpt-image-2").retirement_date == "2027-02-10"
    assert find("deepseek", "deepseek-chat").replacement_model_id == "deepseek-flash"
    assert pickle.loads(pickle.dumps(plus)) == plus
    assert ModelCatalogEntry("custom", "v1").retirement_date is None
    with pytest.raises(ValidationError):
        ModelCatalogEntry("custom", "v1", retirement_date="soon")
    alerts = retirement_alerts(default_model_catalog, as_of=date(2027, 1, 1), providers={"openai"})
    assert [(a["model_id"], a["status"]) for a in alerts] == [("gpt-4o-mini", "upcoming"), ("gpt-realtime", "upcoming")]
