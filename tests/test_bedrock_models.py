"""Offline contracts for model-aware Bedrock routes."""

import json
from unittest.mock import AsyncMock

import pytest

from tests.test_agent_safety_hardening import LEAK, SECRET, redacting
from tests.test_gemini_4 import json_response, sse
from tests.test_model_families import THINKING, Answer, chat, claude, lookup_tools
from tests.test_vertex_partner_models import FUNCTION, REASONING, REPLAYED, body, message, payload, reply, run, url, vertex
from zhivex_ai import (
    Agent,
    ConfigurationError,
    ImagePart,
    ReasoningConfig,
    ToolChoiceName,
    UnsupportedFeatureError,
    create_anthropic,
    generate_object,
    generate_text,
    run_agent,
    stream_agent,
    stream_object,
    tool,
    user,
)
from zhivex_ai._http import BufferedResponse
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.errors import ProviderHTTPError, ValidationError
from zhivex_ai.types import ModelMessage, TextPart, ToolCall, ToolCallPart, ToolExecutionResult, ToolResultPart, ToolExecutionError
from zhivex_ai.experimental import create_bedrock
from zhivex_ai.providers._bedrock_profiles import base_model_id, bedrock_profile

CLAUDE = "global.anthropic.claude-opus-5-6"
GPT = "global.openai.gpt-6.3-astra"
KIMI = "global.moonshotai.kimi-k3.2-flash"
ERGO = "global.amazon.ergo-1.0"
BASE = "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1"
SIGNED = {"reasoningContent": {"reasoningText": {"text": "think", "signature": "sig"}}}
REDACTED = {"reasoningContent": {"redactedContent": b"\x00opaque"}}
USE = {"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {"value": "a"}}}
JSON = {"text": '{"value":"ok"}'}


@pytest.fixture(autouse=True)
def no_ambient_key(monkeypatch):
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)


def _events(blocks, reason):
    for index, block in enumerate(blocks):
        def delta(**value):
            return {"contentBlockDelta": {"contentBlockIndex": index, "delta": value}}
        if "text" in block:
            half = len(block["text"]) // 2
            yield delta(text=block["text"][:half])
            yield delta(text=block["text"][half:])
        elif "toolUse" in block:
            call = block["toolUse"]
            yield {"contentBlockStart": {"contentBlockIndex": index, "start": {"toolUse": {
                "toolUseId": call["toolUseId"], "name": call["name"]}}}}
            yield delta(toolUse={"input": json.dumps(call["input"])})
        else:
            content = block["reasoningContent"]
            if "redactedContent" in content:
                yield delta(reasoningContent={"redactedContent": content["redactedContent"][:3]})
                yield delta(reasoningContent={"redactedContent": content["redactedContent"][3:]})
            else:
                for key, value in content["reasoningText"].items():
                    yield delta(reasoningContent={key: value})
        yield {"contentBlockStop": {"contentBlockIndex": index}}
    yield {"messageStop": {"stopReason": reason}}
    yield {"metadata": {"usage": {"inputTokens": 2, "outputTokens": 3, "totalTokens": 5}}}


class Client:
    def __init__(self, *turns):
        self.turns, self.payloads, self.calls = list(turns), [], []

    def _next(self, kind, request):
        self.calls.append(kind)
        self.payloads.append(request)
        turn = self.turns.pop(0) if self.turns else [{"text": "ok"}]
        if isinstance(turn, tuple):
            return turn
        return turn, "tool_use" if any("toolUse" in block for block in turn) else "end_turn"

    async def converse(self, request):
        blocks, reason = self._next("converse", request)
        return {"output": {"message": {"content": blocks}}, "stopReason": reason,
                "usage": {"inputTokens": 2, "outputTokens": 3, "totalTokens": 5}}

    async def converse_stream(self, request):
        events = list(_events(*self._next("stream", request)))

        async def stream():
            for event in events:
                yield event
        return stream()


def converse(client, model_id=CLAUDE):
    return create_bedrock(client=client).native.language_model(model_id)


def hosted(fetch, model_id=GPT, **options):
    options = {"region": "us-west-2", "api_key": "key", "fetch": fetch, **options}
    return create_bedrock(**options).native.language_model(model_id)


async def structured(streaming, **options):
    options = {"prompt": "q", "schema": Answer, **options}
    return await stream_object(**options).collect() if streaming else await generate_object(**options)


def test_profile_ids():
    arn = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-5-6"
    assert base_model_id(arn) == "anthropic.claude-opus-5-6"
    assert bedrock_profile(arn).auto_tool_choice_only
    assert bedrock_profile("anthropic.claude-haiku-4-5-20251001-v1:0").budget
    assert bedrock_profile("anthropic.claude-3-5-sonnet-20240620-v1:0").family == "generic"
    assert bedrock_profile("openai.gpt-oss-120b-1:0").family == "generic"
    assert bedrock_profile("eu.anthropic.claude-opus-7").later
    assert not converse(Client(), "meta.llama-x").capabilities.reasoning


@pytest.mark.parametrize("model_id,effort,expected", [
    (CLAUDE, "high", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
    ("anthropic.claude-sonnet-5-5", "none", {"thinking": {"type": "between_tools"}}),
    ("anthropic.claude-sonnet-4-6", "none", {"thinking": {"type": "disabled"}}),
    (GPT, "xhigh", {"reasoning": {"effort": "xhigh"}}),
    (KIMI, "low", {"reasoning_effort": "low"}),
    ("global.amazon.nova-2-lite-v1:0", "medium", {"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "medium"}}),
])
async def test_converse_reasoning_fields(model_id, effort, expected):
    client = Client()
    await generate_text(model=converse(client, model_id), prompt="q", reasoning=ReasoningConfig(effort=effort),
                        provider_options={"additionalModelRequestFields": {"extra": 1}})
    assert client.payloads[0]["additionalModelRequestFields"] == {"extra": 1, **expected}


async def test_converse_limits():
    client = Client()
    model = converse(client)
    for options in ({"temperature": 0.2}, {"reasoning": ReasoningConfig(effort="none")},
                    {"reasoning": ReasoningConfig(budget_tokens=2000)},
                    {"tools": lookup_tools([]), "tool_choice": "required"}):
        with pytest.raises(UnsupportedFeatureError):
            await generate_text(model=model, prompt="q", **options)
    with pytest.raises(UnsupportedFeatureError, match="high"):
        await generate_text(model=converse(client, "anthropic.claude-opus-5"), prompt="q", provider_options={
            "additionalModelRequestFields": {"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}}})
    with pytest.raises(ValidationError):
        await generate_text(model=converse(client, "amazon.nova-2-lite-v1:0"), prompt="q", max_tokens=10,
                            reasoning=ReasoningConfig(effort="high"))
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=converse(client, ERGO), messages=[user([ImagePart(image="AAAA", media_type="image/png")])])
    assert not client.payloads
    await generate_text(model=converse(client, "anthropic.claude-sonnet-4-5-20250929-v1:0"), prompt="q",
                        reasoning=ReasoningConfig(budget_tokens=2048), max_tokens=4096)
    assert client.payloads[0]["additionalModelRequestFields"]["thinking"] == {"type": "enabled", "budget_tokens": 2048}


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("model_id,block", [(CLAUDE, SIGNED), ("anthropic.claude-sonnet-4-6", SIGNED), (GPT, REDACTED)])
async def test_converse_replays_reasoning_in_order(streaming, model_id, block):
    client = Client([block, {"text": "checking"}, USE])
    calls = []
    result = await run(streaming, model=converse(client, model_id), prompt="q", tools=lookup_tools(calls), max_steps=2)
    assert (result.text, calls) == ("ok", ["a"])
    history = client.payloads[1]["messages"]
    assert history[1]["content"] == [block, {"text": "checking"}, USE]
    assert history[2]["content"][0]["toolResult"]["content"] == [{"text": "found"}]


async def test_converse_reasoning_stays_with_its_model():
    client = Client([SIGNED, {"text": "a"}], [{"reasoningContent": {"reasoningText": {"text": "k"}}}, {"text": "a"}])
    history = [*(await generate_text(model=converse(client), prompt="q")).messages, user("again")]
    kimi = [*(await generate_text(model=converse(client, KIMI), prompt="q")).messages, user("again")]
    await generate_text(model=converse(client, "us.anthropic.claude-opus-5-6"), messages=history)
    assert client.payloads[-1]["messages"][1]["content"][0] == SIGNED
    await generate_text(model=converse(client, "global.anthropic.claude-sonnet-5-6"), messages=history)
    assert client.payloads[-1]["messages"][1]["content"] == [{"text": "a"}]
    await generate_text(model=converse(client, KIMI), messages=kimi)
    assert client.payloads[-1]["messages"][1]["content"] == [{"text": "a"}]
    fetch = AsyncMock(side_effect=[claude(THINKING, {"type": "text", "text": "b"}), claude()])
    direct = create_anthropic(api_key="k", fetch=fetch)("claude-opus-5-6")
    foreign = [*(await generate_text(model=direct, prompt="q")).messages, user("again")]
    await generate_text(model=direct, messages=history)
    assert "sig" not in json.dumps(body(fetch))
    await generate_text(model=converse(client), messages=foreign)
    assert client.payloads[-1]["messages"][1]["content"] == [{"text": "b"}]


@pytest.mark.parametrize("streaming", [False, True])
async def test_redaction_covers_reasoning_and_hidden_text(streaming):
    secret = {"reasoningContent": {"reasoningText": {"text": LEAK, "signature": "sig"}}}
    client = Client([secret, {"text": LEAK}, JSON], [JSON])
    agent = redacting(Agent(name="a", model=converse(client), output_type=Answer))

    async def go(**kwargs):
        return await stream_agent(agent=agent, **kwargs).collect() if streaming else await run_agent(agent=agent, **kwargs)

    result = await go(prompt="q")
    assert result.output == Answer(value="ok")
    assert SECRET not in repr(result.session.messages)
    await go(prompt="again", session=result.session)
    assert client.payloads[1]["messages"][1]["content"] == [{"text": "[REDACTED]"}, JSON]


@pytest.mark.parametrize("streaming", [False, True])
async def test_later_claude_drops_unconfirmed_tool_calls(streaming):
    client = Client(([USE], "max_tokens"))
    calls = []
    result = await run(streaming, model=converse(client), prompt="q", tools=lookup_tools(calls), max_steps=2)
    assert not calls and result.finish_reason == "length"


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("model_id", [CLAUDE, GPT, KIMI, ERGO, "global.openai.gpt-6.2-sol"])
async def test_converse_native_structured_output(streaming, model_id):
    client = Client([JSON])
    assert (await structured(streaming, model=converse(client, model_id))).object == Answer(value="ok")
    request = client.payloads[0]
    schema = json.loads(request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert schema["additionalProperties"] is False
    assert ("additionalModelRequestFields" in request) == ("openai" in model_id)
    assert client.calls == ["stream" if streaming and model_id != GPT else "converse"]


async def test_converse_cache_strict_tools_and_errors():
    client = Client()
    marker = {"type": "ephemeral", "ttl": "1h"}
    tools = {"lookup": tool(name="lookup", schema=Answer, execute=lambda a: "x", strict=True, cache_control=marker)}
    history = [
        ModelMessage(role="system", parts=[TextPart(text="s", provider_metadata={"cache_control": marker})]),
        user([TextPart(text="q", provider_metadata={"cache_control": {"type": "ephemeral"}})]),
        ModelMessage(role="assistant", parts=[ToolCallPart(tool_call=ToolCall(id="t1", name="lookup", input={}))]),
        ModelMessage(role="tool", parts=[ToolResultPart(tool_result=ToolExecutionResult(
            tool_call_id="t1", tool_name="lookup", is_error=True, error=ToolExecutionError(message="boom")))]),
    ]
    await generate_text(model=converse(client), messages=history, tools=tools)
    request = client.payloads[0]
    hour = {"cachePoint": {"type": "default", "ttl": "1h"}}
    assert request["system"] == [{"text": "s"}, hour]
    assert request["messages"][0]["content"][1] == {"cachePoint": {"type": "default"}}
    assert request["toolConfig"]["tools"][0]["toolSpec"]["strict"] is True
    assert request["toolConfig"]["tools"][1] == hour
    assert request["messages"][2]["content"][0]["toolResult"]["status"] == "error"
    await generate_text(model=converse(client, GPT), messages=history, tools=tools)
    assert "cachePoint" not in repr(client.payloads[1])
    assert client.payloads[1]["messages"][2]["content"][0]["toolResult"] == {
        "toolUseId": "t1", "content": [{"text": "Error: boom"}]}


@pytest.mark.parametrize("model_id,path", [(GPT, "responses"), (ERGO, "responses"), (KIMI, "chat/completions")])
async def test_auto_mode_selects_the_recommended_api(model_id, path, monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-key")
    fetch = AsyncMock(return_value=reply() if path == "responses" else chat())
    model = hosted(fetch, model_id, api_key=None)
    assert (await generate_text(model=model, prompt="q")).text == "ok"
    assert url(fetch) == f"{BASE}/{path}"
    assert fetch.await_args.kwargs["headers"]["authorization"] == "Bearer env-key"
    assert "env-key" not in repr(model)
    client = Client()
    await generate_text(model=converse(client, model_id), prompt="q")
    assert client.payloads


def test_api_mode_configuration():
    with pytest.raises(ValidationError):
        create_bedrock(region="us-east-1", api_mode="invoke")
    with pytest.raises(ValidationError):
        create_bedrock(base_url="http://example.com")
    with pytest.raises(ConfigurationError, match="api_key"):
        create_bedrock(region="us-east-1", api_mode="responses").native.language_model(GPT)
    with pytest.raises(ConfigurationError, match="region"):
        hosted(AsyncMock(), region="evil.com/x")
    with pytest.raises(UnsupportedFeatureError):
        hosted(AsyncMock(), CLAUDE, api_mode="responses")
    assert not hosted(AsyncMock(), ERGO, api_mode="converse").capabilities.reasoning
    assert hosted(AsyncMock(), ERGO).capabilities.reasoning
    assert not hosted(AsyncMock(), "vendor.model").capabilities.reasoning
    assert hosted(AsyncMock(), "vendor.model", api_mode="responses").capabilities.reasoning


@pytest.mark.parametrize("streaming", [False, True])
async def test_responses_route(streaming):
    fetch = AsyncMock(side_effect=[reply(REASONING, FUNCTION, streaming=streaming), reply(streaming=streaming)])

    async def key():
        return "fresh"

    calls = []
    result = await run(streaming, model=hosted(fetch, api_key=key), prompt="q", system="s", tools=lookup_tools(calls),
                       max_steps=2, reasoning=ReasoningConfig(effort="high"), max_tokens=100)
    assert (result.text, calls) == ("ok", ["a"])
    first = body(fetch, 0)
    assert fetch.await_args.kwargs["headers"]["authorization"] == "Bearer fresh"
    assert first["model"] == GPT and first["store"] is False and first["max_output_tokens"] == 100
    assert first["reasoning"] == {"effort": "high"} and first["include"] == ["reasoning.encrypted_content"]
    assert first["input"][0] == {"type": "message", "role": "developer", "content": "s"}
    assert body(fetch)["input"][2] == REPLAYED


async def test_responses_history_is_host_scoped_and_cached():
    usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
             "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 5}}
    fetch = AsyncMock(side_effect=[json_response(payload(REASONING, message(), usage=usage)), reply(), reply(),
                                   BufferedResponse(429, b"{}")])
    model = hosted(fetch)
    result = await generate_text(model=model, prompt="q")
    assert (result.usage.cached_input_tokens, result.usage.cache_write_input_tokens) == (4, 5)
    history = [*result.messages, user("again")]
    await generate_text(model=vertex(fetch)("openai/gpt-6.3-astra"), messages=history)
    assert "opaque" not in repr(body(fetch))
    marked = [TextPart(text="s", provider_metadata={"cache_control": {"type": "ephemeral"}})]
    kimi = hosted(fetch, KIMI, api_mode="responses", region=None, base_url="https://example.com/openai/v1/")
    await generate_text(model=kimi, messages=[ModelMessage(role="system", parts=marked), user("q")])
    assert url(fetch) == "https://example.com/openai/v1/responses"
    assert "instructions" not in body(fetch) and "include" not in body(fetch)
    assert body(fetch)["input"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=kimi, prompt="q", provider_options={"reasoning": {"summary": "detailed"}})
    with pytest.raises(ProviderHTTPError):
        await generate_text(model=model, prompt="q")


@pytest.mark.parametrize("streaming", [False, True])
async def test_chat_route_keeps_kimi_reasoning(streaming):
    call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"value":"a"}'}}
    if streaming:
        turns = [sse({"choices": [{"delta": {"reasoning_content": "hm", "tool_calls": [{"index": 0, **call}]},
                                   "finish_reason": "tool_calls"}]}),
                 sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})]
    else:
        turns = [json_response({"choices": [{"finish_reason": "tool_calls", "message": {
            "reasoning_content": "hm", "tool_calls": [call]}}]}), chat()]
    fetch = AsyncMock(side_effect=turns)
    calls = []
    result = await run(streaming, model=hosted(fetch, KIMI), prompt="q", tools=lookup_tools(calls), max_steps=2,
                       reasoning=ReasoningConfig(effort="low"), max_tokens=50, tool_choice=ToolChoiceName("lookup"))
    assert (result.text, calls) == ("ok", ["a"])
    first = body(fetch, 0)
    assert (first["reasoning_effort"], first["max_tokens"]) == ("low", 50)
    assert first["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    assert body(fetch)["messages"][1]["reasoning_content"] == "hm"
    assert ("stream_options" in first) == streaming


@pytest.mark.parametrize("streaming", [False, True])
async def test_chat_route_replays_reasoning_only_to_the_same_model(streaming):
    turn = {"content": "a", "reasoning_content": "hm"}
    first = (sse({"choices": [{"delta": turn, "finish_reason": "stop"}]}) if streaming
             else json_response({"choices": [{"message": turn, "finish_reason": "stop"}]}))
    fetch = AsyncMock(side_effect=[first, chat(), chat()])
    result = await run(streaming, model=hosted(fetch, KIMI), prompt="q")
    history = [*result.messages, user("next")]
    await generate_text(model=hosted(fetch, "us.moonshotai.kimi-k3.2-flash"), messages=history)
    assert body(fetch)["messages"][1]["reasoning_content"] == "hm"
    await generate_text(model=hosted(fetch, "global.moonshotai.kimi-k3"), messages=history)
    assert body(fetch)["messages"][1] == {"role": "assistant", "content": "a"}


async def test_chat_route_options():
    fetch = AsyncMock(side_effect=[chat(), chat(), BufferedResponse(400, b"{}")])
    marked = user([TextPart(text="q", provider_metadata={"cache_control": True})])
    await generate_text(model=hosted(fetch, GPT, api_mode="chat-completions"), messages=[marked], max_tokens=9)
    assert body(fetch)["max_completion_tokens"] == 9
    assert body(fetch)["messages"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    model = hosted(fetch, ERGO, api_mode="chat-completions")
    await generate_text(model=model, messages=[marked])
    assert body(fetch)["messages"][0]["content"] == "q"
    for options in ({"reasoning": ReasoningConfig(effort="none")}, {"provider_options": {"model": "x"}}):
        with pytest.raises(UnsupportedFeatureError):
            await generate_text(model=model, prompt="q", **options)
    with pytest.raises(ProviderHTTPError):
        await generate_text(model=model, prompt="q")


@pytest.mark.parametrize("mode", ["responses", "chat-completions"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("model_id", [GPT, KIMI])
async def test_openai_routes_structured_output(mode, streaming, model_id):
    live = streaming and model_id != GPT
    text = JSON["text"]
    if mode == "responses":
        response = reply(message(text), streaming=live)
    else:
        response = sse({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}) if live else chat(text)
    fetch = AsyncMock(return_value=response)
    result = await structured(streaming, model=hosted(fetch, model_id, api_mode=mode))
    assert result.object == Answer(value="ok")
    assert fetch.await_args.kwargs["stream"] is live
    sent = body(fetch)
    shape = sent["text"]["format"] if mode == "responses" else sent["response_format"]["json_schema"]
    assert shape["strict"] is True and shape["schema"]["additionalProperties"] is False


def test_catalog_uses_profile_ids():
    entry = default_model_catalog.find("bedrock", GPT)
    assert entry.max_output_tokens == 130_000 and entry.pricing.long_context_output_per_1m_tokens == 60
    assert default_model_catalog.find("bedrock", KIMI).pricing.cached_input_per_1m_tokens == 0.0072
    assert default_model_catalog.find("bedrock", "amazon.nova-2-5-sonic").api_surface == "realtime"


@pytest.mark.parametrize("mode,base", [("converse", CLAUDE), ("responses", GPT), ("chat-completions", KIMI)])
async def test_declared_targets_scope_replay(mode, base):
    from zhivex_ai.model_profiles import with_model_profiles

    one, two = (f"arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/{n}" for n in ("one", "two"))
    if mode == "converse":
        client = Client([SIGNED, {"text": "a"}])
        provider = create_bedrock(client=client)
        sent, key, marker = (lambda: client.payloads[-1]), "modelId", "sig"
    else:
        first = reply(REASONING, message("a")) if mode == "responses" else json_response(
            {"choices": [{"message": {"content": "a", "reasoning_content": "opaque"}, "finish_reason": "stop"}]})
        later = [reply() if mode == "responses" else chat() for _ in range(3)]
        fetch = AsyncMock(side_effect=[first, *later])
        provider = create_bedrock(region="us-west-2", api_key="key", fetch=fetch, api_mode=mode)
        sent, key, marker = (lambda: body(fetch)), "model", "opaque"
    provider = with_model_profiles(provider.native, {one: base, two: base})
    result = await generate_text(model=provider(one), prompt="q")
    assert sent()[key] == one
    history = [*result.messages, user("next")]
    for target, replays in ((one, True), (two, False), (base, False)):
        await generate_text(model=provider(target), messages=history)
        assert sent()[key] == target
        assert (marker in repr(sent())) is replays
