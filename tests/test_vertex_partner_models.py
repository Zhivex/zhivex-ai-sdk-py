"""Offline contracts for third-party models routed through the Vertex provider."""

from unittest.mock import AsyncMock

import pytest

from zhivex_ai import (
    Agent,
    ConfigurationError,
    FilePart,
    ImagePart,
    ReasoningConfig,
    ToolChoiceName,
    UnsupportedFeatureError,
    anthropic_code_execution_tool,
    anthropic_web_search_tool,
    create_anthropic,
    create_vertex,
    generate_grounded_text,
    generate_object,
    generate_text,
    run_agent,
    stream_object,
    stream_text,
    user,
)
from zhivex_ai._http import BufferedResponse
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.errors import ProviderHTTPError, ValidationError, ZhivexAIError
from tests.test_gemini_4 import json_response, segment, sse
from tests.test_model_families import CALL, THINKING, Answer, chat, claude, claude_stream, lookup_tools

BASE = "https://aiplatform.googleapis.com/v1/projects/p/locations/global"
REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque", "status": "completed"}
REPLAYED = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"}
FUNCTION = {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "lookup", "arguments": '{"value":"a"}'}


def vertex(fetch=None, location="global"):
    return create_vertex(access_token="token", project_id="p", location=location, fetch=fetch or AsyncMock())


def body(fetch, index=-1):
    return fetch.await_args_list[index].kwargs["json_body"]


def url(fetch, index=-1):
    return fetch.await_args_list[index].args[0]


def message(text="ok", **extra):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}], **extra}


def payload(*output, status="completed", **extra):
    return {"status": status, "output": list(output) or [message()],
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}, **extra}


def reply(*output, streaming=False, early_phase=False):
    final = payload(*output)
    if not streaming:
        return json_response(final)
    events = []
    for index, item in enumerate(final["output"]):
        added = item if early_phase else {k: v for k, v in item.items() if k != "phase"}
        events.append({"type": "response.output_item.added", "output_index": index, "item": added})
        if item["type"] == "message":
            events.append({"type": "response.output_text.delta", "output_index": index, "delta": item["content"][0]["text"]})
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    return sse(*events, {"type": "response.completed", "response": final})


async def run(streaming, **options):
    return await stream_text(**options).collect() if streaming else await generate_text(**options)


@pytest.mark.parametrize("model_id,path", [
    ("claude-opus-5-6", "publishers/anthropic/models/claude-opus-5-6:rawPredict"),
    ("publishers/anthropic/models/claude-opus-5-6", "publishers/anthropic/models/claude-opus-5-6:rawPredict"),
    ("meta/muse-ember-1.1", "publishers/meta/v1/responses"),
    ("muse-wonder-1.0", "publishers/meta/v1/responses"),
    ("openai/gpt-6.3-astra", "publishers/openai/v1/responses"),
    ("gpt-6.4-nova", "publishers/openai/v1/responses"),
    ("xai/grok-4.7", "endpoints/openapi/chat/completions"),
    ("deepseek-ai/deepseek-v4.1-flash-maas", "endpoints/openapi/chat/completions"),
    ("vendor/future-model-maas", "endpoints/openapi/chat/completions"),
    ("publishers/zai-org/models/glm-5.2-maas", "endpoints/openapi/chat/completions"),
    ("google/gemini-3.8-flash", "publishers/google/models/gemini-3.8-flash:generateContent"),
    ("models/gemini-3.8-flash", "publishers/google/models/gemini-3.8-flash:generateContent"),
])
async def test_ids_select_the_serving_endpoint(model_id, path):
    response = (claude() if "anthropic" in path else reply() if "responses" in path
                else chat() if "chat" in path else json_response(segment("ok", "STOP")))
    fetch = AsyncMock(return_value=response)
    model = vertex(fetch)(model_id)
    assert model.provider == "vertex"
    assert (await generate_text(model=model, prompt="q")).text == "ok"
    assert url(fetch) == f"{BASE}/{path}"
    headers = fetch.await_args.kwargs["headers"]
    assert headers["authorization"] == "Bearer token" and "x-api-key" not in headers


@pytest.mark.parametrize("model_id", ["vendor/model", "openai/gpt-5.6", "gpt-6.2-cyber", "openai/gpt-6.3-astra-law"])
def test_unroutable_ids_fail_before_dispatch(model_id):
    with pytest.raises(UnsupportedFeatureError, match="Vertex"):
        vertex()(model_id)


def test_location_and_express_limits():
    for model_id in ("claude-opus-5-6", "meta/muse-ember-1.1", "openai/gpt-6.2-sol", "xai/grok-4.7"):
        with pytest.raises(ConfigurationError, match="global"):
            vertex(location="us-central1")(model_id)
        with pytest.raises(ConfigurationError, match="standard"):
            create_vertex(api_key="k", express_mode=True)(model_id)
    assert vertex(location="europe-west1")("claude-opus-4-6").model_id == "anthropic/claude-opus-4-6"
    with pytest.raises(ValidationError):
        vertex()("anthropic/claude?x")
    with pytest.raises(UnsupportedFeatureError, match="grounded"):
        vertex().grounded_language_model("xai/grok-4.7")


@pytest.mark.parametrize("streaming", [False, True])
async def test_claude_tool_loop_replays_thinking(streaming):
    def answer(reason, *blocks):
        return claude_stream(reason, *blocks) if streaming else claude(*blocks, reason=reason)

    calls = []
    fetch = AsyncMock(side_effect=[answer("tool_use", THINKING, CALL), answer("end_turn", {"type": "text", "text": "done"})])
    result = await run(streaming, model=vertex(fetch)("anthropic/claude-opus-5-6"), prompt="q",
                       tools=lookup_tools(calls), max_steps=2, reasoning=ReasoningConfig(effort="high"))
    assert (result.text, calls) == ("done", ["a"])
    first = body(fetch, 0)
    assert "model" not in first and first["anthropic_version"] == "vertex-2023-10-16"
    assert first["output_config"]["effort"] == "high"
    assert url(fetch).endswith(":streamRawPredict" if streaming else ":rawPredict")
    replay = body(fetch)["messages"][1]["content"]
    assert replay[0] == THINKING and replay[1]["type"] == "tool_use"
    assert "vertex_anthropic_thinking_blocks" in repr(result.messages)


async def test_claude_history_stays_on_its_host():
    fetch = AsyncMock(side_effect=[claude(THINKING, {"type": "text", "text": "a"}), claude(), reply(), claude(),
                                   claude(THINKING, {"type": "text", "text": "a"}), claude()])
    provider = vertex(fetch)
    model = provider("claude-sonnet-5-6")
    history = [*(await generate_text(model=model, prompt="q")).messages, user("again")]
    await generate_text(model=model, messages=history)
    assert "signed" in repr(body(fetch))
    await generate_text(model=provider("meta/muse-ember-1.1"), messages=history)
    assert "signed" not in repr(body(fetch))
    direct = create_anthropic(api_key="k", fetch=fetch)("claude-sonnet-5-6")
    await generate_text(model=direct, messages=history)
    assert "signed" not in repr(body(fetch))
    foreign = [*(await generate_text(model=direct, prompt="q")).messages, user("again")]
    await generate_text(model=model, messages=foreign)
    assert "signed" not in repr(body(fetch))


@pytest.mark.parametrize("streaming", [False, True])
async def test_claude_structured_output(streaming):
    block = {"type": "text", "text": '{"value":"ok"}'}
    fetch = AsyncMock(return_value=claude_stream("end_turn", block) if streaming else claude(block))
    options = dict(model=vertex(fetch)("claude-sonnet-5-6"), prompt="q", schema=Answer)
    result = await stream_object(**options).collect() if streaming else await generate_object(**options)
    assert result.object == Answer(value="ok")
    assert body(fetch)["output_config"]["format"]["type"] == "json_schema"
    assert not vertex()("claude-sonnet-4").capabilities.structured_output


async def test_claude_native_options_and_limits():
    fetch = AsyncMock(side_effect=[claude(), claude(), BufferedResponse(429, b"busy")])
    model = vertex(fetch).native.language_model("claude-opus-5-6")
    await generate_text(model=model, prompt="q", provider_options={
        "anthropic_version": "2026-10-21", "anthropic_beta": ["a-1", "b-2"]})
    assert body(fetch)["anthropic_version"] == "2026-10-21"
    assert fetch.await_args.kwargs["headers"]["anthropic-beta"] == "a-1,b-2"
    await generate_text(model=model, messages=[user([ImagePart(image="AAAA", media_type="image/png")])],
                        tools={"web_search": anthropic_web_search_tool()})
    assert body(fetch)["tools"][0]["type"] == "web_search_20250305"
    assert body(fetch)["messages"][0]["content"][0]["source"]["type"] == "base64"
    for invalid in (
        {"messages": [user([ImagePart(image="https://example.com/a.png")])]},
        {"messages": [user([FilePart(file_id="file_1", media_type="application/pdf")])]},
        {"prompt": "q", "tools": {"code": anthropic_code_execution_tool()}},
        {"prompt": "q", "provider_options": {"fallbacks": []}},
        {"prompt": "q", "provider_options": {"tools": [{"type": "web_fetch_20260318", "name": "web_fetch"}]}},
        {"prompt": "q", "tools": lookup_tools([]), "tool_choice": "required"},
    ):
        with pytest.raises(UnsupportedFeatureError):
            await generate_text(model=model, **invalid)
    with pytest.raises(ValidationError):
        await generate_text(model=model, prompt="q", provider_options={"anthropic_version": "other"})
    with pytest.raises(ProviderHTTPError, match="Vertex"):
        await generate_text(model=model, prompt="q")


async def test_claude_grounding_and_counting():
    fetch = AsyncMock(side_effect=[claude(), json_response({"input_tokens": 7})])
    provider = vertex(fetch)
    await generate_grounded_text(model=provider.grounded_language_model("claude-opus-5-6"), prompt="q")
    assert body(fetch)["tools"] == [{"type": "web_search_20250305", "name": "web_search"}]
    assert (await provider.tokens().count(model_id="anthropic/claude-opus-5-6", prompt="q")).total_tokens == 7
    assert url(fetch) == f"{BASE}/publishers/anthropic/models/count-tokens:rawPredict"
    assert body(fetch)["model"] == "claude-opus-5-6" and "anthropic_version" not in body(fetch)
    with pytest.raises(UnsupportedFeatureError):
        await provider.tokens().count(model_id="meta/muse-ember-1.1", prompt="q")


@pytest.mark.parametrize("streaming,early", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("model_id", ["meta/muse-wonder-1.0", "openai/gpt-6.3-astra"])
async def test_responses_tool_loop_replays_reasoning_in_order(model_id, streaming, early):
    calls = []
    fetch = AsyncMock(side_effect=[
        reply(REASONING, message("checking", phase="commentary"), FUNCTION, streaming=streaming, early_phase=early),
        reply(message("done"), streaming=streaming),
    ])
    result = await run(streaming, model=vertex(fetch)(model_id), prompt="q", tools=lookup_tools(calls),
                       max_steps=2, reasoning=ReasoningConfig(effort="high"))
    assert result.text.endswith("done") and calls == ["a"]
    first = body(fetch, 0)
    assert first["model"] == model_id.split("/")[1] and first["store"] is False
    assert first["include"] == ["reasoning.encrypted_content"] and first["reasoning"] == {"effort": "high"}
    assert first["tools"][0]["strict"] is False
    items = body(fetch)["input"]
    assert [item["type"] for item in items] == ["message", "reasoning", "message", "function_call", "function_call_output"]
    assert items[1] == REPLAYED and items[2]["phase"] == "commentary"
    assert items[3]["call_id"] == items[4]["call_id"] == "c1"


async def test_responses_agent_and_cross_host_history():
    fetch = AsyncMock(side_effect=[reply(REASONING, FUNCTION), reply(), reply(), reply(), claude()])
    provider = vertex(fetch)
    calls = []
    model = provider("meta/muse-ember-1.1")
    await run_agent(agent=Agent(name="a", model=model, tools=lookup_tools(calls)), prompt="q")
    assert calls == ["a"] and body(fetch)["input"][1] == REPLAYED
    fetch.side_effect = [reply(REASONING, message()), reply(), reply(), claude()]
    history = [*(await generate_text(model=model, prompt="q")).messages, user("again")]
    await generate_text(model=model, messages=history)
    assert body(fetch)["input"][1] == REPLAYED
    await generate_text(model=provider("openai/gpt-6.2-sol"), messages=history)
    assert "opaque" not in repr(body(fetch))
    await generate_text(model=provider("claude-opus-5-6"), messages=history)
    assert "opaque" not in repr(body(fetch))


async def test_responses_system_media_and_limits():
    fetch = AsyncMock(side_effect=lambda *a, **k: reply())
    provider = vertex(fetch)
    await generate_text(model=provider("gpt-6.3-astra"), prompt="q", system="s")
    assert body(fetch)["input"][0] == {"type": "message", "role": "developer", "content": "s"}
    await generate_text(model=provider("gpt-6-luna"), system="s", messages=[user([
        ImagePart(image="AAAA", media_type="image/png"), FilePart(data="AAAA", media_type="application/pdf")])])
    assert body(fetch)["instructions"] == "s"
    assert [c["type"] for c in body(fetch)["input"][0]["content"]] == ["input_image", "input_file"]
    muse = provider.native.language_model("muse-wonder-1.0")
    gpt = provider.native.language_model("gpt-6.3-astra")
    for model, invalid in (
        (muse, {"tools": lookup_tools([]), "tool_choice": "required"}),
        (muse, {"tools": lookup_tools([]), "tool_choice": ToolChoiceName("lookup")}),
        (muse, {"reasoning": ReasoningConfig(effort="max")}),
        (muse, {"reasoning": ReasoningConfig(budget_tokens=100)}),
        (muse, {"provider_options": {"store": True}}),
        (muse, {"provider_options": {"previous_response_id": "r"}}),
        (gpt, {"provider_options": {"tools": [{"type": "web_search"}]}}),
        (gpt, {"provider_options": {"service_tier": "flex"}}),
        (gpt, {"temperature": 0.2}),
    ):
        with pytest.raises(UnsupportedFeatureError):
            await generate_text(model=model, prompt="q", **invalid)


@pytest.mark.parametrize("streaming", [False, True])
async def test_responses_structured_output(streaming):
    fetch = AsyncMock(return_value=reply(REASONING, message('{"value":"ok"}'), streaming=streaming))
    options = dict(model=vertex(fetch)("muse-ember-1.1"), prompt="q", schema=Answer)
    result = await stream_object(**options).collect() if streaming else await generate_object(**options)
    assert result.object == Answer(value="ok")
    assert body(fetch)["text"]["format"]["type"] == "json_schema"


async def test_responses_terminal_states():
    cut = payload(REASONING, message("par"), status="incomplete", incomplete_details={"max_output_tokens": 1, "reason": "max_output_tokens"})
    refusal = payload({"type": "message", "content": [{"type": "refusal", "refusal": "no"}]})
    fetch = AsyncMock(side_effect=[
        json_response(cut), json_response(refusal), json_response(payload(status="failed", error={"code": "x"})),
        json_response(payload(FUNCTION, status="incomplete")), BufferedResponse(500, b"down"),
        sse({"type": "response.output_text.delta", "delta": "a"}),
        sse({"type": "response.output_item.done", "output_index": 0, "item": message()},
            {"type": "response.completed", "response": {"status": "completed", "output": []}}),
        sse({"type": "error"}),
    ])
    model = vertex(fetch)("muse-ember-1.1")
    result = await generate_text(model=model, prompt="q")
    assert result.finish_reason == "length" and result.usage.output_tokens == 2
    assert (await generate_text(model=model, prompt="q")).finish_reason == "refusal"
    for error in (ZhivexAIError, ValidationError, ProviderHTTPError):
        with pytest.raises(error):
            await generate_text(model=model, prompt="q")
    with pytest.raises(ZhivexAIError):
        await stream_text(model=model, prompt="q").collect()
    assert (await stream_text(model=model, prompt="q").collect()).text == "ok"
    with pytest.raises(ZhivexAIError):
        await stream_text(model=model, prompt="q").collect()


@pytest.mark.parametrize("model_id", ["xai/grok-4.7", "deepseek-ai/deepseek-v4.1-flash-maas"])
async def test_chat_partners(model_id):
    call = {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"value":"a"}'}}]}}]}
    fetch = AsyncMock(side_effect=[json_response(call), chat("done"), chat('{"value":"ok"}')])
    provider = vertex(fetch)
    calls = []
    model = provider(model_id)
    result = await generate_text(model=model, messages=[user([ImagePart(image="AAAA", media_type="image/png")])],
                                 tools=lookup_tools(calls), max_steps=2)
    assert (result.text, calls) == ("done", ["a"])
    assert body(fetch, 0)["model"] == model_id
    assert body(fetch, 0)["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png")
    garden = provider.native.model_garden().language_model(model_id.split("/")[1])
    assert (await generate_object(model=garden, prompt="q", schema=Answer)).object == Answer(value="ok")
    assert body(fetch)["response_format"]["type"] == "json_schema"
    assert not provider.native.model_garden().language_model(model_id, endpoint="e1").capabilities.tools
    assert not provider("vendor/future-maas").capabilities.tools


async def test_cyber_variants_inherit_thinking_levels():
    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    await generate_text(model=vertex(fetch)("gemini-4-neon-cyber-permissive"), prompt="q",
                        reasoning=ReasoningConfig(effort="high"))
    assert "HIGH" in repr(body(fetch)["generationConfig"]["thinkingConfig"]).upper()
    with pytest.raises(ConfigurationError):
        vertex(location="eu")("gemini-4-carbon-cyber-permissive")


def test_catalog_aliases():
    entry = default_model_catalog.find(provider="vertex", model_id="claude-opus-5-6")
    assert entry.model_id == "anthropic/claude-opus-5-6" and "global" in entry.regions


async def test_redaction_and_truncation_follow_shared_contracts():
    from tests.test_agent_safety_hardening import LEAK, SECRET
    from zhivex_ai._sse import is_truncated_stream_error
    from zhivex_ai.safety import create_redaction_policy

    thinking = {**THINKING, "thinking": LEAK}
    fetch = AsyncMock(side_effect=[claude(thinking, {"type": "text", "text": LEAK}),
                                   sse({"type": "response.output_text.delta", "delta": "a"})])
    provider = vertex(fetch)
    result = await generate_text(model=provider("claude-opus-5-6"), prompt="q")
    part = create_redaction_policy().redact_messages(result.messages)[-1].parts[0]
    assert SECRET not in part.text
    assert part.provider_metadata["vertex_anthropic_thinking_blocks"][0]["thinking"] == LEAK
    with pytest.raises(ZhivexAIError) as error:
        await stream_text(model=provider("muse-ember-1.1"), prompt="q").collect()
    assert is_truncated_stream_error(error.value)


def declared(fetch, target, base):
    from zhivex_ai.model_profiles import with_model_profiles

    return with_model_profiles(vertex(fetch), {target: base})


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("base,target,path,wire", [
    ("anthropic/claude-opus-5-6", "anthropic/claude-next@1", "publishers/anthropic/models/claude-next@1:", None),
    ("claude-opus-5-6", "claude-next", "publishers/anthropic/models/claude-next:", None),
    ("claude-opus-5-6", "publishers/anthropic/models/tuned", "publishers/anthropic/models/tuned:", None),
    ("meta/muse-spark-1.3", "meta/muse-next", "publishers/meta/v1/responses", "muse-next"),
    ("muse-spark-1.3", "tuned", "publishers/meta/v1/responses", "tuned"),
    ("openai/gpt-6.2-sol", "gpt-6.4-astra-pro", "publishers/openai/v1/responses", "gpt-6.4-astra-pro"),
    ("xai/grok-4.7", "grok-9", "endpoints/openapi/chat/completions", "xai/grok-9"),
    ("xai/grok-4.7", "xai/grok-9", "endpoints/openapi/chat/completions", "xai/grok-9"),
    ("deepseek-v4.1-flash-maas", "deepseek-v5-maas", "endpoints/openapi/chat/completions", "deepseek-ai/deepseek-v5-maas"),
    ("zai-org/glm-5.2-maas", "glm-9-maas", "endpoints/openapi/chat/completions", "zai-org/glm-9-maas"),
    ("mistralai/codestral-2", "codestral-3", "publishers/mistralai/models/codestral-3:", "codestral-3"),
    ("gemini-4-neon", "google/tuned", "publishers/google/models/tuned:", None),
    ("google/gemini-4-neon", "models/tuned", "publishers/google/models/tuned:", None),
])
async def test_base_model_sends_the_declared_id(base, target, path, wire, streaming):
    if "anthropic" in path:
        response = claude_stream("end_turn", {"type": "text", "text": "ok"}) if streaming else claude()
    elif "responses" in path:
        response = reply(streaming=streaming)
    elif "google" in path:
        response = sse(segment("ok", "STOP")) if streaming else json_response(segment("ok", "STOP"))
    elif streaming:
        response = sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})
    else:
        response = chat()
    fetch = AsyncMock(return_value=response)
    model = declared(fetch, target, base)(target)
    assert model.model_id == target
    assert (await run(streaming, model=model, prompt="q")).text == "ok"
    assert f"/{path}" in url(fetch)
    assert body(fetch).get("model") == wire


async def test_base_model_keeps_contract_and_grounding():
    fetch = AsyncMock(return_value=claude())
    provider = declared(fetch, "claude-next", "claude-opus-5-6")
    await generate_grounded_text(model=provider.grounded_language_model("claude-next"), prompt="q")
    assert url(fetch).endswith("/publishers/anthropic/models/claude-next:rawPredict")
    fetch.return_value = json_response(segment("ok", "STOP"))
    provider = declared(fetch, "google/tuned", "gemini-4-neon")
    await generate_grounded_text(model=provider.grounded_language_model("google/tuned"), prompt="q")
    assert "/publishers/google/models/tuned:" in url(fetch)
    with pytest.raises(ValidationError, match="128000"):
        await generate_text(model=declared(fetch, "tuned", "gpt-6.2-sol")("tuned"), prompt="q", max_tokens=200_000)


@pytest.mark.parametrize("base,target", [
    ("claude-opus-5-6", "xai/grok-9"), ("muse-spark-1.3", "gpt-6.2-sol"), ("xai/grok-4.7", "claude-next"),
    ("xai/grok-4.7", "xai/../x"), ("gemini-4-neon", "claude-next"), ("zai-org/glm-5.2-maas", "claude-next"),
])
def test_base_model_rejects_targets_on_other_routes(base, target):
    with pytest.raises(ConfigurationError):
        declared(AsyncMock(), target, base)(target)


async def test_declared_tools_on_unprofiled_maas():
    from zhivex_ai.model_profiles import ModelProfile, with_model_profiles

    fetch = AsyncMock(return_value=chat())
    profile = ModelProfile(capabilities={"tools": True})
    model = with_model_profiles(vertex(fetch), {"vendor/future-maas": profile})("vendor/future-maas")
    await generate_text(model=model, prompt="q", tools=lookup_tools([]))
    assert body(fetch)["tools"] and body(fetch)["model"] == "vendor/future-maas"


async def test_cyber_variants_skip_long_decode():
    fetch = AsyncMock(return_value=json_response(segment("a", "CONTINUATION", "next")))
    await generate_text(model=vertex(fetch)("gemini-4-neon-cyber-permissive"), prompt="q", max_tokens=100_000)
    assert fetch.await_count == 1
    assert default_model_catalog.find("vertex", "gemini-4-neon-cyber-permissive") is not None
