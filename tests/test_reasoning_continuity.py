"""Shared contract for replaying reasoning across turns, plus related request controls."""

import json
from unittest.mock import AsyncMock

import pytest

from tests.test_gemini_4 import client, json_response, segment, sse
from tests.test_model_families import CALL, claude, claude_stream, lookup_tools
from zhivex_ai import (
    ConfigurationError,
    ReasoningConfig,
    create_anthropic,
    create_azure_openai,
    create_deepseek,
    create_meta,
    create_openai,
    create_qwen,
    create_vllm,
    generate_grounded_text,
    generate_text,
    stream_text,
    user,
)
from zhivex_ai._serde import deserialize_messages, serialize_messages
from zhivex_ai.errors import ValidationError
from zhivex_ai.experimental import create_bedrock, create_ollama, create_openrouter
from zhivex_ai.providers._responses_replay import LAYOUT_TYPE, restore_layout
from zhivex_ai.types import ModelGenerateInput, ModelMessage, ProviderDataPart, TextPart, ToolCall, ToolCallPart


def azure(fetch):
    return create_azure_openai(api_key="test", endpoint="https://example.openai.azure.com", fetch=fetch)


def keyed(factory):
    return lambda fetch: factory(api_key="test", fetch=fetch)


ROUTES = {
    "openai": (keyed(create_openai), "gpt-6.2-sol", True),
    "openai-legacy": (keyed(create_openai), "gpt-5.6", True),
    "azure": (azure, "gpt-6.2-sol", True),
    "azure-custom": (azure, "my-deployment", True),
    "openrouter": (keyed(create_openrouter), "vendor/model", True),
    "meta": (keyed(create_meta), "muse-spark-1.3", True),
    "qwen": (keyed(create_qwen), "qwen3.7-plus", False),
    "qwen4": (keyed(create_qwen), "qwen4-max", False),
    "vllm": (lambda fetch: create_vllm(fetch=fetch), "served", False),
    "ollama": (lambda fetch: create_ollama(fetch=fetch), "served", False),
    "vertex-muse": (lambda fetch: client("vertex", fetch), "meta/muse-spark-1.3", True),
    "bedrock": (lambda fetch: create_bedrock(region="us-west-2", api_key="k", fetch=fetch, api_mode="responses"),
                "global.openai.gpt-6.2-sol", True),
    "vertex-gpt": (lambda fetch: client("vertex", fetch), "openai/gpt-6.2-sol", True),
}


def reasoning(route, index=1):
    item = {"type": "reasoning", "id": f"rs_{index}", "summary": [{"type": "summary_text", "text": f"think {index}"}]}
    if route == "vllm":
        return {**item, "summary": [], "content": [{"type": "reasoning_text", "text": f"think {index}"}]}
    if route in ("qwen", "ollama"):
        return item
    return {**item, "encrypted_content": f"cipher-{index}"}


def message(text, phase=None, index=1):
    item = {"type": "message", "id": f"msg_{index}", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}
    return {**item, "phase": phase} if phase else item


FUNCTION = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup",
            "arguments": '{"value": "a"}', "status": "completed"}


def reply(output, streaming):
    payload = {"status": "completed", "output": output}
    if not streaming:
        return json_response(payload)
    events = []
    for index, item in enumerate(output):
        added = {**item, "content": []} if item["type"] == "message" else item
        if item["type"] != "function_call":
            events.append({"type": "response.output_item.added", "output_index": index, "item": added})
        if item["type"] == "message":
            events.append({"type": "response.output_text.delta", "output_index": index, "item_id": item["id"],
                           "delta": item["content"][0]["text"]})
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    return sse(*events, {"type": "response.completed", "response": payload})


async def run(streaming, **options):
    return await stream_text(**options).collect() if streaming else await generate_text(**options)


def model_for(route, fetch):
    factory, model_id, _ = ROUTES[route]
    return factory(fetch).native.language_model(model_id)


def shape(items):
    return [item.get("type") or "message" for item in items]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("route", ROUTES)
async def test_reasoning_replays_in_order(route, streaming):
    phased = ROUTES[route][2]
    first = [reasoning(route), message("Checking.", "commentary" if phased else None), reasoning(route, 2), FUNCTION]
    final = [reasoning(route, 3), message("Done.", "final_answer" if phased else None, 2)]
    fetch = AsyncMock(side_effect=[reply(first, streaming), reply(final, streaming), reply(final, False)])
    model = model_for(route, fetch)
    calls = []
    result = await run(streaming, model=model, prompt="q", tools=lookup_tools(calls), max_steps=2)
    assert calls == ["a"] and result.text.endswith("Done.")

    sent = fetch.await_args_list[1].kwargs["json_body"]["input"]
    assert shape(sent) == ["message", "reasoning", "message", "reasoning", "function_call", "function_call_output"]
    for item, index in ((sent[1], 1), (sent[3], 2)):
        assert item["id"] == f"rs_{index}"
        assert f"cipher-{index}" in json.dumps(item) or f"think {index}" in json.dumps(item)
    assert sent[2].get("phase") == ("commentary" if phased else None)

    stored = deserialize_messages(json.loads(json.dumps(serialize_messages(result.messages))))
    assert LAYOUT_TYPE not in json.dumps(serialize_messages(stored))
    await generate_text(model=model, messages=[*stored, user("again")])
    sent = fetch.await_args.kwargs["json_body"]["input"]
    assert shape(sent)[-3:] == ["reasoning", "message", "message"]
    assert sent[-2].get("phase") == ("final_answer" if phased else None)


@pytest.mark.parametrize("route", [route for route in ROUTES if route != "qwen4"])
async def test_orphan_reasoning_is_dropped(route):
    fetch = AsyncMock(return_value=reply([message("ok")], False))
    model = model_for(route, fetch)
    data = reasoning(route)
    if route.startswith("vertex-"):
        data = {"type": "reasoning", "route": "vertex:" + ("meta" if route == "vertex-muse" else "openai"),
                "index": 0, "item": data}
    if route == "bedrock":
        data = {"type": "reasoning", "route": "bedrock:openai.gpt-6.2-sol", "index": 0, "item": data}
    history = [user("q"), ModelMessage(role="assistant", parts=[
        ProviderDataPart(provider=model.provider, data=data)]), user("again")]
    await generate_text(model=model, messages=history)
    assert "reasoning" not in shape(fetch.await_args.kwargs["json_body"]["input"])


async def test_reasoning_stays_with_its_provider():
    fetch = AsyncMock(return_value=reply([message("ok")], False))
    history = [user("q"), ModelMessage(role="assistant", parts=[
        ProviderDataPart(provider="openrouter", data=reasoning("openrouter")), TextPart(text="a")]), user("again")]
    await generate_text(model=model_for("openai", fetch), messages=history)
    assert "reasoning" not in shape(fetch.await_args.kwargs["json_body"]["input"])


def test_edited_history_ignores_stale_layout():
    marker = ProviderDataPart(provider="openai", data={"type": LAYOUT_TYPE, "items": [{"type": "message", "chars": 9}]})
    text = TextPart(text="short")
    assert restore_layout([text, marker]) == [text]


@pytest.mark.parametrize("route", ["openai", "azure"])
async def test_system_becomes_developer_message(route):
    fetch = AsyncMock(return_value=reply([message("ok")], False))
    model = model_for(route, fetch)
    await generate_text(model=model, prompt="q", system="Be brief.")
    body = fetch.await_args.kwargs["json_body"]
    assert "instructions" not in body
    assert body["input"][0] == {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Be brief."}]}
    await generate_text(model=model, prompt="q", system="Be brief.", provider_options={"previous_response_id": "resp_1"})
    body = fetch.await_args.kwargs["json_body"]
    assert body["instructions"] == "Be brief." and body["input"][0]["role"] == "user"


@pytest.mark.parametrize("route", ["openai-legacy", "azure-custom", "openrouter"])
async def test_other_models_keep_top_level_instructions(route):
    fetch = AsyncMock(return_value=reply([message("ok")], False))
    await generate_text(model=model_for(route, fetch), prompt="q", system="Be brief.")
    assert fetch.await_args.kwargs["json_body"]["instructions"] == "Be brief."


async def test_meta_tool_loops_use_stateless_responses():
    fetch = AsyncMock(return_value=reply([message("ok")], False))
    model = model_for("meta", fetch)
    await generate_text(model=model, prompt="q", tools=lookup_tools([]))
    body = fetch.await_args.kwargs["json_body"]
    assert fetch.await_args.args[0].endswith("/responses")
    assert body["store"] is False and body["include"] == ["reasoning.encrypted_content"]

    await generate_text(model=model, prompt="q", provider_options={"api_mode": "responses"})
    body = fetch.await_args.kwargs["json_body"]
    assert "store" not in body and body["include"] == ["reasoning.encrypted_content"]

    history = [user("q"), ModelMessage(role="assistant", parts=[
        ProviderDataPart(provider="meta", data=reasoning("meta")), TextPart(text="Checking."),
        ToolCallPart(tool_call=ToolCall(id="call_1", name="lookup", input={"value": "a"}))])]
    await generate_text(model=model, messages=history)
    sent = fetch.await_args.kwargs["json_body"]["input"]
    assert sent[2] == {"type": "message", "role": "assistant", "phase": "commentary",
                       "content": [{"type": "output_text", "text": "Checking."}]}
    await generate_text(model=model, messages=history, provider_options={"previous_response_id": "resp_1"})
    body = fetch.await_args.kwargs["json_body"]
    assert "include" not in body and "reasoning" not in shape(body["input"])

    await model.generate(ModelGenerateInput(messages=[user("q")], tools=lookup_tools([]), provider_options={"seed": 1}))
    assert fetch.await_args.args[0].endswith("/chat/completions")


@pytest.mark.parametrize("streaming", [False, True])
async def test_openrouter_chat_replays_reasoning_details(streaming):
    details = [{"type": "reasoning.summary", "summary": "ab", "index": 0},
               {"type": "reasoning.encrypted", "data": "xyz", "index": 1}]
    call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"value": "a"}'}}
    if streaming:
        chunks = [{"type": "reasoning.summary", "summary": "a", "index": 0},
                  {"type": "reasoning.summary", "summary": "b", "index": 0}, details[1]]
        answers = [
            sse(*({"choices": [{"delta": {"reasoning_details": [chunk]}}]} for chunk in chunks),
                {"choices": [{"delta": {"tool_calls": [{"index": 0, **call}]}, "finish_reason": "tool_calls"}]}),
            sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
        ]
    else:
        answers = [
            json_response({"choices": [{"message": {"reasoning_details": details, "tool_calls": [call]},
                                        "finish_reason": "tool_calls"}]}),
            json_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}),
        ]
    fetch = AsyncMock(side_effect=answers)
    model = create_openrouter(api_key="test", fetch=fetch).native.language_model("openai/gpt-6.2-sol")
    await run(streaming, model=model, prompt="q", tools=lookup_tools([]), max_steps=2)
    assert fetch.await_args.kwargs["json_body"]["messages"][1]["reasoning_details"] == details


@pytest.mark.parametrize("streaming", [False, True])
async def test_deepseek_responses_replays_reasoning(streaming):
    thought = reasoning("vllm")
    fetch = AsyncMock(side_effect=[reply([thought, FUNCTION], streaming),
                                   reply([reasoning("vllm", 2), message("Done.")], streaming),
                                   reply([message("ok")], False)])
    model = create_deepseek(api_key="test", fetch=fetch, api_mode="responses")("deepseek-flash")
    result = await run(streaming, model=model, prompt="q", tools=lookup_tools([]), max_steps=2)
    sent = fetch.await_args_list[1].kwargs["json_body"]["input"]
    assert shape(sent) == ["message", "reasoning", "function_call", "function_call_output"]
    assert sent[1]["content"] == thought["content"]
    stored = deserialize_messages(json.loads(json.dumps(serialize_messages(result.messages))))
    await generate_text(model=model, messages=[*stored, user("again")])
    sent = fetch.await_args.kwargs["json_body"]["input"]
    assert shape(sent)[-3:] == ["reasoning", "message", "message"]
    assert sent[-3]["content"] == [{"type": "reasoning_text", "text": "think 2"}]


BINDING = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
BETA = "thinking-binding-controls-2026-08-01"


def sent(fetch):
    return fetch.await_args.kwargs["json_body"], fetch.await_args.kwargs["headers"].get("anthropic-beta", "")


@pytest.mark.parametrize("streaming", [False, True])
async def test_anthropic_block_binding(streaming):
    answer = claude_stream("end_turn", {"type": "text", "text": "ok"}) if streaming else claude()
    fetch = AsyncMock(return_value=answer)
    provider = create_anthropic(api_key="test", fetch=fetch, prefix_mismatch_behavior="drop_block")
    await run(streaming, model=provider("claude-opus-5-6"), prompt="q", reasoning=ReasoningConfig(effort="high"))
    body, beta = sent(fetch)
    assert body["thinking"] == BINDING and BETA in beta

    await run(streaming, model=provider("claude-opus-5"), prompt="q")
    body, beta = sent(fetch)
    assert "thinking" not in body and BETA not in beta

    await run(streaming, model=provider("claude-haiku-5-5"), prompt="q", reasoning=ReasoningConfig(effort="none"))
    body, beta = sent(fetch)
    assert body["thinking"] == {"type": "disabled"} and BETA not in beta

    native = create_anthropic(api_key="test", fetch=fetch).native.language_model("claude-fable-5-2")
    for thinking in (BINDING, {"block_binding": BINDING["block_binding"]}):
        await run(streaming, model=native, prompt="q", reasoning=ReasoningConfig(effort="low"),
                  provider_options={"thinking": thinking})
        body, beta = sent(fetch)
        assert body["thinking"] == BINDING and beta.count(BETA) == 1


async def test_anthropic_block_binding_other_surfaces():
    fetch = AsyncMock(return_value=claude())
    provider = create_anthropic(api_key="test", fetch=fetch, prefix_mismatch_behavior="drop_block")
    await generate_grounded_text(model=provider.grounded_language_model("claude-opus-5-6"), prompt="q")
    assert sent(fetch)[0]["thinking"] == BINDING
    fetch.return_value = json_response({"input_tokens": 3})
    await provider.tokens().count(model_id="claude-opus-5-6", prompt="q")
    body, beta = sent(fetch)
    assert body["thinking"] == BINDING and BETA in beta
    with pytest.raises(ValidationError):
        create_anthropic(api_key="test", prefix_mismatch_behavior="ignore")
    native = provider.native.language_model("claude-haiku-5-5")
    with pytest.raises(ValidationError, match="disabled"):
        await generate_text(model=native, prompt="q", reasoning=ReasoningConfig(effort="none"),
                            provider_options={"thinking": {"block_binding": BINDING["block_binding"]}})


@pytest.mark.parametrize("streaming", [False, True])
async def test_anthropic_replays_tool_caller(streaming):
    call = {**CALL, "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_1"}}
    if streaming:
        answers = [claude_stream("tool_use", call), claude_stream("end_turn", {"type": "text", "text": "ok"})]
    else:
        answers = [claude(call, reason="tool_use"), claude()]
    fetch = AsyncMock(side_effect=answers)
    model = create_anthropic(api_key="test", fetch=fetch)("claude-opus-5-6")
    await run(streaming, model=model, prompt="q", tools=lookup_tools([]), max_steps=2)
    assert sent(fetch)[0]["messages"][1]["content"][0] == call


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("options,expected", [({}, False), ({"store": True}, True), ({"store": None}, None)])
async def test_gemini_store_default(options, expected, streaming):
    payload = segment("ok", "STOP")
    fetch = AsyncMock(return_value=sse(payload) if streaming else json_response(payload))
    await run(streaming, model=client("gemini", fetch, **options)("gemini-4-neon"), prompt="q")
    assert fetch.await_args.kwargs["json_body"].get("store") is expected


async def test_gemini_store_overrides_and_scope():
    fetch = AsyncMock(side_effect=[json_response(segment("a", "CONTINUATION", "next")),
                                   json_response(segment("b", "STOP"))])
    provider = client("gemini", fetch)
    await generate_text(model=provider("gemini-4-neon"), prompt="q", max_tokens=100_000)
    assert [call.kwargs["json_body"]["store"] for call in fetch.await_args_list] == [False, False]

    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    provider = client("gemini", fetch)
    native = provider.native.language_model("gemini-4-neon")
    await generate_text(model=native, prompt="q", provider_options={"store": True})
    assert fetch.await_args.kwargs["json_body"]["store"] is True
    with pytest.raises(ValidationError):
        await generate_text(model=native, prompt="q", provider_options={"store": "yes"})
    await generate_grounded_text(model=provider.grounded_language_model("gemini-4-neon"), prompt="q")
    assert fetch.await_args.kwargs["json_body"]["store"] is False

    batch = {"batch": {"inputConfig": {"requests": {"requests": [{"request": {"contents": []}}]}}}}
    await provider.batches().create(batch)
    assert fetch.await_args.kwargs["json_body"]["batch"]["inputConfig"]["requests"]["requests"][0]["request"] == {
        "contents": [], "store": False}
    assert "store" not in batch["batch"]["inputConfig"]["requests"]["requests"][0]["request"]

    await generate_text(model=client("vertex", fetch)("gemini-4-neon"), prompt="q")
    assert "store" not in fetch.await_args.kwargs["json_body"]
    with pytest.raises(ConfigurationError):
        client("gemini", fetch, store="no")


async def test_gemini_store_default_skips_music_interactions():
    from tests.media_fakes import FakeHTTP
    from tests.test_google_media import candidate, interaction

    audio = {"inlineData": {"mimeType": "audio/mpeg", "data": "YQ=="}}
    http = FakeHTTP(candidate(audio), interaction({"type": "audio", "mime_type": "audio/mp3", "data": "YQ=="}))
    media = client("gemini", http).media()
    await media.generate_music(prompt="Jazz", model="lyria-4")
    assert http.last["url"].endswith(":generateContent") and http.last["json"]["store"] is False
    await media.generate_music(prompt="Jazz", model="lyria-4", provider_options={"api_mode": "interactions"})
    assert http.last["url"].endswith("/interactions") and "store" not in http.last["json"]


def test_openrouter_chat_reasoning_is_redacted():
    from zhivex_ai.safety import RedactionPolicy, RedactionRule

    detail = {"type": "reasoning.text", "text": "target", "signature": "target-sig"}
    sealed = {"type": "reasoning.encrypted", "data": "target-blob"}
    message = ModelMessage(role="assistant", parts=[
        ProviderDataPart(provider="openrouter", data={"reasoning_details": [detail, sealed]}),
        ProviderDataPart(provider="openrouter", data={"reasoning": "target"}),
    ])
    first, second = RedactionPolicy([RedactionRule("target")]).redact_messages([message])[0].parts
    assert first.data["reasoning_details"][0]["text"] != "target"
    assert first.data["reasoning_details"][0]["signature"] == "target-sig"
    assert first.data["reasoning_details"][1] == sealed
    assert second.data["reasoning"] != "target"


async def test_middleware_sees_ordered_stream_history():
    from zhivex_ai.middleware import wrap_language_model

    seen = []

    async def capture(context, next):
        seen.append(await next())
        return seen[-1]

    fetch = AsyncMock(return_value=reply([reasoning("openai"), message("Done.", "final_answer")], True))
    await stream_text(model=wrap_language_model(model_for("openai", fetch), [capture]), prompt="q").collect()
    parts = seen[0].messages[0].parts
    assert [part.type for part in parts] == ["provider-data", "text"]
    assert parts[1].provider_metadata == {"phase": "final_answer"}
