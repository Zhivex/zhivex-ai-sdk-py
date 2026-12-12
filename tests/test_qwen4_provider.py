from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from tests.test_qwen_provider import FakeResponse, WeatherToolInput
from zhivex_ai import (
    ConfigurationError,
    FilePart,
    ImagePart,
    ModelMessage,
    ProviderDataPart,
    ReasoningConfig,
    TextPart,
    ToolChoiceName,
    UnsupportedFeatureError,
    ValidationError,
    create_qwen,
    generate_object,
    generate_text,
    qwen_web_search_tool,
    stream_object,
    stream_text,
    tool,
)

PLAN = "https://token-plan.maas.qwencloudapi.com/compatible-mode/v1"
IDS = ["qwen4-max", "qwen4-max-preview"]


def setup_provider(*, base_url=None):
    fetch = AsyncMock()
    provider = create_qwen(api_key="test", base_url=base_url, fetch=fetch)
    return provider, fetch


def events(*values):
    return FakeResponse(
        200, body_text="".join("data: " + json.dumps(v) + "\n\n" for v in values) + "data: [DONE]\n\n"
    )


def result_for(route, text, streaming):
    if route == "chat":
        if streaming:
            return events({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]})
        return FakeResponse(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
    payload = {
        "id": "r1",
        "status": "completed",
        "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
        ],
    }
    if streaming:
        return events(
            {"type": "response.output_text.delta", "delta": text},
            {"type": "response.completed", "response": payload},
        )
    return FakeResponse(200, payload)


@pytest.mark.parametrize("model_id", IDS)
@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_qwen4_text_media_and_reasoning(model_id, route, streaming):
    provider, fetch = setup_provider(base_url=PLAN)
    model = provider.native.language_model(model_id)
    assert model.capabilities.parallel_tool_calls and model.capabilities.files and model.capabilities.vision
    marker = {"cache_control": {"type": "ephemeral", "ttl": "1h"}} if model_id == "qwen4-max" else {}
    fetch.return_value = result_for(route, "OK", streaming)
    kwargs = dict(
        model=model,
        messages=[
            ModelMessage(
                role="user",
                parts=[
                    TextPart(text="Describe", provider_metadata=marker),
                    ImagePart(image="https://example.test/i"),
                    FilePart(media_type="video/mp4", data="AAAA" if streaming else "data:video/mp4;base64,AAAA"),
                ],
            )
        ],
        reasoning=ReasoningConfig(effort="high"),
        provider_options={"api_mode": route},
        max_tokens=512,
    )
    answer = await stream_text(**kwargs).collect() if streaming else await generate_text(**kwargs)
    assert answer.text == "OK"
    url = fetch.await_args.args[0]
    assert url.endswith("/responses" if route == "responses" else "/chat/completions")
    body = fetch.await_args.kwargs["json_body"]
    assert body["model"] == model_id and "api_mode" not in body
    if route == "chat":
        assert body["reasoning_effort"] == ("high" if model_id == "qwen4-max" else "xhigh")
        assert body["max_completion_tokens"] == 512 and body["preserve_thinking"]
        parts = body["messages"][0]["content"]
        assert parts[2]["video_url"] == {"url": "data:video/mp4;base64,AAAA"}
    else:
        assert body["reasoning"] == {"effort": "high"} and body["max_output_tokens"] == 512
        parts = body["input"][0]["content"]
        assert parts[2]["video_url"] == "data:video/mp4;base64,AAAA"
    if marker:
        assert parts[0]["cache_control"] == marker["cache_control"]


@pytest.mark.parametrize("model_id", IDS)
@pytest.mark.parametrize("mode,route", [("native", "chat"), ("prompted", "responses")])
@pytest.mark.parametrize("streaming", [False, True])
async def test_qwen4_object_operations(model_id, mode, route, streaming):
    provider, fetch = setup_provider(base_url=PLAN)
    model = provider(model_id) if mode == "native" else provider.native.language_model(model_id)
    fetch.return_value = result_for(route, '{"city":"Cordoba"}', streaming)
    kwargs = dict(model=model, prompt="Return a city", mode=mode, schema=WeatherToolInput)
    if mode == "prompted":
        kwargs["tools"] = {"search": qwen_web_search_tool()}
    answer = await stream_object(**kwargs).collect() if streaming else await generate_object(**kwargs)
    assert answer.object.city == "Cordoba"
    body = fetch.await_args.kwargs["json_body"]
    if mode == "native":
        assert body["response_format"]["json_schema"]["schema"]["required"] == ["city"]
    else:
        assert body["tools"][0]["type"] == "web_search" and not body.get("text")


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("route", ["chat", "responses"])
async def test_qwen4_replays_summary_and_calls_tool_once(streaming, route):
    provider, fetch = setup_provider()
    reasoning = {
        "id": "reason1",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "summary"}],
        "encrypted_content": "cipher",
    }
    call = {
        "id": "fc1",
        "type": "function_call",
        "call_id": "a",
        "name": "weather",
        "arguments": '{"city":"C"}',
    }
    calls = [{"id": "a", "type": "function", "function": {"name": "weather", "arguments": call["arguments"]}}]
    if route == "responses":
        payload = {"status": "completed", "output": [reasoning, call]}
        first = (
            events(
                {"type": "response.output_item.added", "output_index": 1, "item": {**call, "arguments": ""}},
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {**reasoning, "encrypted_content": ""},
                },
                {"type": "response.output_item.done", "output_index": 1, "item": call},
                {"type": "response.completed", "response": payload},
                {"type": "response.completed", "response": payload},
            )
            if streaming
            else FakeResponse(200, payload)
        )
    else:
        first = (
            events(
                {"choices": [{"delta": {"reasoning_content": "summary"}}]},
                {"choices": [{"delta": {"encrypted_content": "cipher"}}]},
                {"choices": [{"delta": {"tool_calls": calls}, "finish_reason": "tool_calls"}]},
            )
            if streaming
            else FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "summary",
                                "encrypted_content": "cipher",
                                "tool_calls": calls,
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            )
        )
    fetch.side_effect = [first, result_for(route, "OK", streaming)]
    executed = []
    kwargs = dict(
        model=provider.native.language_model("qwen4-max"),
        prompt="Lookup",
        tools={
            "weather": tool(
                name="weather", schema=WeatherToolInput, execute=lambda arg: executed.append(arg.city)
            )
        },
        max_steps=2,
        provider_options={"api_mode": route, "thinking_display": "summarized", "store": False},
    )
    answer = await stream_text(**kwargs).collect() if streaming else await generate_text(**kwargs)
    assert executed == ["C"] and answer.text == "OK"
    body = fetch.await_args.kwargs["json_body"]
    if route == "responses":
        assert body["reasoning"] == {"summary": "auto"}
        assert [item for item in body["input"] if item.get("type") == "reasoning"] == [reasoning]
        assert any(item.get("type") == "function_call_output" for item in body["input"])
    else:
        assistant = next(msg for msg in body["messages"] if msg["role"] == "assistant")
        assert assistant["reasoning_content"] == "summary" and assistant["encrypted_content"] == "cipher"
        assert body["enable_thinking"] and body["thinking_display"] == "summarized"


@pytest.mark.parametrize("model_id", IDS)
@pytest.mark.parametrize("streaming", [False, True])
async def test_qwen4_rejects_invalid_requests_before_dispatch(model_id, streaming):
    provider, fetch = setup_provider(base_url=PLAN)
    model = provider.native.language_model(model_id)
    cases = [
        {"provider_options": {"api_mode": "responses"}, "reasoning": ReasoningConfig(budget_tokens=5)},
        {"provider_options": {"api_mode": "chat"}, "tools": {"search": qwen_web_search_tool()}},
        {"provider_options": {"max_output_tokens": 15}},
        {"provider_options": {"tool_stream": True, "api_mode": "responses"}},
        {"provider_options": {"preserve_thinking": False}},
        {"provider_options": {"response_format": {"type": "json_object"}, "api_mode": "responses"}},
        {"reasoning": ReasoningConfig(effort="high", budget_tokens=42)},
        {"reasoning": ReasoningConfig(budget_tokens=262145)},
        {"max_tokens": 393217},
        {
            "tools": {"weather": tool(name="weather", schema=WeatherToolInput, execute=lambda arg: arg.city)},
            "tool_choice": ToolChoiceName("weather"),
        },
        {"provider_options": {"audio": {}}},
        {"messages": [ModelMessage(role="user", parts=[FilePart(data="AA", media_type="application/pdf")])]},
        {"messages": [ModelMessage(role="assistant", parts=[ImagePart(image="https://example.test/i")])]},
    ]
    if model_id.endswith("preview"):
        cases.extend(
            [
                {"provider_options": {"thinking_display": "summarized"}},
                {"provider_options": {"prompt_cache_options": {}}},
            ]
        )
    else:
        cases.extend(
            [
                {"reasoning": ReasoningConfig(effort="none"), "max_tokens": 131073},
                {
                    "provider_options": {"thinking_display": "summarized"},
                    "reasoning": ReasoningConfig(effort="none"),
                },
                {
                    "messages": [
                        ModelMessage(
                            role="assistant",
                            parts=[
                                ProviderDataPart(provider="qwen", data={"encrypted_content": key})
                                for key in ("a", "b")
                            ],
                        )
                    ]
                },
            ]
        )
    for options in cases:
        kwargs = {"model": model, **options}
        if "messages" not in options:
            kwargs["prompt"] = "Hello"
        with pytest.raises((ValidationError, UnsupportedFeatureError)):
            if streaming:
                await stream_text(**kwargs).collect()
            else:
                await generate_text(**kwargs)
    for options in (
        {"tools": {"search": qwen_web_search_tool()}},
        {"provider_options": {"api_mode": "responses"}},
    ):
        kwargs = dict(model=model, schema=WeatherToolInput, mode="native", prompt="Hi", **options)
        with pytest.raises(UnsupportedFeatureError):
            if streaming:
                await stream_object(**kwargs).collect()
            else:
                await generate_object(**kwargs)
    fetch.assert_not_awaited()


@pytest.mark.parametrize("route", ["chat", "responses"])
@pytest.mark.parametrize("endpoint", [None, PLAN + "?key=123", PLAN.replace(".com/", ".com.example/")])
async def test_qwen4_preview_checks_actual_endpoint(route, endpoint):
    provider, fetch = setup_provider(base_url=endpoint)
    with pytest.raises(ConfigurationError, match="Token Plan"):
        await generate_text(
            model=provider.native.language_model("qwen4-max-preview"),
            prompt="Hello",
            provider_options={"api_mode": route},
        )
    fetch.assert_not_awaited()


async def test_qwen4_auto_routes_budget_and_tool_stream_to_chat():
    provider, fetch = setup_provider()
    model = provider.native.language_model("qwen4-max")
    fetch.return_value = result_for("chat", "OK", False)
    await generate_text(model=model, prompt="Hi", reasoning=ReasoningConfig(budget_tokens=512))
    body = fetch.await_args.kwargs["json_body"]
    assert body["thinking_budget"] == 512 and "reasoning_effort" not in body
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=model, prompt="Hi", provider_options={"tool_stream": True})
    fetch.return_value = result_for("chat", "OK", True)
    await stream_text(model=model, prompt="Hi", provider_options={"tool_stream": True}).collect()
    assert fetch.await_args.args[0].endswith("/chat/completions")


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("store,next_store", [(False, False), (True, True), (False, True), (True, False)])
async def test_qwen4_responses_history_uses_reference_only_for_stored_responses(store, next_store, streaming):
    provider, fetch = setup_provider()
    model = provider.native.language_model("qwen4-max")
    fetch.return_value = result_for("responses", "OK", streaming)
    args = dict(model=model, prompt="First", provider_options={"store": store})
    first = await stream_text(**args).collect() if streaming else await generate_text(**args)
    fetch.return_value = result_for("responses", "OK", False)
    await generate_text(
        model=model,
        provider_options={"store": next_store},
        messages=[*first.messages, ModelMessage(role="user", parts=[TextPart(text="Next")])],
    )
    body = fetch.await_args.kwargs["json_body"]
    if store and next_store:
        assert body["previous_response_id"] == "r1"
        assert body["input"] == [{"role": "user", "content": "Next"}]
    else:
        assert "previous_response_id" not in body
        assert body["input"][0]["content"] == "First"
        assert body["input"][1]["content"][0]["text"] == "OK"
        assert body["input"][2]["content"] == "Next"


@pytest.mark.parametrize("route", ["chat", "responses"])
async def test_qwen4_explicitly_disabled_thinking_allows_named_tools(route):
    provider, fetch = setup_provider()
    fetch.return_value = result_for(route, "OK", False)
    await generate_text(
        model=provider.native.language_model("qwen4-max"),
        prompt="Hi",
        tools={"weather": tool(name="weather", schema=WeatherToolInput, execute=lambda arg: arg.city)},
        reasoning=ReasoningConfig(effort="none"),
        tool_choice=ToolChoiceName("weather"),
        provider_options={"api_mode": route},
    )
    body = fetch.await_args.kwargs["json_body"]
    if route == "chat":
        assert body["enable_thinking"] is False and body["tool_choice"]["function"]["name"] == "weather"
    else:
        assert body["reasoning"] == {"effort": "none"} and body["tool_choice"]["type"] == "allowed_tools"


@pytest.mark.parametrize("terminal", ["missing", "incomplete", "malformed", "omitted", "conflicting"])
async def test_qwen4_invalid_response_stream_never_executes_calls(terminal):
    provider, fetch = setup_provider()
    executed = []
    call = {
        "id": "fc1",
        "type": "function_call",
        "call_id": "a",
        "name": "weather",
        "arguments": '{"city":"C"}',
    }
    frames = [{"type": "response.output_item.done", "output_index": 0, "item": call}]
    if terminal != "missing":
        status = "incomplete" if terminal == "incomplete" else "completed"
        final = dict(call)
        if terminal == "malformed":
            frames.clear()
            final["arguments"] = "{"
        if terminal == "conflicting":
            final["name"] = "other"
        frames.append(
            {
                "type": "response." + status,
                "response": {"status": status, "output": [] if terminal == "omitted" else [final]},
            }
        )
    fetch.return_value = events(*frames)
    from zhivex_ai.errors import ZhivexAIError

    with pytest.raises(ZhivexAIError):
        await stream_text(
            model=provider("qwen4-max"),
            prompt="Lookup",
            max_steps=2,
            tools={
                "weather": tool(
                    name="weather", schema=WeatherToolInput, execute=lambda arg: executed.append(arg.city)
                )
            },
        ).collect()
    assert not executed and fetch.await_count == 1
