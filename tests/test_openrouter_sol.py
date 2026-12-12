from __future__ import annotations

import json

import pytest

from zhivex_ai import (
    FilePart,
    ImagePart,
    ModelGenerateInput,
    ModelMessage,
    ReasoningConfig,
    TextPart,
    ToolChoiceName,
    UnsupportedFeatureError,
    ValidationError,
    generate_object,
    generate_text,
    stream_object,
    stream_text,
    tool,
)
from zhivex_ai._http import BufferedResponse
from zhivex_ai.experimental import create_openrouter
from zhivex_ai.types import ToolCallPart, ToolExecutionResult, ToolResultPart

MODEL = "openai/gpt-6.2-sol"
SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "string"}},
    "required": ["value"],
}


def response(message, finish="stop"):
    payload = {
        "choices": [{"message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }
    return BufferedResponse(200, json.dumps(payload).encode())


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("finish", ["length", "content_filter", "tool_calls"])
async def test_sol_rejects_truncated_or_duplicate_calls_before_execution(streaming, finish):
    executed = []
    call = {"id": "abc", "function": {"name": "lookup", "arguments": '{"value":"x"}'}}
    calls = [call, {**call, "index": 1}] if finish == "tool_calls" else [call]

    async def fetch(url, **kwargs):
        message = {"tool_calls": calls}
        if not streaming:
            return response(message, finish)
        frame = {"choices": [{"delta": message, "finish_reason": finish}]}
        return BufferedResponse(200, f"data: {json.dumps(frame)}\n\n".encode())

    args = dict(
        model=create_openrouter(api_key="test", fetch=fetch).native.language_model(MODEL),
        prompt="lookup",
        tools={"lookup": tool(name="lookup", schema=SCHEMA, execute=executed.append)},
    )
    with pytest.raises(ValidationError):
        if streaming:
            await stream_text(**args).collect()
        else:
            await generate_text(**args)
    assert not executed


@pytest.mark.asyncio
async def test_sol_chat_vision_reasoning_and_usage():
    async def fetch(url, *, json_body, headers, stream, timeout_ms):
        assert url == "https://openrouter.ai/api/v1/chat/completions"
        assert headers["authorization"] == "Bearer test"
        assert json_body["model"] == MODEL
        assert json_body["reasoning"] == {"effort": "xhigh", "max_tokens": 512}
        image = json_body["messages"][0]["content"][1]
        assert image["image_url"]["url"] == "data:image/png;base64,YQ=="
        assert not stream
        return response({"content": "ok"})

    model = create_openrouter(api_key="test", fetch=fetch).native.language_model(MODEL)
    result = await generate_text(
        model=model,
        messages=[
            ModelMessage(
                role="user",
                parts=[
                    TextPart(text="read"),
                    ImagePart(image="YQ==", media_type="image/png"),
                ],
            )
        ],
        reasoning=ReasoningConfig(effort="xhigh", budget_tokens=512),
    )
    assert result.text == "ok"
    assert result.usage.input_tokens == 10


@pytest.mark.asyncio
async def test_sol_streams_text_and_terminal_usage():
    async def fetch(url, *, json_body, stream, **kwargs):
        assert url.endswith("/chat/completions") and stream
        assert json_body["stream_options"]["include_usage"] is True
        frames = [
            {"choices": [{"delta": {"content": "hi"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
        ]
        body = (
            "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
            + "data: [DONE]\n\n"
        )
        return BufferedResponse(200, body.encode())

    model = create_openrouter(api_key="test", fetch=fetch).native.language_model(MODEL)
    result = await stream_text(model=model, prompt="hi").collect()
    assert result.text == "hi"
    assert result.usage.output_tokens == 1


@pytest.mark.asyncio
async def test_sol_tool_choice_and_result_replay():
    requests = []

    async def fetch(url, *, json_body, **kwargs):
        requests.append(json_body)
        if len(requests) == 1:
            return response(
                {
                    "tool_calls": [
                        {
                            "id": "abc",
                            "function": {
                                "name": "lookup",
                                "arguments": '{"value":"x"}',
                            },
                        }
                    ]
                },
                "tool_calls",
            )
        return response({"content": "done"})

    model = create_openrouter(api_key="test", fetch=fetch).native.language_model(MODEL)
    messages = [ModelMessage(role="user", parts=[TextPart(text="look up")])]
    first = await model.generate(
        ModelGenerateInput(
            messages=messages,
            tools={
                "lookup": tool(
                    name="lookup", schema=SCHEMA, execute=lambda value: value
                )
            },
            tool_choice=ToolChoiceName(tool_name="lookup"),
        )
    )
    assert requests[0]["tool_choice"] == {
        "type": "function",
        "function": {"name": "lookup"},
    }
    assert requests[0]["tools"][0]["function"]["parameters"] == SCHEMA
    part = first.messages[0].parts[0]
    assert isinstance(part, ToolCallPart) and part.tool_call.input == {"value": "x"}
    transcript = [
        *messages,
        *first.messages,
        ModelMessage(
            role="tool",
            parts=[
                ToolResultPart(
                    tool_result=ToolExecutionResult(
                        tool_call_id="abc", tool_name="lookup", output="found"
                    )
                )
            ],
        ),
    ]
    assert (
        await model.generate(ModelGenerateInput(messages=transcript))
    ).text == "done"
    assert requests[1]["messages"][-2]["tool_calls"][0]["id"] == "abc"
    assert requests[1]["messages"][-1]["tool_call_id"] == "abc"


@pytest.mark.asyncio
async def test_sol_prompted_objects_and_unsupported_operations():
    calls = []

    async def fetch(url, *, json_body, **kwargs):
        calls.append(json_body)
        return response({"content": '{"value":"ok"}'})

    model = create_openrouter(api_key="test", fetch=fetch).native.language_model(MODEL)
    result = await generate_object(model=model, schema=SCHEMA, prompt="value")
    assert result.object == {"value": "ok"}
    assert "response_format" not in calls[0]
    with pytest.raises(UnsupportedFeatureError):
        await generate_object(model=model, schema=SCHEMA, prompt="value", mode="native")
    for operation in (model.generate, model.stream):
        for options in (
            {"parallel_tool_calls": True},
            {"reasoning": {"enabled": False}},
            {"reasoning": {"effort": "none"}},
            {"response_format": {"type": "json_object"}},
        ):
            with pytest.raises(UnsupportedFeatureError):
                await operation(ModelGenerateInput(provider_options=options))
        with pytest.raises(UnsupportedFeatureError):
            await operation(
                ModelGenerateInput(
                    messages=[
                        ModelMessage(
                            role="user",
                            parts=[
                                FilePart(data="YQ==", media_type="application/pdf"),
                            ],
                        )
                    ]
                )
            )
    assert len(calls) == 1


def test_sol_rejects_audio_and_embedding_factories():
    provider = create_openrouter(api_key="test").native
    for factory in (provider.speech_model, provider.embedding_model):
        with pytest.raises(UnsupportedFeatureError, match="language model"):
            factory(MODEL)


@pytest.mark.asyncio
async def test_sol_stream_object_uses_prompted_json():
    async def fetch(url, *, json_body, **kwargs):
        assert "response_format" not in json_body
        frames = [
            {"choices": [{"delta": {"content": '{"value":'}}]},
            {"choices": [{"delta": {"content": '"ok"}'}, "finish_reason": "stop"}]},
        ]
        return BufferedResponse(
            200, "".join(f"data: {json.dumps(f)}\n\n" for f in frames).encode()
        )

    model = create_openrouter(api_key="test", fetch=fetch).native.language_model(MODEL)
    result = await stream_object(model=model, schema=SCHEMA, prompt="value").collect()
    assert result.object == {"value": "ok"}
