"""Regression tests for multi-step tool loops and stream failure reporting."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from tests.contracts.test_tier1_provider_contracts import (
    FakeResponse,
    ProviderContractCase,
    _contract_cases,
    _fake_fetch,
)
from zhivex_ai import (
    Agent,
    AgentErrorEvent,
    ParseError,
    ProviderHTTPError,
    ToolChoiceName,
    ToolExecutionOptions,
    UnsupportedFeatureError,
    create_bedrock,
    create_gemini,
    create_meta,
    create_openai,
    create_qwen,
    create_text_message,
    generate_text,
    handoff_to,
    run_agent,
    stream_agent,
    stream_object,
    stream_text,
    to_sse_stream,
    to_text_stream,
    to_text_stream_response,
    tool,
)
from zhivex_ai.errors import ZhivexAIError
from zhivex_ai.types import (
    GenerateResult,
    ModelCapabilities,
    ModelGenerateInput,
    ModelMessage,
    StreamErrorEvent,
    StreamFinishEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    ToolCall,
    ToolCallPart,
)

CAPABILITIES = ModelCapabilities(
    streaming=True, tools=True, structured_output=True, json_mode=True, tool_choice=True,
    parallel_tool_calls=True, vision=False, files=False, audio_input=False, audio_output=False,
    embeddings=False, reasoning=False, web_search=False,
)


class ScriptedModel:
    """Calls the scripted tools on each step, then answers with text."""

    model_id = "scripted"
    capabilities = CAPABILITIES

    def __init__(self, *steps: list[str], provider: str = "test", obey_forced: bool = False, text: str = "done"):
        self.provider = provider
        self.steps = list(steps)
        self.obey_forced = obey_forced
        self.text = text
        self.requests: list[ModelGenerateInput] = []

    def _next(self, request: ModelGenerateInput) -> list[ToolCall]:
        self.requests.append(request)
        index = len(self.requests)
        names = self.steps.pop(0) if self.steps else []
        if not names and self.obey_forced and request.tool_choice not in (None, "auto", "none"):
            names = [next(iter(request.tools or {}))]
        return [ToolCall(id=f"call-{index}-{name}", name=name, input={}) for name in names]

    async def generate(self, request: ModelGenerateInput) -> GenerateResult:
        calls = self._next(request)
        if calls:
            parts = [ToolCallPart(tool_call=call) for call in calls]
            return GenerateResult(messages=[ModelMessage(role="assistant", parts=parts)], finish_reason="tool-calls")
        return GenerateResult(messages=[create_text_message("assistant", self.text)], text=self.text, finish_reason="stop")

    async def stream(self, request: ModelGenerateInput):
        calls = self._next(request)

        async def events():
            for call in calls:
                yield StreamToolCallEvent(tool_call=call)
            if not calls:
                yield StreamTextDeltaEvent(text_delta=self.text)
            yield StreamFinishEvent(finish_reason="tool-calls" if calls else "stop")

        return events()


class EventModel(ScriptedModel):
    def __init__(self, *events: Any):
        super().__init__()
        self.events = events

    async def stream(self, request: ModelGenerateInput):
        async def events():
            for event in self.events:
                if isinstance(event, Exception):
                    raise event
                yield event

        return events()


class NoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _tools(*names: str, execute=lambda input: "ok"):
    return {name: tool(name=name, schema=NoInput, execute=execute) for name in names}


async def _run(streaming: bool, **kwargs: Any):
    return await stream_text(**kwargs).collect() if streaming else await generate_text(**kwargs)


def _fetch(*responses: FakeResponse, requests: list[dict[str, Any]] | None = None):
    queue = list(responses)

    async def fetch(url: str, **kwargs: Any) -> FakeResponse:
        if requests is not None:
            requests.append(kwargs["json_body"])
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return fetch


def _sse(*payloads: Any) -> FakeResponse:
    return FakeResponse(200, body_text="".join(f"data: {json.dumps(item)}\n\n" for item in payloads))


# Forced tool choice


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("choice", ["required", ToolChoiceName(tool_name="lookup")])
async def test_forced_tool_choice_applies_only_to_first_step(streaming, choice):
    model = ScriptedModel(obey_forced=True)
    result = await _run(streaming, model=model, prompt="hi", tools=_tools("lookup"), tool_choice=choice, max_steps=5)
    assert result.text == "done"
    assert [request.tool_choice for request in model.requests] == [choice, None]


@pytest.mark.parametrize("streaming", [False, True])
async def test_unforced_tool_choice_is_kept_on_later_steps(streaming):
    model = ScriptedModel(["lookup"])
    await _run(streaming, model=model, prompt="hi", tools=_tools("lookup"), tool_choice="auto", max_steps=3)
    assert [request.tool_choice for request in model.requests] == ["auto", "auto"]


@pytest.mark.parametrize("streaming", [False, True])
async def test_agent_forces_tool_choice_once_per_turn(streaming):
    model = ScriptedModel(obey_forced=True)
    agent = Agent(name="assistant", model=model, tools=_tools("lookup"))
    session = None
    for _ in range(2):
        kwargs = dict(agent=agent, prompt="hi", tool_choice="required", session=session)
        result = await stream_agent(**kwargs).collect() if streaming else await run_agent(**kwargs)
        assert result.text == "done"
        session = result.session
    assert [request.tool_choice for request in model.requests] == ["required", None, "required", None]


async def test_forced_tool_choice_is_released_after_handoff():
    first = ScriptedModel(["delegate"])
    second = ScriptedModel()
    agent = Agent(
        name="triage", model=first, tools=_tools("delegate", execute=lambda input: handoff_to("expert")),
        subagents={"expert": Agent(name="expert", model=second)},
    )
    result = await run_agent(agent=agent, prompt="hi", tool_choice=ToolChoiceName(tool_name="delegate"))
    assert result.text == "done"
    assert second.requests[0].tool_choice is None


def _tool_call_payload(family: str) -> dict[str, Any]:
    if family == "anthropic":
        return {"content": [{"type": "tool_use", "id": "t1", "name": "lookup", "input": {}}], "stop_reason": "tool_use"}
    if family == "gemini":
        call = {"functionCall": {"name": "lookup", "args": {}}}
        return {"candidates": [{"content": {"role": "model", "parts": [call]}, "finishReason": "STOP"}]}
    if family == "chat":
        call = {"id": "t1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}, "finish_reason": "tool_calls"}]}
    call = {"type": "function_call", "id": "fc1", "call_id": "t1", "name": "lookup", "arguments": "{}"}
    return {"status": "completed", "output": [call]}


@pytest.mark.parametrize(
    "case", [case for case in _contract_cases() if case.supports_named_tool_choice], ids=lambda case: case.provider_name,
)
async def test_providers_receive_forced_tool_choice_once(case: ProviderContractCase):
    requests: list[dict[str, Any]] = []
    final = _fake_fetch(case, requests)

    async def fetch(url, **kwargs):
        if requests:
            return await final(url, **kwargs)
        requests.append({"json": kwargs["json_body"]})
        return FakeResponse(200, payload=_tool_call_payload(case.response_family))

    await generate_text(
        model=case.create_provider(fetch)(case.model_id), prompt="hi", tools=_tools("lookup"),
        tool_choice=ToolChoiceName(tool_name="lookup"), max_steps=3,
    )
    key = "toolConfig" if case.response_family == "gemini" else "tool_choice"
    assert len(requests) == 2
    assert "lookup" in json.dumps(requests[0]["json"][key])
    assert "lookup" not in json.dumps(requests[1]["json"].get(key))


# Parallel stop_on_error


@pytest.mark.parametrize("streaming", [False, True])
async def test_parallel_stop_on_error_cancels_running_siblings(streaming):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def fail(input):
        await started.wait()
        raise ValueError("boom")

    async def slow(input):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    tools = {**_tools("fail", execute=fail), **_tools("slow", execute=slow)}
    with pytest.raises(RuntimeError, match='Tool "fail" failed: boom'):
        await asyncio.wait_for(_run(
            streaming, model=ScriptedModel(["fail", "slow"]), prompt="hi", tools=tools,
            tool_execution=ToolExecutionOptions(parallel=True, stop_on_error=True), max_steps=2,
        ), 5)
    assert cancelled.is_set()


async def test_parallel_stop_on_error_skips_queued_tools():
    executed: list[str] = []

    async def fail(input):
        raise ValueError("boom")

    async def slow(input):
        await asyncio.sleep(30)

    tools = {
        **_tools("fail", execute=fail), **_tools("slow", execute=slow),
        **_tools("queued", execute=lambda input: executed.append("queued")),
    }
    with pytest.raises(RuntimeError, match="boom"):
        await asyncio.wait_for(generate_text(
            model=ScriptedModel(["fail", "slow", "queued"]), prompt="hi", tools=tools,
            tool_execution=ToolExecutionOptions(parallel=True, max_concurrency=2, stop_on_error=True),
        ), 5)
    assert executed == []


# Stream error propagation


def _unauthorized() -> ProviderHTTPError:
    return ProviderHTTPError("Request failed.", 401, response_body="private upstream detail")


@pytest.mark.parametrize("prefix", [[], [StreamTextDeltaEvent(text_delta="partial")]])
@pytest.mark.parametrize("open_stream", [
    lambda result: result.text_stream(),
    to_text_stream,
    lambda result: to_text_stream_response(result).body,
])
async def test_text_streams_raise_provider_errors(prefix, open_stream):
    error = _unauthorized()
    received: list[Any] = []
    with pytest.raises(ProviderHTTPError) as caught:
        async for chunk in open_stream(stream_text(model=EventModel(*prefix, error), prompt="hi")):
            received.append(chunk)
    assert caught.value is error
    assert len(received) == len(prefix)


async def test_text_stream_transport_raises_for_agent_and_object_streams():
    model = EventModel(_unauthorized())
    for result in (stream_agent(agent=Agent(name="a", model=model), prompt="hi"), stream_object(model=model, schema=dict, prompt="hi")):
        with pytest.raises(ProviderHTTPError):
            [chunk async for chunk in to_text_stream(result)]
    with pytest.raises(ParseError):
        [chunk async for chunk in to_text_stream(stream_object(model=ScriptedModel(), schema=dict, prompt="hi"))]


async def test_text_stream_transport_tolerates_closed_streams():
    result = stream_text(model=ScriptedModel(), prompt="hi")
    await result.aclose()
    assert [chunk async for chunk in to_text_stream(result)] == []


@pytest.mark.parametrize("event_type", [StreamErrorEvent, AgentErrorEvent])
async def test_sse_serializes_error_events_without_details(event_type):
    async def source():
        yield event_type(error=_unauthorized())
        yield event_type(error=ValueError("private upstream detail"))

    frames = [frame.decode() async for frame in to_sse_stream(source())]
    assert "private" not in "".join(frames)
    first, second = (json.loads(frame.removeprefix("data: ")) for frame in frames)
    assert first == {"type": "error", "error": {"type": "ProviderHTTPError", "message": "Stream failed.", "status": 401, "retryable": False}}
    assert second["error"] == {"type": "ValueError", "message": "Stream failed."}


async def test_sse_still_rejects_other_unserializable_values():
    async def source():
        yield StreamTextDeltaEvent(text_delta="x", provider_metadata={"bad": object()})

    with pytest.raises(TypeError):
        [frame async for frame in to_sse_stream(source())]


async def test_fastapi_example_maps_early_stream_failure(monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    from examples.integrations import fastapi_streaming_api as example

    provider = create_openai(api_key="test", fetch=_fetch(FakeResponse(401, body_text="denied")))
    monkeypatch.setattr(example, "create_openai", lambda: provider)
    with pytest.raises(fastapi.HTTPException) as caught:
        await example.stream_chat(example.StreamRequest(prompt="hi"))
    assert caught.value.status_code == 502

    case = _contract_cases()[0]
    provider = create_openai(api_key="test", fetch=_fake_fetch(case, []))
    response = await example.stream_chat(example.StreamRequest(prompt="hi"))
    assert b"".join([chunk async for chunk in response.body_iterator]) == b"contract ok"


# Truncated streams


@pytest.mark.parametrize("case", _contract_cases(), ids=lambda case: case.provider_name)
async def test_truncated_provider_stream_fails(case: ProviderContractCase):
    complete = _fake_fetch(case, [])

    async def fetch(url, **kwargs):
        response = await complete(url, **kwargs)
        return replace(response, body_text=response.body_text.split("\n\n")[0] + "\n\n")

    result = stream_text(model=case.create_provider(fetch)(case.model_id), prompt="hi")
    with pytest.raises(ZhivexAIError, match="ended without"):
        await result.collect()
    events = [event async for event in result.event_stream()]
    assert isinstance(events[0], StreamTextDeltaEvent)
    assert isinstance(events[-1], StreamErrorEvent)


_CHAT_PARTIAL = {"choices": [{"delta": {"content": "partial"}, "finish_reason": None}], "usage": {"prompt_tokens": 1}}


@pytest.mark.parametrize("suffix", ["", "data: [DONE]\n\n"])
@pytest.mark.parametrize("build", [
    lambda fetch: (create_qwen(api_key="test", fetch=fetch)("qwen3.8-omni-flash"), {}),
    lambda fetch: (create_meta(api_key="test", fetch=fetch)("muse-spark-1.2"), {}),
    lambda fetch: (create_meta(api_key="test", fetch=fetch).native.language_model("muse-spark-1.2"), {"provider_options": {"api_mode": "responses"}}),
    lambda fetch: (create_openai(api_key="test", fetch=fetch)("gpt-5.6-terra"), {}),
], ids=["qwen-chat", "meta-chat", "meta-responses", "openai"])
async def test_stream_without_terminal_signal_fails(build, suffix):
    response = _sse(_CHAT_PARTIAL)
    response.body_text += suffix
    model, options = build(_fetch(response))
    with pytest.raises(ParseError, match="ended without a terminal event"):
        await stream_text(model=model, prompt="hi", **options).collect()


async def test_truncated_bedrock_stream_fails():
    class Client:
        async def converse(self, payload):
            raise AssertionError("unused")

        async def converse_stream(self, payload):
            async def events():
                yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "partial"}}}
            return events()

    model = create_bedrock(client=Client()).native.language_model("anthropic.claude-sonnet-4-6")
    with pytest.raises(ParseError, match="ended without a terminal event"):
        await stream_text(model=model, prompt="hi").collect()


async def test_blocked_gemini_stream_is_not_treated_as_truncated():
    model = create_gemini(api_key="test", fetch=_fetch(_sse({"promptFeedback": {"blockReason": "SAFETY"}})))("gemini-3.5-flash")
    result = await stream_text(model=model, prompt="hi").collect()
    assert result.text == ""


async def test_truncated_stream_does_not_run_tools():
    executed: list[Any] = []
    model = EventModel(StreamToolCallEvent(tool_call=ToolCall(id="1", name="lookup", input={})))
    with pytest.raises(ParseError, match="without a finish event"):
        await stream_text(model=model, prompt="hi", tools=_tools("lookup", execute=executed.append)).collect()
    assert executed == []


async def test_unfinished_stream_surfaces_its_error_event():
    error = _unauthorized()
    with pytest.raises(ProviderHTTPError):
        await stream_text(model=EventModel(StreamErrorEvent(error=error)), prompt="hi").collect()


# Gemini built-in search detection


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("name", ["search", "google_search", "googleSearch"])
async def test_registered_gemini_search_tool_runs(streaming, name):
    model = ScriptedModel([name], provider="gemini")
    result = await _run(streaming, model=model, prompt="hi", tools=_tools(name), max_steps=2)
    assert [item.output for item in result.tool_results] == ["ok"]
    assert result.text == "done"


async def test_gemini_adapter_runs_user_search_tool():
    call = {"functionCall": {"name": "search", "args": {}}}
    fetch = _fetch(
        FakeResponse(200, payload={"candidates": [{"content": {"parts": [call]}, "finishReason": "STOP"}]}),
        FakeResponse(200, payload={"candidates": [{"content": {"parts": [{"text": "found"}]}, "finishReason": "STOP"}]}),
    )
    model = create_gemini(api_key="test", fetch=fetch)("gemini-3.5-flash")
    result = await generate_text(model=model, prompt="hi", tools=_tools("search"), max_steps=2)
    assert result.text == "found"


@pytest.mark.parametrize("streaming", [False, True])
async def test_unregistered_gemini_search_call_still_fails(streaming):
    with pytest.raises(UnsupportedFeatureError, match="Google Search"):
        await _run(streaming, model=ScriptedModel(["search"], provider="gemini"), prompt="hi", tools=_tools("other"))
