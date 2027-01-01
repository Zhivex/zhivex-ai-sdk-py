from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from tests.contracts.test_tier1_provider_contracts import _contract_cases, _fake_fetch
from zhivex_ai import (
    ModelMessage,
    ParseError,
    ValidationError,
    create_cached_generate_middleware,
    create_circuit_breaker_middleware,
    create_file_generate_cache,
    create_in_memory_generate_cache,
    create_telemetry_middleware,
    create_text_message,
    generate_text,
    hosted_tool,
    stream_text,
    tool,
    wrap_language_model,
)
from zhivex_ai.agent_evaluation import MockLanguageModel
from zhivex_ai.errors import ZhivexAIError
from zhivex_ai.middleware import CircuitBreakerOpenError
from zhivex_ai.types import (
    CodeExecutionResultPart,
    FilePart,
    GeneratedCodePart,
    GenerateResult,
    GroundedGenerateResult,
    GroundingSource,
    GroundingSupport,
    ImagePart,
    ModelGenerateInput,
    ProviderDataPart,
    StreamErrorEvent,
    StreamFinishEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    StreamToolResultEvent,
    TextPart,
    TokenUsage,
    ToolCall,
    ToolCallPart,
    ToolExecutionError,
    ToolExecutionResult,
    ToolResultPart,
)

REQUEST = ModelGenerateInput(messages=[create_text_message("user", "hi")])
CASES = pytest.mark.parametrize("case", _contract_cases(), ids=lambda case: case.provider_name)


class ScriptedModel(MockLanguageModel):
    def __init__(self, events=None, *, model_id="scripted", open_error=None, stream_error=None):
        super().__init__(model_id=model_id)
        self.events = events if events is not None else [
            StreamTextDeltaEvent(text_delta="he"),
            StreamTextDeltaEvent(text_delta="llo"),
            StreamFinishEvent(finish_reason="stop", usage=TokenUsage(1, 2, 3)),
        ]
        self.open_error = open_error
        self.stream_error = stream_error
        self.calls = 0
        self.closed = False
        self.gate: asyncio.Event | None = None

    async def generate(self, input):
        self.calls += 1
        if self.open_error:
            raise self.open_error
        return GenerateResult(message=create_text_message("assistant", "generated"), finish_reason="stop")

    async def stream(self, input):
        self.calls += 1
        if self.open_error:
            raise self.open_error

        async def generator():
            try:
                for event in self.events:
                    yield event
                    if self.gate is not None:
                        await self.gate.wait()
                if self.stream_error:
                    raise self.stream_error
            finally:
                self.closed = True

        return generator()


async def _events(model, request=REQUEST):
    return [event async for event in await model.stream(request)]


async def _passthrough(context, next):
    return await next()


async def test_file_cache_rehydrates_every_nested_type(tmp_path) -> None:
    message = ModelMessage(
        role="assistant",
        parts=[
            TextPart(text="a", provider_metadata={"k": 1}),
            ImagePart(image="img"),
            FilePart(url="https://example.com"),
            ProviderDataPart(provider="openai", data={"response_id": "r"}),
            ToolCallPart(tool_call=ToolCall(id="c", name="t", input={"a": 1})),
            ToolResultPart(tool_result=ToolExecutionResult("c", "t", error=ToolExecutionError("x"), is_error=True)),
            GeneratedCodePart(code="1"),
            CodeExecutionResultPart(output="1", provider_metadata={"k": 2}),
        ],
    )
    cache = create_file_generate_cache(dir=str(tmp_path))
    values = [
        GenerateResult(message=message, messages=[message], usage=TokenUsage(1, 2, 3), raw_response={"id": "r"}),
        GenerateResult(messages=[]),
        GroundedGenerateResult(text="g", sources=[GroundingSource(url="u")], supports=[GroundingSupport(start_index=0)]),
    ]
    for index, value in enumerate(values):
        await cache.set(str(index), value)
        restored = await cache.get(str(index))
        assert type(restored) is type(value)
        assert restored == value


@pytest.mark.parametrize(
    "payload",
    [
        {"unknown": 1},
        {"usage": 3},
        {"usage": {"unknown": 1}},
        {"messages": {}},
        {"message": {"role": "assistant", "parts": [{"type": "nope"}]}},
        {"message": {"role": "assistant", "parts": [{"type": "tool-call"}]}},
    ],
)
async def test_file_cache_rejects_incompatible_nested_entries(tmp_path, payload) -> None:
    (tmp_path / f"{hashlib.sha256(b'k').hexdigest()}.json").write_text(json.dumps(payload))
    with pytest.raises(ValidationError):
        await create_file_generate_cache(dir=str(tmp_path)).get("k")


@CASES
async def test_file_cache_hits_work_across_providers(case, tmp_path) -> None:
    requests: list = []
    cache = create_cached_generate_middleware(cache=create_file_generate_cache(dir=str(tmp_path)))
    model = wrap_language_model(case.create_provider(_fake_fetch(case, requests))(case.model_id), [cache])

    first = await generate_text(model=model, prompt="hi")
    second = await generate_text(model=model, prompt="hi")
    assert len(requests) == 1
    assert (second.text, second.usage, second.finish_reason) == (first.text, first.usage, first.finish_reason)

    outputs = []
    for _ in range(2):
        async with stream_text(model=model, prompt="stream") as stream:
            outputs.append(await stream.collect())
    assert len(requests) == 2
    assert outputs[0].text == outputs[1].text == "contract ok"
    assert outputs[0].usage == outputs[1].usage
    assert outputs[0].finish_reason == outputs[1].finish_reason


@CASES
async def test_wrapped_models_keep_the_portable_boundary(case) -> None:
    requests: list = []
    provider = case.create_provider(_fake_fetch(case, requests))
    wrapped = wrap_language_model(wrap_language_model(provider(case.model_id), [_passthrough]), [_passthrough])
    tools = {"web": hosted_tool(name="web", provider=case.provider_name, type="web_search")}
    with pytest.raises(ValidationError, match="Portable"):
        await generate_text(model=wrapped, prompt="hi", tools=tools)
    with pytest.raises(ValidationError, match="Portable"):
        await generate_text(model=wrapped, prompt="hi", provider_options={"x": 1})
    with pytest.raises(ValidationError, match="Portable"):
        stream_text(model=wrapped, prompt="hi", tools=tools)
    assert requests == []
    native = wrap_language_model(provider.native.language_model(case.model_id), [_passthrough])
    assert native.portable is False


async def test_stream_runs_telemetry_and_forwards_events_live() -> None:
    model = ScriptedModel()
    model.gate = asyncio.Event()
    seen: list = []
    wrapped = wrap_language_model(model, [create_telemetry_middleware(on_event=seen.append)])
    events = aiter(await wrapped.stream(REQUEST))
    assert (await asyncio.wait_for(anext(events), 2)).text_delta == "he"
    assert [event["type"] for event in seen] == ["generate-start"]
    model.gate.set()
    rest = [event async for event in events]
    assert rest == model.events[1:]
    assert seen[1]["type"] == "generate-finish"
    assert seen[1]["output"].text == "hello"
    assert seen[1]["output"].usage == TokenUsage(1, 2, 3)


async def test_closing_a_stream_stops_provider_work() -> None:
    for consume in (True, False):
        model = ScriptedModel()
        model.gate = asyncio.Event()
        events = await wrap_language_model(model, [_passthrough]).stream(REQUEST)
        if consume:
            await anext(events)
            await events.aclose()
            assert model.closed
        else:
            await events.aclose()
            assert events._task.cancelled()


async def test_stream_failures_propagate_through_middleware() -> None:
    seen: list = []
    telemetry = create_telemetry_middleware(on_event=lambda event: seen.append(event["type"]))
    with pytest.raises(RuntimeError, match="open"):
        await wrap_language_model(ScriptedModel(open_error=RuntimeError("open")), [telemetry]).stream(REQUEST)
    for model in (
        ScriptedModel([StreamTextDeltaEvent(text_delta="x")], stream_error=RuntimeError("late")),
        ScriptedModel([StreamTextDeltaEvent(text_delta="x"), StreamErrorEvent(error=RuntimeError("late"))]),
    ):
        events = await wrap_language_model(model, [telemetry]).stream(REQUEST)
        assert (await anext(events)).text_delta == "x"
        with pytest.raises(RuntimeError, match="late"):
            await anext(events)
    assert seen == ["generate-start", "generate-error"] * 3

    async def fallback(context, next):
        try:
            return await next()
        except RuntimeError:
            return GenerateResult(text="fallback", finish_reason="stop")

    events = await _events(wrap_language_model(ScriptedModel(open_error=RuntimeError("x")), [fallback]))
    assert events[0].text_delta == "fallback"


async def test_stream_cache_replays_tool_loops_and_skips_truncated_streams() -> None:
    call = ToolCall(id="c1", name="lookup", input={})
    model = MockLanguageModel(
        stream_events=[
            [StreamToolCallEvent(tool_call=call), StreamFinishEvent(finish_reason="tool-calls")],
            [
                StreamProviderDataEvent(provider="mock", data={"a": 1}),
                StreamTextDeltaEvent(text_delta="done", provider_metadata={"k": 1}),
                StreamFinishEvent(finish_reason="stop"),
            ],
        ]
    )
    cache = create_cached_generate_middleware(
        cache=create_in_memory_generate_cache(), get_key=lambda input, _: str(len(input.messages))
    )
    wrapped = wrap_language_model(model, [cache])
    tools = {"lookup": tool(name="lookup", schema={"type": "object"}, execute=lambda _: {"ok": True})}
    outputs = []
    for _ in range(2):
        async with stream_text(model=wrapped, prompt="hi", tools=tools, max_steps=2) as stream:
            outputs.append(await stream.collect())
    assert outputs[0].messages == outputs[1].messages
    assert outputs[1].text == "done"

    truncated = ScriptedModel([StreamTextDeltaEvent(text_delta="partial")])
    wrapped = wrap_language_model(truncated, [create_cached_generate_middleware(cache=create_in_memory_generate_cache())])
    for _ in range(2):
        with pytest.raises(ParseError, match="without a finish event"):
            await _events(wrapped)
    assert truncated.calls == 2


async def test_stream_cache_replays_provider_tool_results(tmp_path) -> None:
    model = ScriptedModel([
        StreamToolResultEvent(tool_result=ToolExecutionResult("c1", "web_search", output={"hits": 1})),
        StreamTextDeltaEvent(text_delta="done"),
        StreamFinishEvent(finish_reason="stop"),
    ])
    cache = create_cached_generate_middleware(cache=create_file_generate_cache(dir=str(tmp_path)))
    wrapped = wrap_language_model(model, [cache])
    assert await _events(wrapped) == model.events
    assert await _events(wrapped) == model.events
    assert model.calls == 1


async def test_circuit_breaker_isolates_models_and_raises_sdk_error() -> None:
    breaker = create_circuit_breaker_middleware(failure_threshold=1, cooldown_ms=60_000)
    failing = wrap_language_model(ScriptedModel(model_id="a", open_error=RuntimeError("down")), [breaker])
    healthy = wrap_language_model(ScriptedModel(model_id="b"), [breaker])
    with pytest.raises(RuntimeError, match="down"):
        await failing.generate(REQUEST)
    assert (await healthy.generate(REQUEST)).finish_reason == "stop"
    for call in (failing.generate, failing.stream):
        with pytest.raises(CircuitBreakerOpenError) as raised:
            await call(REQUEST)
        assert isinstance(raised.value, ZhivexAIError) and isinstance(raised.value, RuntimeError)
        assert raised.value.model_id == "a" and 0 < raised.value.retry_after_ms <= 60_000


async def test_circuit_breaker_counts_mid_stream_failures() -> None:
    model = ScriptedModel([StreamTextDeltaEvent(text_delta="x")], stream_error=RuntimeError("cut"))
    wrapped = wrap_language_model(model, [create_circuit_breaker_middleware(failure_threshold=1)])
    with pytest.raises(RuntimeError, match="cut"):
        await _events(wrapped)
    with pytest.raises(CircuitBreakerOpenError):
        await wrapped.stream(REQUEST)


async def test_stream_without_finish_event_fails_in_middleware() -> None:
    seen: list = []
    model = ScriptedModel([StreamTextDeltaEvent(text_delta="x")])
    wrapped = wrap_language_model(model, [
        create_telemetry_middleware(on_event=lambda event: seen.append(event["type"])),
        create_circuit_breaker_middleware(failure_threshold=1),
    ])
    with pytest.raises(ParseError, match="without a finish event"):
        await stream_text(model=wrapped, prompt="hi").collect()
    assert seen == ["generate-start", "generate-error"]
    with pytest.raises(CircuitBreakerOpenError):
        await wrapped.stream(REQUEST)


async def test_cache_skips_failed_results() -> None:
    class Failing(ScriptedModel):
        async def generate(self, input):
            self.calls += 1
            return GenerateResult(text="", finish_reason="error")

    model = Failing([StreamFinishEvent(finish_reason="error")])
    wrapped = wrap_language_model(model, [create_cached_generate_middleware(cache=create_in_memory_generate_cache())])
    for _ in range(2):
        await wrapped.generate(REQUEST)
        await _events(wrapped)
    assert model.calls == 4
