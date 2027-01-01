from __future__ import annotations

import asyncio
from contextvars import ContextVar

import pytest

from tests.contracts.test_tier1_provider_contracts import _contract_cases, _fake_fetch
from zhivex_ai import (
    Agent,
    AgentErrorEvent,
    AgentFinishEvent,
    AgentRunCancelled,
    AgentRunStartEvent,
    AgentRunState,
    AgentRuntime,
    AgentTextDeltaEvent,
    AgentTraceStep,
    ModelMessage,
    ValidationError,
    create_agent_trace_artifact,
    create_agent_trace_collector,
    create_in_memory_agent_run_store,
    create_text_message,
    generate_text,
    run_agent,
    stream_agent,
    stream_text,
    summarize_agent_trace,
    tool,
)
from zhivex_ai.agent_evaluation import MockLanguageModel
from zhivex_ai.observability import _safe_otel_attributes
from zhivex_ai.types import GenerateResult, StreamFinishEvent, StreamTextDeltaEvent, TokenUsage, ToolCall, ToolCallPart

CURRENT: ContextVar[str | None] = ContextVar("current_span", default=None)


class Span:
    def __init__(self, name, attributes):
        self.name, self.attributes, self.error, self.ended = name, dict(attributes), None, False
        self.token = CURRENT.set(name)

    def end(self, *, attributes=None, error=None):
        assert not self.ended
        CURRENT.reset(self.token)
        self.attributes.update(attributes or {})
        self.error, self.ended = error, True


class Observer:
    def __init__(self):
        self.spans: list[Span] = []

    def start_span(self, name, attributes=None):
        self.spans.append(Span(name, attributes))
        return self.spans[-1]


class FailingModel(MockLanguageModel):
    async def generate(self, input):
        raise RuntimeError("private detail")

    async def stream(self, input):
        raise RuntimeError("private detail")


def _tool_turn(call_id="c1"):
    call = ToolCallPart(tool_call=ToolCall(id=call_id, name="lookup", input={}))
    return GenerateResult(messages=[ModelMessage(role="assistant", parts=[call])], finish_reason="tool-calls")


def _answer(text="done"):
    return GenerateResult(message=create_text_message("assistant", text), text=text, finish_reason="stop", usage=TokenUsage(2, 3, 5))


def _tools(execute):
    return {"lookup": tool(name="lookup", schema={"type": "object"}, execute=execute)}


def test_finish_reasons_are_the_only_list_attribute():
    key = "gen_ai.response.finish_reasons"
    assert _safe_otel_attributes({key: ["stop", "x" * 200, {"a": 1}]}) == {key: ["stop"]}
    assert _safe_otel_attributes({key: ("length",)}) == {key: ["length"]}
    assert len(_safe_otel_attributes({key: ["stop"] * 50})[key]) == 16
    assert _safe_otel_attributes({key: [], "run.id": ["a"], "prompt": ["a"]}) == {}


async def test_artifact_summary_counts_tool_errors():
    def fail(_):
        raise RuntimeError("tool failed")

    store = create_in_memory_agent_run_store()
    model = MockLanguageModel(responses=[_tool_turn("c1"), _tool_turn("c2"), _answer()])
    agent = Agent(name="a", model=model, tools=_tools(fail), run_store=store)
    result = await run_agent(agent=agent, prompt="hi")
    state = await store.load(result.run_id)
    artifact = create_agent_trace_artifact(state)
    assert summarize_agent_trace(state).tool_errors == 2
    assert summarize_agent_trace(artifact).tool_errors == 2

    artifact.tool_errors = None
    artifact.steps = [
        AgentTraceStep(index=1, status="failed", tool_calls=[{"id": "c", "name": "t"}], tool_results=1, error="tool failed"),
        AgentTraceStep(index=2, status="failed", tool_calls=[], tool_results=0, error="model failed"),
    ]
    assert summarize_agent_trace(artifact).tool_errors == 1
    empty = create_agent_trace_artifact(AgentRunState(run_id="r", agent_name="a", provider="p", model_id="m"))
    assert summarize_agent_trace(empty).tool_errors == 0


async def test_collector_separates_concurrent_runs():
    collector = create_agent_trace_collector()
    runtime = AgentRuntime()

    async def wait(_):
        await asyncio.sleep(0.01)
        return {"ok": True}

    def agent(name):
        return Agent(name=name, model=MockLanguageModel(responses=[_tool_turn(name), _answer(name)]), tools=_tools(wait))

    results = await asyncio.gather(*(runtime.run(agent=agent(n), prompt="hi", emit=collector) for n in ("one", "two")))
    assert collector.get_events("unknown") == []
    for name, result in zip(("one", "two"), results):
        events = [item["event"] for item in collector.get_events(result.run_id)]
        assert [event.type for event in events] == [event.type for event in result.trace.events]
        assert [event.tool_call.id for event in events if event.type == "tool-call"] == [name]


async def test_collector_groups_replayed_and_pinned_events():
    collector = create_agent_trace_collector()
    await collector(AgentTextDeltaEvent(text_delta="orphan"))
    assert len(collector.get_events("unknown")) == 1
    async with stream_agent(agent=Agent(name="a", model=MockLanguageModel()), prompt="hi") as stream:
        async for event in stream.event_stream():
            await collector(event)
        result = await stream.collect()
    assert len(collector.get_events(result.run_id)) == len(result.trace.events)
    await collector(AgentErrorEvent(error=AgentRunCancelled("other")))
    assert len(collector.get_events("other")) == 1
    collector.reset("other")
    await collector(AgentTextDeltaEvent())
    assert len(collector.get_events("unknown")) == 2

    pinned = create_agent_trace_collector(run_id="fixed")
    await pinned(AgentRunStartEvent(run_id="r1"))
    await pinned(AgentTextDeltaEvent())
    assert len(pinned.get_events("fixed")) == 2


async def test_collector_is_bounded():
    collector = create_agent_trace_collector(max_runs=2, max_events_per_run=2)
    for run_id in ("a", "b", "c"):
        for _ in range(2):
            await collector(AgentRunStartEvent(run_id=run_id))
        await collector(AgentFinishEvent(run_id=run_id))
    assert collector.get_events("a") == []
    assert [item["type"] for item in collector.get_events("c")] == ["run-start", "finish"]
    assert collector.events_dropped == 5
    collector.reset()
    assert collector.get_events() == [] and collector.events_dropped == 0
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValidationError):
            create_agent_trace_collector(max_runs=invalid)
    unbounded = create_agent_trace_collector(max_runs=None, max_events_per_run=None)
    await unbounded(AgentRunStartEvent(run_id="a"))
    assert len(unbounded.get_events()) == 1


@pytest.mark.parametrize("case", _contract_cases(), ids=lambda case: case.provider_name)
async def test_generation_spans_across_providers(case):
    model = case.create_provider(_fake_fetch(case, []))(case.model_id)
    observer = Observer()
    generated = await generate_text(model=model, prompt="private prompt", observer=observer)
    async with stream_text(model=model, prompt="private prompt", observer=observer) as stream:
        streamed = await stream.collect()
    assert CURRENT.get() is None
    assert [span.name for span in observer.spans] == ["zhivex.generate_text", "zhivex.stream_text"]
    for span, result in zip(observer.spans, (generated, streamed)):
        assert span.ended and span.error is None
        assert span.attributes["gen_ai.provider.name"] == case.provider_name
        assert span.attributes["gen_ai.request.model"] == case.model_id
        assert span.attributes["gen_ai.response.finish_reasons"] == [result.finish_reason]
        assert span.attributes["gen_ai.usage.total_tokens"] == result.usage.total_tokens
        assert "private prompt" not in str(span.attributes)


async def test_generation_span_is_current_inside_tools():
    seen = []
    model = MockLanguageModel(responses=[_tool_turn(), _answer()])
    await generate_text(model=model, prompt="hi", tools=_tools(lambda _: seen.append(CURRENT.get())), max_steps=2, observer=Observer())

    async def on_event(_):
        seen.append(CURRENT.get())

    async with stream_text(model=MockLanguageModel(), prompt="hi", on_event=on_event, observer=Observer()) as stream:
        await stream.collect()
    assert seen[0] == "zhivex.generate_text" and set(seen[1:]) == {"zhivex.stream_text"}
    assert CURRENT.get() is None


async def test_generation_spans_record_failures_and_cancellation():
    observer = Observer()
    with pytest.raises(RuntimeError):
        await generate_text(model=FailingModel(), prompt="hi", observer=observer)
    async with stream_text(model=FailingModel(), prompt="hi", observer=observer) as stream:
        with pytest.raises(RuntimeError):
            await stream.collect()
    with pytest.raises(ValidationError):
        stream_text(model=MockLanguageModel(), prompt="a", messages=[], observer=observer)
    for span in observer.spans:
        assert span.ended and span.error is not None and span.attributes["zhivex.run.status"] == "failed"

    class SlowModel(MockLanguageModel):
        async def stream(self, input):
            async def events():
                yield StreamTextDeltaEvent(text_delta="x")
                await asyncio.sleep(10)
                yield StreamFinishEvent(finish_reason="stop")

            return events()

    stream = stream_text(model=SlowModel(), prompt="hi", observer=observer)
    await anext(aiter(stream.event_stream()))
    await stream.aclose()
    async with stream_text(model=SlowModel(), prompt="hi", observer=observer):
        pass
    async with stream_text(model=SlowModel(), prompt="hi", total_timeout_ms=10, observer=observer) as stream:
        with pytest.raises(TimeoutError):
            await stream.collect()
    assert [span.attributes["zhivex.run.status"] for span in observer.spans[3:]] == ["cancelled", "cancelled", "failed"]


async def test_observer_failures_do_not_affect_generation():
    class Broken:
        def start_span(self, name, attributes=None):
            raise RuntimeError("exporter down")

    class BrokenEnd:
        def start_span(self, name, attributes=None):
            return self

        def end(self, **_):
            raise RuntimeError("exporter down")

    for observer in (Broken(), BrokenEnd()):
        assert (await generate_text(model=MockLanguageModel(), prompt="hi", observer=observer)).text == "ok"


async def test_otel_exports_finish_reasons():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from zhivex_ai import OTelAgentObserver

    provider, exporter = TracerProvider(), InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    observer = OTelAgentObserver(provider.get_tracer("test"))
    await run_agent(agent=Agent(name="a", model=MockLanguageModel()), prompt="hi", observer=observer)
    async with stream_text(model=MockLanguageModel(), prompt="hi", observer=observer) as stream:
        await stream.collect()
    with pytest.raises(RuntimeError):
        await generate_text(model=FailingModel(), prompt="hi", observer=observer)
    spans = {span.name: span for span in exporter.get_finished_spans()}
    for name in ("zhivex.agent.run", "zhivex.agent.model", "zhivex.stream_text"):
        assert tuple(spans[name].attributes["gen_ai.response.finish_reasons"]) == ("stop",)
    assert spans["zhivex.generate_text"].attributes["error.type"] == "RuntimeError"
    assert "private detail" not in spans["zhivex.generate_text"].to_json()
    provider.shutdown()
