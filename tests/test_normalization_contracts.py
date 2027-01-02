"""Cross-provider contracts for finish reasons, retries and gateway refusals."""
from __future__ import annotations

import asyncio
import copy
import json
import pickle

import httpx
import pytest

from tests.contracts.test_tier1_provider_contracts import (
    FakeResponse,
    WeatherToolInput,
    _contract_cases,
    _fake_fetch,
)
from tests.test_gateway import ScriptedStreamModel, WorkingModel, routed_test_stream
from zhivex_ai import (
    GatewayConfig,
    GatewayImageAttachment,
    GatewayMessage,
    GatewayModelTarget,
    HTTPTransport,
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    ValidationError,
    create_gateway,
    generate_text,
    stream_text,
    tool,
)
from zhivex_ai import runtime
from zhivex_ai.errors import ZhivexAIError
from zhivex_ai.gateway import _normalize_error, supports_vision_input
from zhivex_ai.messages import normalize_finish_reason
from zhivex_ai.providers.base import ProviderAdapter
from zhivex_ai.types import StreamFinishEvent, StreamProviderDataEvent, StreamTextDeltaEvent

CASES = _contract_cases()
BY_NAME = {case.provider_name: case for case in CASES}
each_provider = pytest.mark.parametrize("case", CASES, ids=lambda case: case.provider_name)
each_mode = pytest.mark.parametrize("stream", [False, True], ids=["generate", "stream"])
TOOLS = {"weather": tool(name="weather", schema=WeatherToolInput, execute=lambda input: {"ok": True})}
ARGS = {"city": "Rosario"}


def _family(case, url):
    if url.endswith("/chat/completions"):
        return "chat"
    if url.endswith("/responses"):
        return "openai"
    return case.response_family


def _sse(*events):
    frames = []
    for event in events:
        name, data = event if isinstance(event, tuple) else (None, event)
        frames.append((f"event: {name}\n" if name else "") + f"data: {json.dumps(data)}\n\n")
    return FakeResponse(200, body_text="".join(frames))


def _tool_turn(family, stream):
    if family == "openai":
        item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "weather", "arguments": json.dumps(ARGS)}
        payload = {"id": "resp_1", "status": "completed", "output": [item]}
        if stream:
            return _sse({"type": "response.output_item.done", "output_index": 0, "item": item},
                        {"type": "response.completed", "response": payload})
    elif family == "anthropic":
        block = {"type": "tool_use", "id": "call_1", "name": "weather", "input": ARGS}
        payload = {"content": [block], "stop_reason": "tool_use"}
        if stream:
            return _sse(("content_block_start", {"index": 0, "content_block": block}),
                        ("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": json.dumps(ARGS)}}),
                        ("content_block_stop", {"index": 0}),
                        ("message_delta", {"delta": {"stop_reason": "tool_use"}}),
                        ("message_stop", {"type": "message_stop"}))
    elif family == "gemini":
        payload = {"candidates": [{"content": {"parts": [{"functionCall": {"name": "weather", "args": ARGS}}]}, "finishReason": "STOP"}]}
        if stream:
            return _sse(payload)
    else:
        call = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": json.dumps(ARGS)}}
        payload = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": "stop"}]}
        if stream:
            return _sse({"choices": [{"delta": {"tool_calls": [{"index": 0, **call}]}, "finish_reason": "stop"}]})
    return FakeResponse(200, payload)


def _declined_turn(family, stream, kind="refusal"):
    if family == "openai":
        if kind == "filter":
            payload = {"id": "resp_1", "status": "incomplete", "incomplete_details": {"reason": "content_filter"}, "output": []}
            return _sse({"type": "response.incomplete", "response": payload}) if stream else FakeResponse(200, payload)
        item = {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}
        payload = {"id": "resp_1", "status": "completed", "output": [item]}
        if stream:
            return _sse({"type": "response.refusal.delta", "delta": "No."}, {"type": "response.completed", "response": payload})
    elif family == "anthropic":
        payload = {"content": [], "stop_reason": "refusal"}
        if stream:
            return _sse(("message_delta", {"delta": {"stop_reason": "refusal", "stop_details": {"type": "refusal"}}}),
                        ("message_stop", {"type": "message_stop"}))
    elif family == "gemini":
        payload = {"promptFeedback": {"blockReason": "SAFETY"}} if kind == "filter" else {
            "candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}]}
        if stream:
            return _sse(payload)
    else:
        message = {"role": "assistant", "content": None} if kind == "filter" else {"role": "assistant", "content": None, "refusal": "No."}
        finish = "content_filter" if kind == "filter" else "stop"
        payload = {"choices": [{"message": message, "finish_reason": finish}]}
        if stream:
            return _sse({"choices": [{"delta": message, "finish_reason": finish}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}})
    return FakeResponse(200, payload)


def _scripted(case, *turns):
    fallback = _fake_fetch(case, [])
    pending = list(turns)
    calls = []

    async def fetch(url, **kwargs):
        calls.append(url)
        if pending:
            turn = pending.pop(0)
            return turn(_family(case, url), kwargs.get("stream", False)) if callable(turn) else turn
        return await fallback(url, **kwargs)

    return case.create_provider(fetch), calls


async def _run(model, stream, **kwargs):
    if stream:
        return await stream_text(model=model, prompt="hello", **kwargs).collect()
    return await generate_text(model=model, prompt="hello", **kwargs)


@pytest.mark.parametrize("raw,expected", [
    ("stop_sequence", "stop"), ("pause_turn", "length"), ("model_length", "length"),
    ("function_call", "tool-calls"), ("SAFETY", "content-filter"), ("RECITATION", "content-filter"),
    ("PROHIBITED_CONTENT", "content-filter"), ("guardrail_intervened", "content-filter"),
    ("content_filtered", "content-filter"), ("MALFORMED_FUNCTION_CALL", "error"),
    ("insufficient_system_resource", "error"), ("something_new", "unknown"), (None, None),
])
def test_provider_finish_reasons_share_one_vocabulary(raw, expected):
    assert normalize_finish_reason(raw) == expected


@each_provider
@each_mode
async def test_tool_loop_reports_tool_calls_then_stop(case, stream):
    provider, calls = _scripted(case, _tool_turn)
    result = await _run(provider(case.model_id), stream, tools=TOOLS, max_steps=2)
    assert len(calls) == 2
    assert [step.response.finish_reason for step in result.steps] == ["tool-calls", "stop"]
    assert result.finish_reason == "stop"
    assert result.steps[0].response.provider_finish_reason


def _expected_decline(case, kind):
    return "content-filter" if kind == "filter" or case.response_family == "gemini" else "refusal"


@each_provider
@each_mode
@pytest.mark.parametrize("kind", ["refusal", "filter"])
async def test_declines_are_normalized(case, stream, kind):
    if case.response_family == "anthropic" and kind == "filter":
        pytest.skip("Anthropic reports declines as refusals only.")
    provider, _ = _scripted(case, lambda family, streaming: _declined_turn(family, streaming, kind))
    result = await _run(provider(case.model_id), stream)
    assert result.finish_reason == _expected_decline(case, kind)
    assert result.provider_finish_reason


def _route(primary_case, primary):
    backup_case = BY_NAME["kimi" if primary_case.provider_name == "anthropic" else "anthropic"]
    backup, _ = _scripted(backup_case)
    adapters = {primary_case.provider_name: primary, backup_case.provider_name: backup}
    route = dict(
        messages=[GatewayMessage(role="user", content="hello")],
        primary=GatewayModelTarget(provider=primary_case.provider_name, model_id=primary_case.model_id),
        fallbacks=[GatewayModelTarget(provider=backup_case.provider_name, model_id=backup_case.model_id)],
    )
    return adapters, route, backup_case.provider_name


async def _gateway_run(gateway, stream, route):
    return await gateway.stream_text(**route).collect() if stream else await gateway.generate(**route)


@each_provider
@each_mode
@pytest.mark.parametrize("kind", ["refusal", "filter"])
async def test_gateway_falls_back_on_every_provider_decline(case, stream, kind):
    if case.response_family == "anthropic" and kind == "filter":
        pytest.skip("Anthropic reports declines as refusals only.")
    decline = lambda family, streaming: _declined_turn(family, streaming, kind)  # noqa: E731
    provider, _ = _scripted(case, decline, decline)
    adapters, route, backup = _route(case, provider)

    kept = await _gateway_run(create_gateway(GatewayConfig(adapters=adapters, max_retries=0)), stream, route)
    assert kept.provider_used == case.provider_name
    assert kept.finish_reason == _expected_decline(case, kind)

    gateway = create_gateway(GatewayConfig(adapters=adapters, max_retries=0, fallback_on_refusal=True))
    result = await _gateway_run(gateway, stream, route)
    assert result.provider_used == backup
    assert [attempt.reason for attempt in result.attempts] == ["provider_refusal", None]


async def test_gateway_stream_keeps_held_metadata_in_order():
    meta = StreamProviderDataEvent(provider="openai", data={"id": "resp_1"})
    text = StreamTextDeltaEvent(text_delta="ok")
    done = StreamFinishEvent(finish_reason="stop")
    for script in ([meta, text, done], [meta, done]):
        stream = routed_test_stream("text", ScriptedStreamModel(*script), None, [], fallback_on_refusal=True)
        assert [event async for event in stream.event_stream()] == script

    refusal = StreamFinishEvent(finish_reason="content-filter")
    stream = routed_test_stream("text", ScriptedStreamModel(meta, refusal), None, [], fallback_on_refusal=True)
    assert [event async for event in stream.event_stream()] == [meta, refusal]


@pytest.fixture
def delays(monkeypatch):
    recorded = []

    async def fake_sleep(ms):
        recorded.append(ms)

    monkeypatch.setattr(runtime, "sleep", fake_sleep)
    return recorded


def _limited(retry_after="2", status=429):
    return FakeResponse(status, {"error": {"message": "slow down"}}, headers={"Retry-After": retry_after})


@each_provider
@each_mode
async def test_retry_after_is_exposed_and_honored(case, stream, delays):
    provider, calls = _scripted(case, _limited(), _limited())
    with pytest.raises(ProviderHTTPError) as failure:
        await _run(provider(case.model_id), stream)
    assert failure.value.retry_after_ms == 2000
    assert len(calls) == 1

    result = await _run(provider(case.model_id), stream, max_retries=1)
    assert result.finish_reason == "stop"
    assert delays == [2000]


@each_provider
async def test_retries_stop_at_the_limit_and_on_excessive_retry_after(case, delays):
    provider, calls = _scripted(case, _limited("0", 503), _limited("0", 503))
    with pytest.raises(ProviderHTTPError) as failure:
        await generate_text(model=provider(case.model_id), prompt="hello", max_retries=1)
    assert failure.value.status == 503 and len(calls) == 2

    delays.clear()
    provider, calls = _scripted(case, _limited("3600"))
    with pytest.raises(ProviderHTTPError) as failure:
        await generate_text(model=provider(case.model_id), prompt="hello", max_retries=3)
    assert failure.value.retry_after_ms == 3_600_000
    assert len(calls) == 1 and delays == []


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "1e308", "Infinity"])
def test_non_finite_retry_after_is_ignored(value):
    assert ProviderHTTPError("x", 429, response_headers={"retry-after": value}).retry_after_ms is None


def test_retry_delay_is_capped():
    error = ProviderHTTPError("x", 429, retry_after_ms=10**9)
    assert runtime.retry_delay_ms(error, attempt=0, retry_backoff_ms=100) == runtime.MAX_RETRY_DELAY_MS
    assert runtime.retry_delay_ms(Exception(), attempt=5000, retry_backoff_ms=100) == runtime.MAX_RETRY_DELAY_MS


def _transport(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return HTTPTransport(client=client)


@each_provider
@each_mode
async def test_connection_errors_are_typed_and_retried(case, stream, delays):
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectError("connection refused", request=request)

    model = case.create_provider(_transport(handler))(case.model_id)
    with pytest.raises(ProviderConnectionError) as failure:
        await _run(model, stream, max_retries=2, retry_backoff_ms=5)
    assert len(calls) == 3 and delays == [5, 10]
    error = failure.value
    assert isinstance(error, (ZhivexAIError,)) and isinstance(error, httpx.ConnectError)
    assert error.retryable and not error.timed_out
    assert error.request is calls[-1]
    for clone in (copy.copy(error), pickle.loads(pickle.dumps(error))):
        assert isinstance(clone, ProviderConnectionError) and clone.retryable


async def test_read_timeouts_are_typed_but_not_retried(delays):
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("", request=request)

    model = BY_NAME["openai"].create_provider(_transport(handler))("gpt-5.6-terra")
    with pytest.raises(ProviderConnectionError) as failure:
        await generate_text(model=model, prompt="hello", max_retries=2)
    assert len(calls) == 1
    assert failure.value.timed_out and not failure.value.retryable
    assert isinstance(failure.value, httpx.TimeoutException)
    assert _normalize_error(failure.value).retryable


async def test_dropped_stream_raises_connection_error():
    class Dropped(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
            raise httpx.RemoteProtocolError("peer closed connection")

    transport = _transport(lambda request: httpx.Response(200, stream=Dropped()))
    model = BY_NAME["openai"].create_provider(transport)("gpt-5.6-terra")
    with pytest.raises(ProviderConnectionError):
        await stream_text(model=model, prompt="hello").collect()


@each_provider
@each_mode
async def test_malformed_json_raises_typed_error(case, stream, delays):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=b"event: message_delta\ndata: {oops\n\n" if stream else b"<html>")

    model = case.create_provider(_transport(handler))(case.model_id)
    with pytest.raises(ProviderResponseError) as failure:
        await _run(model, stream, max_retries=2)
    assert isinstance(failure.value, json.JSONDecodeError)
    assert len(calls) == 1


def test_tool_validation_keeps_value_error_compatibility():
    with pytest.raises(ValueError) as failure:
        tool(source="remote", name="x")
    assert isinstance(failure.value, ValidationError)


@pytest.mark.parametrize("provider,model,expected", [
    ("deepseek", "deepseek-flash", True), ("deepseek", "deepseek-v4-pro", False),
    ("bedrock", "anthropic.claude-sonnet-5", True), ("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0", True),
    ("bedrock", "anthropic.claude-3-5-sonnet-20240620-v1:0", True), ("bedrock", "anthropic.claude-fable-5", True),
    ("bedrock", "anthropic.claude-v2:1", False), ("bedrock", "anthropic.claude-instant-v1", False),
    ("bedrock", "amazon.nova-pro-v1:0", True), ("bedrock", "meta.llama3-70b-instruct-v1:0", False),
])
def test_vision_heuristic(provider, model, expected):
    assert supports_vision_input(provider, model) is expected


async def test_gateway_routes_images_to_deepseek_flash():
    provider, calls = _scripted(BY_NAME["deepseek"])
    gateway = create_gateway(GatewayConfig(adapters={"deepseek": provider}, max_retries=0))
    image = GatewayImageAttachment(data_url="data:image/png;base64,aaaa", mime_type="image/png")
    result = await gateway.generate(
        messages=[GatewayMessage(role="user", content="describe", images=[image])],
        primary=GatewayModelTarget(provider="deepseek", model_id="deepseek-flash"),
    )
    assert result.provider_used == "deepseek" and calls


@pytest.mark.parametrize("message,expected", [
    ("failed to generate output", False), ("could not separate values", False), ("request 15030 invalid", False),
    ("Rate limit exceeded", True), ("rate_limit_exceeded", True), ("ratelimited", True),
    ("503 upstream failed", True), ("HTTP 429", True), ("connection reset", True), ("request timed out", True),
])
def test_error_text_heuristic_matches_whole_words(message, expected):
    assert _normalize_error(RuntimeError(message)).retryable is expected


async def test_gateway_skips_retry_when_retry_after_is_excessive(delays):
    class Throttled(WorkingModel):
        async def generate(self, input):
            raise ProviderHTTPError("slow down", 429, retry_after_ms=600_000)

    gateway = create_gateway(GatewayConfig(adapters={
        "openai": ProviderAdapter(name="openai", language_model_factory=lambda _: Throttled()),
        "anthropic": ProviderAdapter(name="anthropic", language_model_factory=lambda _: WorkingModel()),
    }))
    result = await gateway.generate(
        messages=[GatewayMessage(role="user", content="hi")],
        primary=GatewayModelTarget(provider="openai", model_id="a"),
        fallbacks=[GatewayModelTarget(provider="anthropic", model_id="b")],
    )
    assert result.provider_used == "anthropic" and len(result.attempts) == 2 and delays == []


@pytest.mark.parametrize("kind", ["text", "object"])
async def test_gateway_stream_idle_timeout(kind):
    primary = ScriptedStreamModel(StreamTextDeltaEvent(text_delta='{"status":"a"}'), asyncio.Event())
    fallback = ScriptedStreamModel()
    attempts = []
    stream = routed_test_stream(kind, primary, fallback, attempts, stream_idle_timeout_ms=30)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(stream.collect(), 2)
    assert primary.closed.is_set() and fallback.calls == 0
    assert attempts[0]["errorType"] == "timeout" and "idle" in attempts[0]["errorMessage"]


def test_gateway_rejects_invalid_idle_timeout():
    with pytest.raises(ValidationError):
        create_gateway(GatewayConfig(adapters={}, stream_idle_timeout_ms=0))
