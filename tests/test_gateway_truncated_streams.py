"""Gateway handling of streams that end without a terminal event."""
from __future__ import annotations

import pytest

from tests.contracts.test_tier1_provider_contracts import FakeResponse
from tests.test_gateway import ScriptedStreamModel, routed_test_stream
from tests.test_generation_reliability import _fetch, _sse
from tests.test_normalization_contracts import _route, _scripted, each_provider
from zhivex_ai import GatewayConfig, ParseError, create_gateway, create_gemini, stream_text
from zhivex_ai.types import StreamFinishEvent, StreamProviderDataEvent, StreamTextDeltaEvent


@each_provider
async def test_gateway_retries_stream_truncated_before_output(case):
    provider, calls = _scripted(case, FakeResponse(200, body_text=""))
    adapters, route, _ = _route(case, provider)
    gateway = create_gateway(GatewayConfig(adapters=adapters, max_retries=1, retry_backoff_ms=0))
    result = await gateway.stream_text(**route).collect()
    assert result.provider_used == case.provider_name and len(calls) == 2
    assert result.attempts[0].retryable and result.attempts[0].error_type == "transport_error"


async def test_gateway_retries_custom_stream_without_finish_event():
    primary = ScriptedStreamModel(StreamProviderDataEvent(provider="openai", data={"id": "r"}))
    fallback = ScriptedStreamModel(StreamTextDeltaEvent(text_delta="ok"), StreamFinishEvent(finish_reason="stop"))
    attempts = []
    stream = routed_test_stream("text", primary, fallback, attempts, max_retries=1, retry_backoff_ms=0, fallback_on_refusal=True)
    assert (await stream.collect()).text == "ok"
    assert primary.calls == 2 and attempts[0]["retryable"] is True


async def test_gateway_does_not_retry_truncation_after_output():
    primary = ScriptedStreamModel(StreamTextDeltaEvent(text_delta="partial"))
    fallback = ScriptedStreamModel()
    stream = routed_test_stream("text", primary, fallback, [], max_retries=1, retry_backoff_ms=0)
    with pytest.raises(ParseError):
        await stream.collect()
    assert primary.calls == 1 and fallback.calls == 0


@pytest.mark.parametrize("model_id", ["gemini-3.5-flash", "gemini-4-neon"])
async def test_blocked_gemini_stream_reports_content_filter(model_id):
    model = create_gemini(api_key="test", fetch=_fetch(_sse({"promptFeedback": {"blockReason": "SAFETY"}})))(model_id)
    result = await stream_text(model=model, prompt="hi").collect()
    assert (result.finish_reason, result.provider_finish_reason) == ("content-filter", "SAFETY")
