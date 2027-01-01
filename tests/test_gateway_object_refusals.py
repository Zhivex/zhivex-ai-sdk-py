"""Refusals on gateway structured output calls."""
from __future__ import annotations

from tests.test_gateway import Payload, ScriptedStreamModel, routed_test_stream
from tests.test_normalization_contracts import _declined_turn, _route, _scripted, each_provider
from zhivex_ai import GatewayConfig, create_gateway
from zhivex_ai.types import StreamFinishEvent, StreamTextDeltaEvent


@each_provider
async def test_generate_object_records_refusals(case):
    provider, calls = _scripted(case, _declined_turn)
    adapters, route, backup = _route(case, provider)
    attempts = []
    gateway = create_gateway(GatewayConfig(adapters=adapters, max_retries=1, retry_backoff_ms=0, on_attempt=attempts.append))
    try:
        await gateway.generate_object(schema=dict, **route)
    except Exception:
        pass  # The contract fixture answers with plain text.
    assert len(calls) == 1
    assert (attempts[0]["reason"], attempts[0]["errorType"]) == ("provider_refusal", "refusal")
    assert attempts[1]["provider"] == backup


async def test_stream_object_falls_back_on_refusal():
    refusal = StreamFinishEvent(finish_reason="content-filter")
    primary = ScriptedStreamModel(refusal)
    fallback = ScriptedStreamModel(StreamTextDeltaEvent(text_delta='{"status":"ok"}'), StreamFinishEvent(finish_reason="stop"))
    attempts = []
    stream = routed_test_stream("object", primary, fallback, attempts, max_retries=0, fallback_on_refusal=True)
    events = [event async for event in stream.event_stream()]
    assert refusal not in events
    assert (await stream.collect()).object == Payload(status="ok")
    assert [attempt["reason"] for attempt in attempts] == ["provider_refusal", None]
