"""Gateway timeouts for streams whose output an adapter holds back."""
from __future__ import annotations

import asyncio

import pytest

from tests.test_model_families import Answer, claude_stream
from zhivex_ai import GatewayConfig, GatewayMessage, GatewayModelTarget, create_anthropic, create_gateway
from zhivex_ai._http import BufferedResponse


class SlowResponse(BufferedResponse):
    async def iter_lines(self):
        async for line in super().iter_lines():
            if line.startswith("event: content_block"):
                await asyncio.sleep(0.15)
            yield line


@pytest.mark.parametrize("config", [
    {"attempt_timeout_ms": 400},
    {"attempt_timeout_ms": 400, "stream_idle_timeout_ms": 400},
])
async def test_held_claude_output_counts_as_stream_activity(config):
    body = claude_stream("end_turn", {"type": "text", "text": '{"value":"ok"}'}).body_bytes

    async def fetch(url, **kwargs):
        return SlowResponse(200, body)

    gateway = create_gateway(GatewayConfig(
        adapters={"anthropic": create_anthropic(api_key="test", fetch=fetch)}, max_retries=0, **config,
    ))
    result = await gateway.stream_object(
        schema=Answer, messages=[GatewayMessage(role="user", content="q")],
        primary=GatewayModelTarget(provider="anthropic", model_id="claude-sonnet-5-6"),
    ).collect()
    assert result.object == Answer(value="ok")
