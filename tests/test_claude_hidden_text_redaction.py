"""Redaction of Claude 5.6 text blocks hidden from structured output."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from tests.test_agent_safety_hardening import LEAK, SECRET, redacting
from tests.test_model_families import Answer, claude, claude_stream
from zhivex_ai import Agent, create_anthropic, run_agent, stream_agent


@pytest.mark.parametrize("streaming", [False, True])
async def test_hidden_structured_text_is_redacted_and_replayed(streaming):
    def reply(*blocks):
        return claude_stream("end_turn", *blocks) if streaming else claude(*blocks)

    output = {"type": "text", "text": '{"value":"ok"}'}
    fetch = AsyncMock(side_effect=[reply({"type": "text", "text": LEAK}, output), reply(output)])
    agent = redacting(Agent(name="a", model=create_anthropic(api_key="test", fetch=fetch)("claude-sonnet-5-6"), output_type=Answer))

    async def run(**kwargs):
        return await stream_agent(agent=agent, **kwargs).collect() if streaming else await run_agent(agent=agent, **kwargs)

    result = await run(prompt="q")
    assert result.output == Answer(value="ok")
    assert SECRET not in repr(result.session.messages)
    await run(prompt="again", session=result.session)
    replay = fetch.await_args.kwargs["json_body"]["messages"][1]["content"]
    assert [block["text"] for block in replay] == ["[REDACTED]", output["text"]]
    assert SECRET not in json.dumps(replay)
