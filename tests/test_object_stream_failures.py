"""Reporting of structured output failures."""
from __future__ import annotations

import pytest

from zhivex_ai import ParseError, ValidationError, create_text_message, stream_object, to_ui_message_stream
from zhivex_ai.agent_evaluation import MockLanguageModel
from zhivex_ai.types import GenerateResult

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


def model(text):
    return MockLanguageModel(responses=[GenerateResult(message=create_text_message("assistant", text), text=text, finish_reason="stop")])


@pytest.mark.parametrize(("text", "expected"), [("nope", ParseError), ('{"n":"x"}', ValidationError)])
async def test_ui_stream_reports_object_failures(text, expected):
    seen = []
    async with stream_object(model=model(text), prompt="hi", schema=SCHEMA) as result:
        chunks = [c async for c in to_ui_message_stream(result, error_mapper=lambda e: seen.append(e) or "failed")]
    assert chunks[-1].type == "error" and chunks[-1].error.message == "failed"
    assert len(seen) == 1 and isinstance(seen[0], expected)


async def test_ui_stream_accepts_valid_objects():
    async with stream_object(model=model('{"n":1}'), prompt="hi", schema=SCHEMA) as result:
        chunks = [c async for c in to_ui_message_stream(result)]
    assert chunks[-1].type == "finish"
