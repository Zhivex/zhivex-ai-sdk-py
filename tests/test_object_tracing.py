"""Tracing of structured output calls."""
from __future__ import annotations

import asyncio

import pytest

from tests.test_observability_regressions import Observer, _answer
from zhivex_ai import generate_object, stream_object
from zhivex_ai.errors import ZhivexAIError
from zhivex_ai.agent_evaluation import MockLanguageModel

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(("text", "status"), [('{"n":1}', "completed"), ("nope", "failed"), ('{"n":"x"}', "failed")])
async def test_object_span_includes_validation(streaming, text, status):
    observer = Observer()
    options = dict(model=MockLanguageModel(responses=[_answer(text)]), prompt="hi", schema=SCHEMA, observer=observer)

    async def run():
        return await (stream_object(**options).collect() if streaming else generate_object(**options))

    if status == "failed":
        with pytest.raises(ZhivexAIError):
            await run()
    else:
        await run()
    await asyncio.sleep(0)
    [span] = observer.spans
    assert span.name == ("zhivex.stream_object" if streaming else "zhivex.generate_object")
    assert span.attributes["zhivex.run.status"] == status
