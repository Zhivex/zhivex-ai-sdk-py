from __future__ import annotations

import pytest

from tests.test_agent_history_resume import PROVIDERS, TURN, _wire_shape, make_tool, shape, texts
from tests.test_agent_reliability import ScriptedModel, answer, calls
from tests.test_gemini_provider import FakeResponse
from zhivex_ai import (
    Agent,
    AgentMemoryState,
    SummaryConfig,
    create_agent_session,
    create_in_memory_agent_memory_store,
    create_sqlite_agent_memory_store,
    create_text_message,
    run_agent,
)


def history(count, prefix="m"):
    return [create_text_message("user" if i % 2 == 0 else "assistant", f"{prefix}{i};") for i in range(count)]


def render(messages):
    return "\n".join(f"{message.role}: {message.parts[0].text}" for message in messages)


async def summarize(messages, summary=None, memory=None, **config):
    memory = memory or create_in_memory_agent_memory_store(summary_config=SummaryConfig(**config))
    agent = Agent(name="a", model=ScriptedModel([answer()]), memory=memory)
    return await memory.summarize(session_id="s", state=AgentMemoryState(messages=messages, summary=summary), agent=agent)


async def test_no_gap_between_window_and_summary():
    model = ScriptedModel([answer()])
    agent = Agent(name="a", model=model, memory=create_in_memory_agent_memory_store())
    session = create_agent_session(id="s")
    for turn in range(12):
        await run_agent(agent=agent, prompt=f"q{turn};", session=session)
        seen = "\n".join(texts(model.inputs[-1].messages))
        assert all(f"q{earlier};" in seen for earlier in range(turn))
    assert session.summary.count("q0;") == 1
    assert len(model.inputs[-1].messages) == 1 + 8 + 1


@pytest.mark.parametrize("preserve", [3, 4])
async def test_window_keeps_tool_pairs_together(preserve):
    memory = create_in_memory_agent_memory_store(summary_config=SummaryConfig(max_messages=4, preserve_recent_messages=preserve))
    model = ScriptedModel([calls("lookup", "other"), answer()])
    agent = Agent(name="a", model=model, memory=memory, tools={"lookup": make_tool(), "other": make_tool("other")})
    first = await run_agent(agent=agent, prompt="hi")
    await run_agent(agent=agent, prompt="next", session=first.session)
    assert shape(model.inputs[-1].messages) == [
        "system:text", "assistant:tool-call+tool-call", "tool:tool-result", "tool:tool-result", "assistant:text", "user:text"]
    assert first.session.summary == "user: hi"


@pytest.mark.parametrize("provider", list(PROVIDERS))
async def test_windowed_history_is_valid_for_providers(provider):
    factory, model_id, call_payload, text_payload, expected = PROVIDERS[provider]
    payloads, bodies = [call_payload], []

    async def fetch(url, **kwargs):
        bodies.append(kwargs["json_body"])
        return FakeResponse(200, payloads.pop(0) if payloads else text_payload)

    memory = create_in_memory_agent_memory_store(summary_config=SummaryConfig(max_messages=3, preserve_recent_messages=2))
    agent = Agent(name="a", model=factory(api_key="k", fetch=fetch)(model_id), memory=memory, tools={"lookup": make_tool(arg=None)})
    first = await run_agent(agent=agent, prompt="hi")
    assert shape(first.session.messages) == TURN
    await run_agent(agent=agent, prompt="next", session=first.session)
    assert _wire_shape(bodies[-1])[-4:] == expected[1:]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_summary_is_idempotent_and_keeps_caller_prefix(backend, tmp_path):
    config = SummaryConfig(preserve_recent_messages=2)
    memory = (create_in_memory_agent_memory_store(summary_config=config) if backend == "memory"
              else create_sqlite_agent_memory_store(str(tmp_path / "m.db"), summary_config=config))
    summary = "Known customer.\nPrefers email."
    for count in (6, 6, 10, 14):
        summary = await summarize(history(count), summary, memory)
        assert summary == "Known customer.\nPrefers email.\n" + render(history(count)[:-2])


async def test_summary_keeps_newest_content():
    summary = None
    for count in range(10, 60, 6):
        summary = await summarize(history(count), summary, preserve_recent_messages=2, max_summary_chars=100)
        assert len(summary) <= 100
        assert summary.endswith(f"m{count - 3};")
        assert summary.startswith(("user: ", "assistant: "))
    assert "m0;" not in summary
    long = [create_text_message("user", "x" * 300 + "END")]
    once = await summarize(long, None, preserve_recent_messages=0, max_summary_chars=50)
    assert once.endswith("END") and len(once) == 50
    assert await summarize(long, once, preserve_recent_messages=0, max_summary_chars=50) == once


@pytest.mark.parametrize("limit", [1200, 90])
async def test_legacy_duplicated_summary_is_rebuilt(limit):
    messages = history(12)
    legacy = "\n".join(["earlier", render(messages[:4]), render(messages[:6]), render(messages[:8])])[:limit]
    summary = await summarize(messages, legacy, preserve_recent_messages=2, max_summary_chars=limit)
    assert summary == await summarize(messages, "earlier", preserve_recent_messages=2, max_summary_chars=limit)


async def test_zero_preserved_messages_summarizes_everything():
    memory = create_in_memory_agent_memory_store(summary_config=SummaryConfig(preserve_recent_messages=0))
    model = ScriptedModel([answer()])
    agent = Agent(name="a", model=model, memory=memory)
    first = await run_agent(agent=agent, prompt="hi")
    assert first.session.summary == "user: hi\nassistant: done"
    await run_agent(agent=agent, prompt="next", session=first.session)
    assert shape(model.inputs[-1].messages) == ["system:text", "user:text"]
