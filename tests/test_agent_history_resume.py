from __future__ import annotations

import pytest

from tests.test_agent_reliability import ScriptedModel, answer, calls
from tests.test_gemini_provider import FakeResponse
from zhivex_ai import (
    Agent,
    AgentMemoryState,
    ApprovalDecision,
    SummaryConfig,
    create_agent_session,
    create_anthropic,
    create_gemini,
    create_in_memory_agent_memory_store,
    create_in_memory_agent_run_store,
    create_kimi,
    create_openai,
    create_sqlite_agent_memory_store,
    create_sqlite_agent_run_store,
    create_text_message,
    handoff_to,
    load_agent_session,
    resume_agent,
    resume_agent_run,
    run_agent,
    stream_agent,
    tool,
    tool_result_part,
)
from zhivex_ai._agent_execution import _repair_tool_result_order
from zhivex_ai._agent_run_state import _agent_run_result_from_state
from zhivex_ai._serde import serialize_messages
from zhivex_ai.types import ModelMessage, ToolExecutionResult

def make_tool(name="lookup", arg="prompt", **kwargs):
    # Closed strict schema that matches the arguments each fixture sends.
    schema = {
        "type": "object",
        "properties": {arg: {"type": "string"}} if arg else {},
        "required": [arg] if arg else [],
        "additionalProperties": False,
    }
    return tool(name=name, schema=schema, execute=kwargs.pop("execute", lambda data: {"ok": True}), **kwargs)


def shape(messages):
    return [
        message.role + ":" + "+".join(part.type for part in message.parts if part.type != "provider-data")
        for message in messages
    ]


def texts(messages):
    return [part.text for message in messages for part in message.parts if part.type == "text"]


def result_message(call_id="call-0", name="lookup"):
    return ModelMessage(
        role="tool",
        parts=[tool_result_part(ToolExecutionResult(tool_call_id=call_id, tool_name=name, output={"ok": True}))],
    )


TURN = ["user:text", "assistant:tool-call", "tool:tool-result", "assistant:text"]


def legacy_history():
    return [
        create_text_message("user", "hi"),
        calls("lookup").messages[0],
        create_text_message("assistant", "done"),
        result_message(),
    ]


@pytest.mark.parametrize("streaming", [False, True])
async def test_tool_results_follow_their_calls_across_turns(streaming):
    model = ScriptedModel([calls("lookup", "other"), calls("lookup"), answer(), answer("again")])
    agent = Agent(name="a", model=model, tools={"lookup": make_tool(), "other": make_tool("other")})
    if streaming:
        first = await stream_agent(agent=agent, prompt="hi").collect()
    else:
        first = await run_agent(agent=agent, prompt="hi")
    expected = [
        "user:text", "assistant:tool-call+tool-call", "tool:tool-result", "tool:tool-result",
        "assistant:tool-call", "tool:tool-result", "assistant:text",
    ]
    assert shape(first.session.messages) == expected
    assert shape(first.messages) == expected
    await run_agent(agent=agent, prompt="next", session=first.session)
    assert shape(model.inputs[-1].messages) == [*expected, "user:text"]


def _anthropic(content, reason="end_turn"):
    return {"id": "m", "type": "message", "role": "assistant", "content": content, "stop_reason": reason,
            "usage": {"input_tokens": 1, "output_tokens": 1}}


def _chat(message, reason="stop"):
    return {"choices": [{"message": message, "finish_reason": reason}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def _gemini(part):
    return {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}}


def _wire_shape(body):
    if "input" in body:
        return [item.get("type") if item.get("type", "").startswith("function") else item["role"] for item in body["input"]]
    if "contents" in body:
        return ["+".join(next(iter(part)) for part in item["parts"]) for item in body["contents"]]
    shaped = []
    for item in body["messages"]:
        content = item.get("content")
        if isinstance(content, list):
            shaped.append("+".join(part["type"] for part in content))
        else:
            shaped.append("tool_calls" if item.get("tool_calls") else item["role"])
    return shaped


PROVIDERS = {
    "anthropic": (
        create_anthropic, "claude-sonnet-5",
        _anthropic([{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}], "tool_use"),
        _anthropic([{"type": "text", "text": "done"}]),
        ["text", "tool_use", "tool_result", "text", "text"],
    ),
    "openai": (
        create_openai, "gpt-5.6-terra",
        {"id": "r1", "status": "completed",
         "output": [{"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{}"}]},
        {"id": "r2", "status": "completed",
         "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}]},
        ["user", "function_call", "function_call_output", "assistant", "user"],
    ),
    "kimi": (
        create_kimi, "kimi-k3",
        _chat({"role": "assistant", "content": None,
               "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
              "tool_calls"),
        _chat({"role": "assistant", "content": "done"}),
        ["user", "tool_calls", "tool", "assistant", "user"],
    ),
    "gemini": (
        create_gemini, "gemini-3.8-flash",
        _gemini({"functionCall": {"name": "lookup", "args": {}}}),
        _gemini({"text": "done"}),
        ["text", "functionCall", "functionResponse", "text", "text"],
    ),
}


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("provider", list(PROVIDERS))
async def test_next_turn_sends_ordered_history_to_providers(provider, legacy, tmp_path):
    factory, model_id, call_payload, text_payload, expected = PROVIDERS[provider]
    payloads = [call_payload]
    bodies = []

    async def fetch(url, **kwargs):
        bodies.append(kwargs["json_body"])
        return FakeResponse(200, payloads.pop(0) if payloads else text_payload)

    memory = create_sqlite_agent_memory_store(str(tmp_path / "memory.db"))
    agent = Agent(name="a", model=factory(api_key="k", fetch=fetch)(model_id), memory=memory,
                  tools={"lookup": make_tool(arg=None)})
    first = await run_agent(agent=agent, prompt="hi")
    assert shape(first.session.messages) == TURN
    if legacy:
        user, call, result, final = first.session.messages
        await memory.save(first.session.id, AgentMemoryState(messages=[user, call, final, result]))
    await run_agent(agent=agent, prompt="next", session=create_agent_session(id=first.session.id))
    assert _wire_shape(bodies[-1]) == expected
    assert shape((await memory.load(first.session.id)).messages)[:4] == TURN


def test_repair_handles_reused_ids_and_leaves_valid_history_alone():
    call = calls("lookup").messages[0]
    final = create_text_message("assistant", "done")
    one, two = result_message(), result_message()
    valid = [create_text_message("user", "hi"), call, one, call, two, final]
    assert _repair_tool_result_order(valid) is valid
    repaired = _repair_tool_result_order([valid[0], call, call, final, one, two])
    assert [id(message) for message in repaired] == [id(message) for message in valid]
    orphan = [create_text_message("user", "hi"), final, result_message("unknown")]
    assert _repair_tool_result_order(orphan) is orphan


async def test_stored_history_is_repaired_on_every_load_path():
    memory = create_in_memory_agent_memory_store()
    model = ScriptedModel([calls("lookup"), answer()])
    agent = Agent(name="a", model=model, memory=memory, tools={"lookup": make_tool()})
    await memory.save("s", AgentMemoryState(messages=legacy_history()))
    assert shape((await load_agent_session(agent, "s")).messages) == TURN
    await resume_agent(agent=agent, session_id="s", prompt="next")
    assert shape(model.inputs[0].messages) == [*TURN, "user:text"]

    state = (await run_agent(agent=agent, prompt="hi")).state
    state.metadata["session_messages"] = serialize_messages(legacy_history())
    replayed = _agent_run_result_from_state(state, create_agent_session(), agent=agent)
    assert shape(replayed.session.messages) == TURN


def approval_agent(model, memory=None, store=None, **kwargs):
    return Agent(
        name=kwargs.pop("name", "a"), model=model, memory=memory,
        run_store=store or create_in_memory_agent_run_store(),
        instructions="Be careful.",
        tools={"deploy": make_tool("deploy", requires_approval=True), **kwargs.pop("tools", {})},
        approval_policy=lambda request: ApprovalDecision.require_human("ok?") if request.tool_name == "deploy" else True,
        **kwargs,
    )


def prior_history(count=6):
    return [create_text_message("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(count)]


@pytest.mark.parametrize("backend", ["memory", "sqlite", "none"])
@pytest.mark.parametrize("approved", [True, False])
async def test_resume_preserves_session(backend, approved, tmp_path):
    config = SummaryConfig(max_messages=4, preserve_recent_messages=2)
    memory = store = None
    if backend == "memory":
        memory = create_in_memory_agent_memory_store(summary_config=config)
    elif backend == "sqlite":
        memory = create_sqlite_agent_memory_store(str(tmp_path / "m.db"), summary_config=config)
        store = create_sqlite_agent_run_store(str(tmp_path / "r.db"))
    model = ScriptedModel([calls("deploy"), calls("deploy"), answer("end")])
    agent = approval_agent(model, memory, store)
    session = create_agent_session(id="s", messages=prior_history(), summary="earlier", state={"k": 1},
                                   metadata={"tenant": "t1"})
    if memory is not None:
        await memory.save("s", AgentMemoryState(messages=prior_history(), summary="earlier",
                                                metadata={"tenant": "t1", "state": {"k": 1}}))
        session = create_agent_session(id="s")
    result = await run_agent(agent=agent, prompt="go", session=session)
    for _ in range(2):
        assert result.state.status == "suspended"
        result = await resume_agent_run(agent=agent, run_id=result.run_id, approved=approved)
    assert shape(result.session.messages) == [*shape(prior_history()), *TURN[:3], *TURN[1:]]
    assert texts(result.session.messages) == [*texts(prior_history()), "go", "end"]
    assert result.session.summary.startswith("earlier")
    assert result.session.state == {"k": 1}
    assert result.session.metadata["tenant"] == "t1"
    assert "resumed_from_run_id" in result.session.metadata
    assert texts(model.inputs[-1].messages).count("Be careful.") == 1
    if memory is not None:
        saved = await memory.load("s")
        assert shape(saved.messages) == shape(result.session.messages)
        assert saved.metadata["state"] == {"k": 1}
        assert saved.summary == result.session.summary


async def test_resume_keeps_history_added_while_suspended():
    memory = create_in_memory_agent_memory_store()
    await memory.save("s", AgentMemoryState(messages=prior_history(2)))
    agent = approval_agent(ScriptedModel([calls("deploy"), answer("end")]), memory)
    result = await run_agent(agent=agent, prompt="go", session=create_agent_session(id="s"))
    await memory.save("s", AgentMemoryState(messages=prior_history(4), metadata={"state": {"k": 2}}))
    resumed = await resume_agent_run(agent=agent, run_id=result.run_id)
    assert texts(resumed.session.messages) == [*texts(prior_history(4)), "go", "end"]
    assert resumed.session.state == {"k": 2}


async def test_resume_after_handoff_keeps_earlier_segment():
    memory = create_in_memory_agent_memory_store()
    delegate = approval_agent(ScriptedModel([calls("deploy"), answer("end")]), memory, name="delegate")
    root = Agent(name="root", model=ScriptedModel([calls("route"), answer("routing")]), memory=memory,
                 run_store=delegate.run_store, subagents={"delegate": delegate},
                 tools={"route": make_tool("route", execute=lambda data: handoff_to("delegate", input="take over"))})
    result = await run_agent(agent=root, prompt="go", session=create_agent_session(id="s"))
    assert result.state.status == "suspended"
    resumed = await resume_agent_run(agent=root, run_id=result.run_id)
    assert shape(resumed.session.messages) == [*TURN, *TURN]
    assert texts(resumed.session.messages) == ["go", "routing", "take over", "end"]


async def test_resume_of_suspension_without_snapshot():
    memory = create_in_memory_agent_memory_store(
        summary_config=SummaryConfig(max_messages=4, preserve_recent_messages=2))
    await memory.save("s", AgentMemoryState(messages=prior_history(), summary="earlier", metadata={"state": {"k": 1}}))
    store = create_in_memory_agent_run_store()
    model = ScriptedModel([calls("deploy"), answer("end")])
    agent = approval_agent(model, memory, store)
    result = await run_agent(agent=agent, prompt="go", session=create_agent_session(id="s"))
    state = await store.load(result.run_id)
    del state.metadata["resume_session"]
    await store.save(state)
    resumed = await resume_agent_run(agent=agent, run_id=result.run_id)
    assert texts(resumed.session.messages) == [*texts(prior_history()), "go", "end"]
    assert resumed.session.state == {"k": 1}
    assert texts(model.inputs[-1].messages).count("Be careful.") == 1


async def test_resume_keeps_caller_input_reordered_by_guardrail():
    def reverse(request):
        request.messages.reverse()

    agent = approval_agent(ScriptedModel([calls("deploy"), answer("end")]), input_guardrails=[reverse])
    session = create_agent_session(messages=prior_history(2))
    result = await run_agent(agent=agent, prompt="go", session=session)
    agent.input_guardrails = []
    resumed = await resume_agent_run(agent=agent, run_id=result.run_id)
    assert texts(resumed.session.messages) == [*texts(prior_history(2)), "go", "end"]


async def test_suspension_finishes_model_span(monkeypatch):
    from zhivex_ai import AgentRuntime

    finished = []
    original = AgentRuntime._finish_span

    def record(self, span, **kwargs):
        finished.append(kwargs.get("error"))
        return original(self, span, **kwargs)

    monkeypatch.setattr(AgentRuntime, "_finish_span", record)
    agent = approval_agent(ScriptedModel([calls("deploy"), answer("end")]))
    await run_agent(agent=agent, prompt="go")
    assert [type(error).__name__ for error in finished if error is not None] == ["ToolExecutionSuspended"]
