from __future__ import annotations

import json

import pytest

from tests.test_agent_history_resume import PROVIDERS, _anthropic, _chat, make_tool
from tests.test_agent_reliability import ScriptedModel, answer, calls
from tests.test_gemini_provider import FakeResponse
from zhivex_ai import (
    Agent,
    ApprovalDecision,
    ApprovalPolicyOptions,
    RedactionPolicy,
    RedactionRule,
    allow_all_approval_policy,
    apply_safety_policy_to_agent,
    create_approval_policy,
    create_in_memory_agent_run_store,
    create_in_memory_checkpoint_store,
    create_redaction_policy,
    create_safety_policy,
    create_sqlite_agent_memory_store,
    create_sqlite_agent_run_store,
    deny_all_approval_policy,
    handoff_to,
    permission_allowlist_approval_policy,
    resume_agent_run,
    run_agent,
    stream_agent,
)
from zhivex_ai.types import ModelMessage, TextPart

SECRET = "abcDEF1234567890"
LEAK = f"Bearer {SECRET}"


def guarded_agent(name="launch", ran=None, **kwargs):
    ran = [] if ran is None else ran
    requires_approval = kwargs.pop("requires_approval", True)
    return Agent(
        name="a", model=ScriptedModel([calls(name), answer()]),
        tools={name: make_tool(name, execute=lambda data: ran.append(1) or "ok", requires_approval=requires_approval)},
        **kwargs,
    )


async def test_safety_policy_honors_requires_approval():
    ran = []
    agent = apply_safety_policy_to_agent(
        guarded_agent(ran=ran, run_store=create_in_memory_agent_run_store()), create_safety_policy())
    result = await run_agent(agent=agent, prompt="go")
    assert result.state.status == "suspended" and not ran
    assert result.state.pending_approvals[0].metadata["requires_approval"] is True
    resumed = await resume_agent_run(agent=agent, run_id=result.run_id, approved=True)
    assert resumed.text == "done" and ran == [1]


async def test_review_sensitive_suspends_sensitive_tools():
    agent = guarded_agent("delete_file", requires_approval=None, approval_policy=create_approval_policy(),
                          run_store=create_in_memory_agent_run_store())
    assert (await run_agent(agent=agent, prompt="go")).state.status == "suspended"


@pytest.mark.parametrize("policy,store", [
    (create_approval_policy(), False),
    (create_approval_policy(preset="locked_down"), True),
    (create_approval_policy(deny_tool_names=["launch"]), True),
])
async def test_denials_remain_denials(policy, store):
    ran = []
    agent = guarded_agent(ran=ran, approval_policy=policy,
                          run_store=create_in_memory_agent_run_store() if store else None)
    result = await run_agent(agent=agent, prompt="go")
    assert result.state.status == "completed" and result.tool_results[0].is_error and not ran


@pytest.mark.parametrize("existing,approval,expected", [
    (deny_all_approval_policy, None, "denied"),
    (deny_all_approval_policy, ApprovalPolicyOptions(preset="permissive"), "denied"),
    (lambda request: False, allow_all_approval_policy, "denied"),
    (allow_all_approval_policy, deny_all_approval_policy, "denied"),
    (allow_all_approval_policy, None, "suspended"),
    (lambda request: ApprovalDecision.require_human("mine", approval_id="own"), None, "suspended"),
    (allow_all_approval_policy, ApprovalPolicyOptions(allow_tool_names=["launch"]), "ran"),
    (allow_all_approval_policy, False, "ran"),
])
async def test_safety_policy_combines_with_existing_policy(existing, approval, expected):
    ran = []
    agent = apply_safety_policy_to_agent(
        guarded_agent(ran=ran, approval_policy=existing, run_store=create_in_memory_agent_run_store()),
        create_safety_policy(approval=approval))
    result = await run_agent(agent=agent, prompt="go")
    outcome = "ran" if ran else "suspended" if result.state.status == "suspended" else "denied"
    assert outcome == expected
    if expected == "suspended" and existing is not allow_all_approval_policy:
        assert result.state.pending_approvals[0].id == "own"


@pytest.mark.parametrize("requires_approval,runs", [(True, False), (None, True)])
async def test_allowlist_without_permissions(requires_approval, runs):
    ran = []
    agent = guarded_agent(ran=ran, requires_approval=requires_approval,
                          approval_policy=permission_allowlist_approval_policy("read"))
    await run_agent(agent=agent, prompt="go")
    assert bool(ran) is runs


@pytest.mark.parametrize("text,secret", [
    ("API_KEY=abcdefgh1234", "abcdefgh1234"),
    ("OPENAI_API_KEY='abcdefgh1234'", "abcdefgh1234"),
    ("bearer abcdefgh1234", "abcdefgh1234"),
    ("Bearer abcdefgh", "abcdefgh"),
    ("Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
    ("Authorization: Basic abcdefgh", "abcdefgh"),
    ('{"api_key": "abcdefgh1234"}', "abcdefgh1234"),
    ('{\\"access_token\\": \\"abcdefgh1234\\"}', "abcdefgh1234"),
    ("password=hunter2hunter2", "hunter2hunter2"),
    ('Password: "correct horse"', "correct horse"),
    ("clientSecret=abcdefgh1234", "abcdefgh1234"),
    ("key sk-proj-abcdefghijklmnopqrstuvwxyz", "abcdefghijklmnop"),
    ("sk-ant-api03-abcdefghijklmnopqrstuvwxyz", "abcdefghijklmnop"),
])
def test_default_rules_cover_common_secrets(text, secret):
    policy = create_redaction_policy()
    redacted = policy.redact_text(text)
    assert secret not in redacted and "[REDACTED]" in redacted
    assert policy.redact_text(redacted) == redacted


@pytest.mark.parametrize("text", [
    "Basic usage of the API", "basic authentication", "the bearer of news", "next_page_token=abcdefgh1234",
    "max_tokens: 100000000", "password: required", "sk-learn-compatible-estimators-guide",
])
def test_default_rules_leave_prose_alone(text):
    assert create_redaction_policy().redact_text(text) == text


def test_redaction_keeps_json_valid_and_honors_keys():
    policy = create_redaction_policy(replacement="<hidden>")
    assert json.loads(policy.redact_text('{"api_key": "abcdefgh1234", "n": 1}')) == {"api_key": "<hidden>", "n": 1}
    assert policy.redact_json({"nested": [{"apiKey": "abcdefgh1234", "password": "pw", "token": 3, "user": "ana"}]}) == {
        "nested": [{"apiKey": "<hidden>", "password": "<hidden>", "token": 3, "user": "ana"}]}
    custom = RedactionPolicy([RedactionRule("zzz")])
    assert custom.redact_json({"api_key": "abcdefgh1234"}) == {"api_key": "abcdefgh1234"}


def redacting(agent):
    policy = create_redaction_policy()
    agent.input_guardrails = [policy.input_guardrail]
    agent.output_guardrails = [policy.output_guardrail]
    return agent


@pytest.mark.parametrize("streaming", [False, True])
async def test_tool_results_are_redacted_everywhere(streaming, tmp_path):
    def fail(data):
        raise RuntimeError(f"failed with {LEAK}")

    first = calls("lookup", "broken")
    first.messages[0].parts[0].tool_call.input = {"prompt": LEAK}
    model = ScriptedModel([first, answer(), answer("again")])
    memory = create_sqlite_agent_memory_store(str(tmp_path / "m.db"))
    store = create_sqlite_agent_run_store(str(tmp_path / "r.db"))
    checkpoints = create_in_memory_checkpoint_store()
    agent = redacting(Agent(
        name="a", model=model, memory=memory, run_store=store, checkpoint_store=checkpoints,
        tools={"lookup": make_tool(execute=lambda data: {"out": LEAK, "api_key": SECRET}), "broken": make_tool("broken", execute=fail)},
    ))
    result = await (stream_agent(agent=agent, prompt="go").collect() if streaming else run_agent(agent=agent, prompt="go"))
    assert result.tool_results[0].output == {"out": "[REDACTED]", "api_key": "[REDACTED]"}
    assert result.tool_results[1].error.message == "failed with [REDACTED]"
    for surface in (result, model.inputs[1:], await checkpoints.list(run_id=result.run_id)):
        assert SECRET not in repr(surface)
    await run_agent(agent=agent, prompt="next", session=result.session)
    assert all(SECRET.encode() not in path.read_bytes() for path in tmp_path.iterdir())


async def test_suspended_and_resumed_runs_redact_tool_results():
    store = create_in_memory_agent_run_store()
    agent = redacting(Agent(
        name="a", model=ScriptedModel([calls("lookup", "deploy"), answer()]), run_store=store,
        approval_policy=lambda request: ApprovalDecision.require_human("ok?") if request.tool_name == "deploy" else True,
        tools={"lookup": make_tool(execute=lambda data: LEAK),
               "deploy": make_tool("deploy", execute=lambda data: LEAK, requires_approval=True)},
    ))
    suspended = await run_agent(agent=agent, prompt="go")
    assert suspended.state.status == "suspended"
    assert SECRET not in repr(suspended) and SECRET not in repr(await store.load(suspended.run_id))
    resumed = await resume_agent_run(agent=agent, run_id=suspended.run_id)
    assert SECRET not in repr(resumed) and SECRET not in repr(await store.load(suspended.run_id))


async def test_redaction_preserves_handoff_routing():
    target = Agent(name="target", model=ScriptedModel([answer("routed")]))
    policy = RedactionPolicy([RedactionRule("target")])
    agent = Agent(name="a", model=ScriptedModel([calls("route"), answer()]), subagents={"target": target},
                  output_guardrails=[policy.output_guardrail],
                  tools={"route": make_tool("route", execute=lambda data: handoff_to("target", input="to target"))})
    result = await run_agent(agent=agent, prompt="go", stop_on_handoff=True)
    assert result.handoff.target_agent == "target" and result.handoff.input == "to [REDACTED]"


def _leaky_payloads(provider):
    if provider == "anthropic":
        return [_anthropic([{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"prompt": LEAK}}], "tool_use"),
                _anthropic([{"type": "text", "text": LEAK}])]
    if provider == "openai":
        return [{"id": "r1", "status": "completed", "output": [
                    {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": json.dumps({"prompt": LEAK})}]},
                {"id": "r2", "status": "completed", "output": [{"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": LEAK, "annotations": [], "logprobs": [{"token": SECRET}]}]}]}]
    if provider == "kimi":
        return [_chat({"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": json.dumps({"prompt": LEAK})}}]},
                    "tool_calls"),
                _chat({"role": "assistant", "content": LEAK, "reasoning_content": LEAK})]
    call, text = json.loads(json.dumps(PROVIDERS[provider][2:4]))
    call["candidates"][0]["content"]["parts"][0]["functionCall"]["args"] = {"prompt": LEAK}
    text["candidates"][0]["content"]["parts"][0]["text"] = LEAK
    return [call, text]


@pytest.mark.parametrize("provider", list(PROVIDERS))
async def test_provider_copies_of_content_are_redacted(provider, tmp_path):
    factory, model_id = PROVIDERS[provider][:2]
    payloads, bodies = _leaky_payloads(provider), []

    async def fetch(url, **kwargs):
        bodies.append(kwargs["json_body"])
        return FakeResponse(200, payloads.pop(0) if len(payloads) > 1 else payloads[0])

    agent = redacting(Agent(
        name="a", model=factory(api_key="k", fetch=fetch)(model_id),
        memory=create_sqlite_agent_memory_store(str(tmp_path / "m.db")),
        run_store=create_sqlite_agent_run_store(str(tmp_path / "r.db")),
        tools={"lookup": make_tool(execute=lambda data: {"out": LEAK})},
    ))
    result = await run_agent(agent=agent, prompt="go")
    assert result.text == "[REDACTED]"
    assert SECRET not in repr(result.session.messages)
    await run_agent(agent=agent, prompt="next", session=result.session)
    assert SECRET not in json.dumps(bodies[1:])
    assert all(SECRET.encode() not in path.read_bytes() for path in tmp_path.iterdir())


def test_signed_provider_metadata_is_untouched():
    metadata = {"thought_signature": LEAK, "anthropic_thinking_blocks": [{"thinking": LEAK, "signature": "s"}]}
    message = ModelMessage(role="assistant", parts=[TextPart(text=LEAK, provider_metadata=metadata)])
    assert create_redaction_policy().redact_messages([message])[0].parts[0].provider_metadata == metadata
