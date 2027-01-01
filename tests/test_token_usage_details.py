"""Cross-provider contracts for cache and reasoning token usage."""
from __future__ import annotations

import json

import pytest

from tests.contracts.test_tier1_provider_contracts import FakeResponse
from tests.test_normalization_contracts import BY_NAME, TOOLS, _family, _run, _scripted, _sse, _tool_turn, each_mode, each_provider
from zhivex_ai import (
    Agent,
    AgentChildRun,
    AgentRunState,
    AgentRunStep,
    BudgetGuard,
    GatewayConfig,
    GatewayMessage,
    GatewayModelTarget,
    GuardrailTripwireTriggered,
    TokenPricing,
    TokenUsage,
    agent_run_state_from_json,
    agent_run_state_to_json,
    create_bedrock,
    create_gateway,
    deserialize_agent_run_state,
    estimate_token_cost,
    generate_text,
    run_agent,
    serialize_agent_run_state,
    stream_agent,
)
from zhivex_ai._serde import deserialize_token_usage, serialize_token_usage
from zhivex_ai.types import UIMessageFinishChunk
from zhivex_ai.ui import deserialize_ui_message_chunk, serialize_ui_message_chunk

DETAILED = TokenUsage(100, 50, 150, cached_input_tokens=60, cache_write_input_tokens=20, reasoning_tokens=30)


def _wire_usage(family):
    if family == "openai":
        return {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150,
                "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 20},
                "output_tokens_details": {"reasoning_tokens": 30}}
    if family == "anthropic":
        return {"input_tokens": 20, "output_tokens": 50, "cache_read_input_tokens": 60, "cache_creation_input_tokens": 20}
    if family == "gemini":
        return {"promptTokenCount": 100, "cachedContentTokenCount": 60, "candidatesTokenCount": 20,
                "thoughtsTokenCount": 30, "totalTokenCount": 150}
    return {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 20},
            "completion_tokens_details": {"reasoning_tokens": 30}}


def _expected(family, times=1):
    def scale(value):
        return value * times

    return TokenUsage(
        scale(100), scale(50), scale(150), cached_input_tokens=scale(60),
        cache_write_input_tokens=None if family == "gemini" else scale(20),
        reasoning_tokens=None if family == "anthropic" else scale(30),
    )


def _turn(family, stream, usage=None):
    usage = usage or _wire_usage(family)
    if family == "openai":
        item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}
        payload = {"id": "resp_2", "status": "completed", "output": [item], "usage": usage}
        return _sse({"type": "response.output_text.delta", "delta": "ok"},
                    {"type": "response.completed", "response": payload}) if stream else FakeResponse(200, payload)
    if family == "anthropic":
        if stream:
            return _sse(("message_start", {"message": {"usage": {**usage, "output_tokens": 1}}}),
                        ("content_block_delta", {"delta": {"type": "text_delta", "text": "ok"}}),
                        ("message_delta", {"delta": {"stop_reason": "end_turn"},
                                           "usage": {"output_tokens": usage["output_tokens"], "input_tokens": None}}),
                        ("message_stop", {"type": "message_stop"}))
        return FakeResponse(200, {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": usage})
    if family == "gemini":
        payload = {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}], "usageMetadata": usage}
        return _sse(payload) if stream else FakeResponse(200, payload)
    if stream:
        return _sse({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": usage})
    return FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "usage": usage})


def _tool_turn_with_usage(family, stream):
    response = _tool_turn(family, stream)
    usage = _wire_usage(family)
    key = "usageMetadata" if family == "gemini" else "usage"
    if not stream:
        response.payload[key] = usage
        return response
    frames = []
    for frame in response.body_text.strip().split("\n\n"):
        head, data = frame.rsplit("data: ", 1)
        event = json.loads(data)
        if family == "openai":
            if "response" in event:
                event["response"]["usage"] = usage
        elif family != "anthropic" or "message_delta" in head:
            event[key] = usage
        frames.append(f"{head}data: {json.dumps(event)}\n\n")
    return FakeResponse(200, body_text="".join(frames))


def test_existing_construction_is_unchanged():
    usage = TokenUsage(1, 2, 3)
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (1, 2, 3)
    assert usage.cached_input_tokens is usage.cache_write_input_tokens is usage.reasoning_tokens is None


@each_provider
@each_mode
async def test_usage_breakdown_is_normalized_and_summed_across_steps(case, stream):
    provider, calls = _scripted(case, _tool_turn_with_usage, _turn)
    result = await _run(provider(case.model_id), stream, tools=TOOLS, max_steps=2)
    family = _family(case, calls[0])
    assert [step.response.usage for step in result.steps] == [_expected(family)] * 2
    assert result.usage == _expected(family, 2)


@each_provider
async def test_usage_without_breakdown_keeps_three_fields(case):
    provider, _ = _scripted(case)
    usage = (await generate_text(model=provider(case.model_id), prompt="hi")).usage
    assert usage == TokenUsage(2, 2, 4)


@pytest.mark.parametrize("name,family,wire,expected", [
    ("gemini", "gemini", {"promptTokenCount": 100, "thoughtsTokenCount": 900}, TokenUsage(100, 900, 1000, reasoning_tokens=900)),
    ("gemini", "gemini", {"promptTokenCount": 100, "toolUsePromptTokenCount": 7, "candidatesTokenCount": 5, "totalTokenCount": 112},
     TokenUsage(107, 5, 112)),
    ("anthropic", "anthropic", {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 50000, "cache_creation_input_tokens": None},
     TokenUsage(50010, 5, 50015, cached_input_tokens=50000)),
    ("deepseek", "chat", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "prompt_cache_hit_tokens": 4},
     TokenUsage(10, 5, 15, cached_input_tokens=4)),
    ("kimi", "chat", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cached_tokens": 4},
     TokenUsage(10, 5, 15, cached_input_tokens=4)),
    ("kimi", "chat", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 22, "completion_tokens_details": {"reasoning_tokens": 7}},
     TokenUsage(10, 12, 22, reasoning_tokens=7)),
    ("openai", "openai", {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "input_tokens_details": None,
                          "output_tokens_details": {"reasoning_tokens": "n/a"}}, TokenUsage(10, 5, 15)),
])
async def test_provider_specific_usage_shapes(name, family, wire, expected):
    case = BY_NAME[name]
    provider, _ = _scripted(case, _turn(family, False, wire))
    assert (await generate_text(model=provider(case.model_id), prompt="hi")).usage == expected


async def test_breakdown_survives_steps_that_omit_it():
    case = BY_NAME["gemini"]
    plain = _turn("gemini", False, {"promptTokenCount": 100, "candidatesTokenCount": 50, "totalTokenCount": 150})
    provider, _ = _scripted(case, _tool_turn_with_usage, plain)
    usage = (await generate_text(model=provider(case.model_id), prompt="hi", tools=TOOLS, max_steps=2)).usage
    assert usage == TokenUsage(200, 100, 300, cached_input_tokens=60, reasoning_tokens=30)


@each_mode
async def test_bedrock_includes_cached_input(stream):
    usage = {"inputTokens": 20, "outputTokens": 50, "totalTokens": 70, "cacheReadInputTokens": 60, "cacheWriteInputTokens": 20}

    class Client:
        async def converse(self, payload):
            return {"output": {"message": {"content": [{"text": "ok"}]}}, "stopReason": "end_turn", "usage": usage}

        async def converse_stream(self, payload):
            async def events():
                yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "ok"}}}
                yield {"messageStop": {"stopReason": "end_turn"}}
                yield {"metadata": {"usage": usage}}
            return events()

    model = create_bedrock(client=Client()).native.language_model("anthropic.claude-sonnet-5")
    assert (await _run(model, stream)).usage == _expected("anthropic")


@each_mode
async def test_agent_usage_and_budgets_count_reasoning(stream):
    case = BY_NAME["gemini"]
    wire = {"promptTokenCount": 100, "candidatesTokenCount": 50, "thoughtsTokenCount": 900, "totalTokenCount": 1050}
    provider, _ = _scripted(case, _turn("gemini", stream, wire), _turn("gemini", stream, wire))

    async def run(agent):
        if stream:
            return await stream_agent(agent=agent, prompt="hi").collect()
        return await run_agent(agent=agent, prompt="hi")

    result = await run(Agent(name="a", model=provider(case.model_id)))
    assert result.usage == TokenUsage(100, 950, 1050, reasoning_tokens=900)
    guarded = Agent(name="a", model=provider(case.model_id), output_guardrails=[BudgetGuard(max_output_tokens=500).output_guardrail])
    with pytest.raises(GuardrailTripwireTriggered, match="output tokens"):
        await run(guarded)


def test_usage_breakdown_round_trips_through_storage():
    state = AgentRunState(
        run_id="r", agent_name="a", provider="openai", model_id="m", usage=DETAILED,
        steps=[AgentRunStep(index=0, status="completed", usage=DETAILED)],
        child_runs=[AgentChildRun(run_id="c", agent_name="b", parent_run_id="r", status="completed", usage=DETAILED)],
    )
    restored = agent_run_state_from_json(agent_run_state_to_json(state))
    assert restored.usage == restored.steps[0].usage == restored.child_runs[0].usage == DETAILED

    legacy = serialize_agent_run_state(state)
    legacy["usage"] = {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
    assert deserialize_agent_run_state(legacy).usage == TokenUsage(1, 2, 3)

    assert deserialize_token_usage(serialize_token_usage(DETAILED)) == DETAILED
    assert serialize_token_usage(TokenUsage(1, 2, 3)) == legacy["usage"]

    chunk = UIMessageFinishChunk(message_id="m", usage=DETAILED)
    assert deserialize_ui_message_chunk(serialize_ui_message_chunk(chunk)).usage == DETAILED


async def test_gateway_keeps_usage_breakdown():
    case = BY_NAME["openai"]
    provider, _ = _scripted(case, _turn)
    gateway = create_gateway(GatewayConfig(adapters={"openai": provider}))
    result = await gateway.generate(
        messages=[GatewayMessage(role="user", content="hi")],
        primary=GatewayModelTarget(provider="openai", model_id=case.model_id),
    )
    assert result.usage == DETAILED


def test_cost_estimate_applies_optional_cache_rates():
    usage = TokenUsage(1000, 1000, 2000, cached_input_tokens=500, cache_write_input_tokens=200, reasoning_tokens=400)
    flat = estimate_token_cost(usage, TokenPricing(1.0, 2.0))
    assert (flat.input_cost, flat.output_cost, flat.total_cost) == (1.0, 2.0, 3.0)
    tiered = estimate_token_cost(usage, TokenPricing(
        1.0, 2.0, cached_input_cost_per_1k_tokens=0.1, cache_write_input_cost_per_1k_tokens=1.5,
    ))
    assert tiered.input_cost == pytest.approx(0.3 + 0.05 + 0.3)
    assert tiered.total_cost == pytest.approx(2.65)
