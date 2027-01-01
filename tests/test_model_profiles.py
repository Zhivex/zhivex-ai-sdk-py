"""Declared model profiles and the additional text profiles."""

import copy
import pickle
from unittest.mock import AsyncMock

import pytest

from tests.test_bedrock_provider import FakeBedrockClient, FakeBedrockStreamClient
from tests.test_gemini_4 import client, json_response, segment, sse
from tests.test_model_families import Answer, chat, claude, claude_stream, lookup_tools, responses
from tests.test_reasoning_continuity import azure, keyed, message, reasoning, reply, run, shape
from zhivex_ai import (
    ConfigurationError,
    ImagePart,
    ReasoningConfig,
    UnsupportedFeatureError,
    create_anthropic,
    create_deepseek,
    create_kimi,
    create_meta,
    create_openai,
    create_qwen,
    create_vllm,
    default_model_catalog,
    generate_grounded_text,
    generate_object,
    generate_text,
    stream_text,
    user,
)
from zhivex_ai.errors import ValidationError
from zhivex_ai.experimental import create_bedrock, create_ollama, create_openrouter
from zhivex_ai.gateway import GatewayConfig, GatewayModelTarget, _supports_required_capabilities, _target_supports_vision
from zhivex_ai.model_profiles import ModelProfile, with_model_profiles
from zhivex_ai.types import ModelGenerateInput, ModelMessage

IMAGE = [ModelMessage(role="user", parts=[ImagePart(image="data:image/png;base64,aGVsbG8=")])]


def body(fetch):
    return fetch.await_args.kwargs["json_body"]


def ok(streaming=False, text="ok"):
    return reply([message(text)], streaming)


@pytest.mark.parametrize("streaming", [False, True])
async def test_azure_deployment_inherits_base_model(streaming):
    fetch = AsyncMock(side_effect=[ok(streaming), ok(streaming)])
    plain = azure(fetch)
    provider = with_model_profiles(plain, {"prod-chat": "gpt-6.2-sol"})
    model = provider("prod-chat")
    assert model.model_id == "prod-chat" and provider.native("prod-chat").model_id == "prod-chat"
    assert not model.capabilities.files

    await run(streaming, model=model, prompt="q", system="Be brief.")
    sent = body(fetch)
    assert sent["model"] == "prod-chat"
    assert sent["input"][0]["role"] == "developer"
    assert sent["include"] == ["reasoning.encrypted_content"]
    with pytest.raises(UnsupportedFeatureError):
        await run(streaming, model=model, prompt="q", reasoning=ReasoningConfig(effort="none"))

    # The original provider and the base model itself are untouched.
    await run(streaming, model=plain("prod-chat"), prompt="q", reasoning=ReasoningConfig(effort="none"))
    assert plain.native("gpt-6.2-sol").model_id == "gpt-6.2-sol"


async def test_base_model_keeps_reasoning_across_turns():
    call = {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "lookup",
            "arguments": '{"value": "a"}', "status": "completed"}
    fetch = AsyncMock(side_effect=[reply([reasoning("azure"), call], False), ok()])
    model = with_model_profiles(azure(fetch), {"prod": "gpt-6.3-astra"})("prod")
    calls = []
    await generate_text(model=model, prompt="q", tools=lookup_tools(calls), max_steps=2)
    assert calls == ["a"]
    assert [c.kwargs["json_body"]["model"] for c in fetch.await_args_list] == ["prod", "prod"]
    assert "reasoning" in shape(body(fetch)["input"])


@pytest.mark.parametrize(("factory", "base", "answer"), [
    (keyed(create_openai), "gpt-6.2-sol", ok),
    (keyed(create_anthropic), "claude-opus-5-6", claude),
    (keyed(create_deepseek), "deepseek-flash", chat),
    (lambda fetch: create_deepseek(api_key="test", fetch=fetch, api_mode="responses"), "deepseek-flash", ok),
    (keyed(create_kimi), "kimi-k3.2-flash", chat),
    (keyed(create_meta), "muse-spark-1.3", chat),
    (keyed(create_qwen), "qwen4-max", ok),
    (keyed(create_openrouter), "openai/gpt-6.2-sol", chat),
    (lambda fetch: create_vllm(fetch=fetch), "served", ok),
    (lambda fetch: create_ollama(fetch=fetch), "served", ok),
    (lambda fetch: client("vertex", fetch), "openai/gpt-oss-120b-maas", chat),
])
async def test_every_adapter_sends_the_declared_id(factory, base, answer):
    fetch = AsyncMock(return_value=answer())
    plain = factory(fetch)
    model = with_model_profiles(plain, {"custom/deployment": base}).native("custom/deployment")
    assert model.capabilities == plain.native(base).capabilities
    assert (await generate_text(model=model, prompt="q")).text == "ok"
    assert body(fetch)["model"] == "custom/deployment"


async def test_routed_qwen_and_vertex_raw_predict_are_retargeted():
    fetch = AsyncMock(return_value=chat())
    model = with_model_profiles(create_qwen(api_key="k", fetch=fetch), {"ft-1": "qwen4-max"})("ft-1")
    await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(budget_tokens=1000))
    assert fetch.await_args.args[0].endswith("/chat/completions") and body(fetch)["model"] == "ft-1"

    vertex = with_model_profiles(client("vertex", fetch), {"mistralai/next@2": "mistralai/codestral-2"})
    await generate_text(model=vertex("mistralai/next@2"), prompt="q")
    assert fetch.await_args.args[0].endswith("/publishers/mistralai/models/next@2:rawPredict")
    assert body(fetch)["model"] == "next"


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_gemini_base_model_rewrites_the_path(host):
    fetch = AsyncMock(side_effect=[
        json_response(segment("a", "CONTINUATION", "next")), json_response(segment("b", "STOP")),
        sse(segment("c", "STOP")), json_response(segment("d", "STOP")),
    ])
    provider = with_model_profiles(client(host, fetch), {"tuned-1": "gemini-4-neon", "../x": "gemini-4-neon"})
    result = await generate_text(model=provider("tuned-1"), prompt="q", max_tokens=100_000,
                                 reasoning=ReasoningConfig(effort="xhigh"))
    assert result.text == "ab"
    assert body(fetch)["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "XHIGH"}
    assert (await stream_text(model=provider("tuned-1"), prompt="q").collect()).text == "c"
    await generate_grounded_text(model=provider.grounded_language_model("tuned-1"), prompt="q")
    assert all("/models/tuned-1:" in call.args[0] for call in fetch.await_args_list)
    with pytest.raises(ConfigurationError):
        await generate_text(model=provider("../x"), prompt="q")


async def test_bedrock_base_model():
    fake = FakeBedrockStreamClient()
    arn = "arn:aws:bedrock:us-east-1:123:application-inference-profile/abc"
    model = with_model_profiles(create_bedrock(client=fake), {arn: "anthropic.claude-haiku-5-5"}).native(arn)
    await model.generate(ModelGenerateInput(messages=[user("q")]))
    [event async for event in await model.stream(ModelGenerateInput(messages=[user("q")]))]
    assert [payload["modelId"] for payload in fake.payloads] == [arn, arn]
    single = with_model_profiles(create_bedrock(client=FakeBedrockClient()), {arn: "base"}).native(arn)
    with pytest.raises(ConfigurationError, match="converse_stream"):
        await single.stream(ModelGenerateInput(messages=[user("q")]))


@pytest.mark.parametrize("streaming", [False, True])
async def test_declared_capabilities_lift_openai_restriction(streaming):
    fetch = AsyncMock(side_effect=[ok(streaming), ok()])
    plain = create_openai(api_key="k", fetch=fetch)
    model_id = "gpt-6.4-astra-pro"
    assert not plain(model_id).capabilities.tools
    provider = with_model_profiles(plain, {model_id: ModelProfile(capabilities={"tools": True, "web_search": True})})
    model = provider(model_id)
    assert model.capabilities.tools and model.capabilities.tool_choice and not model.capabilities.vision
    assert model.capabilities.agent_capabilities.hosted_web_search
    await run(streaming, model=model, prompt="q", tools=lookup_tools([]), tool_choice="auto")
    assert body(fetch)["model"] == model_id and body(fetch)["tools"]
    with pytest.raises(UnsupportedFeatureError):
        await run(streaming, model=model, messages=IMAGE)
    await generate_grounded_text(model=provider.grounded_language_model(model_id), prompt="q")
    assert body(fetch)["model"] == model_id
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=plain(model_id), prompt="q", tools=lookup_tools([]))


async def test_base_model_escapes_openai_restriction():
    fetch = AsyncMock(return_value=ok())
    model = with_model_profiles(create_openai(api_key="k", fetch=fetch), {"gpt-6.4-astra-pro": "gpt-6.3-astra"})(
        "gpt-6.4-astra-pro")
    await generate_text(model=model, messages=IMAGE, tools=lookup_tools([]))
    assert body(fetch)["model"] == "gpt-6.4-astra-pro"


@pytest.mark.parametrize("streaming", [False, True])
async def test_declared_limits_are_enforced(streaming):
    fetch = AsyncMock(return_value=ok(streaming, '{"value": "a"}'))
    profile = ModelProfile(
        capabilities={"tools": False, "vision": False, "structured_output": False},
        reasoning_efforts=["low", "high"], max_output_tokens=100, supports_temperature=False,
    )
    model = with_model_profiles(create_vllm(fetch=fetch), {"local": profile})("local")
    assert not model.capabilities.tool_choice
    for options in ({"tools": lookup_tools([])}, {"temperature": 0.5}, {"reasoning": ReasoningConfig(effort="medium")}):
        with pytest.raises(UnsupportedFeatureError):
            await run(streaming, model=model, prompt="q", **options)
    with pytest.raises(UnsupportedFeatureError):
        await run(streaming, model=model, messages=IMAGE)
    with pytest.raises(ValidationError, match="100"):
        await run(streaming, model=model, prompt="q", max_tokens=101)
    with pytest.raises(UnsupportedFeatureError):
        await model.generate(ModelGenerateInput(messages=IMAGE))
    fetch.assert_not_awaited()
    result = await generate_object(model=model, prompt="q", schema=Answer) if not streaming else None
    if result is not None:
        assert result.object_mode == "prompted"


async def test_enabling_capabilities_reaches_the_adapter():
    fetch = AsyncMock(return_value=chat())
    provider = with_model_profiles(create_deepseek(api_key="k", fetch=fetch), {
        "deepseek-v4-pro": ModelProfile(capabilities={"vision": True})})
    await generate_text(model=provider("deepseek-v4-pro"), messages=IMAGE)
    assert "image_url" in str(body(fetch))

    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    provider = with_model_profiles(client("vertex", fetch), {"tuned": ModelProfile(reasoning_efforts=("low",))})
    await generate_text(model=provider("tuned"), prompt="q", reasoning=ReasoningConfig(effort="low"))
    assert body(fetch)["generationConfig"] == {"thinkingConfig": {"thinkingLevel": "low"}}


async def test_grounding_and_streaming_can_be_disabled():
    profile = ModelProfile(capabilities={"web_search": False, "streaming": False, "reasoning": False})
    provider = with_model_profiles(create_anthropic(api_key="k", fetch=AsyncMock()), {"m": profile})
    with pytest.raises(UnsupportedFeatureError):
        await generate_grounded_text(model=provider.grounded_language_model("m"), prompt="q")
    with pytest.raises(ValidationError):
        await stream_text(model=provider("m"), prompt="q").collect()
    with pytest.raises(UnsupportedFeatureError):
        await generate_grounded_text(
            model=with_model_profiles(provider, {"m": ModelProfile(capabilities={"reasoning": False})})
            .grounded_language_model("m"), prompt="q", reasoning=ReasoningConfig(effort="low"))


async def test_unknown_profile_and_native_adapters():
    fetch = AsyncMock(return_value=claude_stream("end_turn", {"type": "text", "text": "ok"}))
    adapter = with_model_profiles(
        create_anthropic(api_key="k", fetch=fetch).native, {}, unknown=ModelProfile(capabilities={"tools": False}))
    assert not adapter("mystery").capabilities.tools
    assert adapter("claude-opus-5-6").capabilities.tools
    assert (await stream_text(model=adapter("mystery"), prompt="q").collect()).text == "ok"


def test_gateway_honors_declared_profiles():
    provider = with_model_profiles(create_deepseek(api_key="k"), {
        "alias": "deepseek-flash",
        "deepseek-flash": ModelProfile(capabilities={"tools": False}),
        "other": ModelProfile(capabilities={"vision": True}),
    })
    for catalog in (None, default_model_catalog):
        config = GatewayConfig(adapters={"deepseek": provider}, model_catalog=catalog)
        assert _target_supports_vision(provider, GatewayModelTarget("deepseek", "alias"), config)
        assert _target_supports_vision(provider, GatewayModelTarget("deepseek", "other"), config)
        assert not _supports_required_capabilities(
            provider, GatewayModelTarget("deepseek", "deepseek-flash"), {"tools": True}, config)

    openai = with_model_profiles(create_openai(api_key="k"), {"gpt-6.2-cyber": "gpt-6.3-astra"})
    config = GatewayConfig(adapters={"openai": openai}, model_catalog=default_model_catalog)
    target = GatewayModelTarget("openai", "gpt-6.2-cyber")
    assert _target_supports_vision(openai, target, config)
    assert _supports_required_capabilities(openai, target, {"tools": True}, config)


@pytest.mark.parametrize("options", [
    {"base_model": ""}, {"capabilities": {"telepathy": True}}, {"capabilities": {"tools": "yes"}},
    {"agent_capabilities": {"support_tier": "tier-z"}}, {"reasoning_efforts": "low"},
    {"reasoning_efforts": ["huge"]}, {"reasoning_efforts": ["low"], "capabilities": {"reasoning": False}},
    {"max_output_tokens": 0}, {"supports_temperature": 1},
])
def test_invalid_profiles(options):
    with pytest.raises(ConfigurationError):
        ModelProfile(**options)


def test_profile_round_trip_and_bad_input():
    profile = ModelProfile(base_model="b", capabilities={"tools": True}, agent_capabilities={"support_tier": "tier-a"})
    assert pickle.loads(pickle.dumps(profile)) == profile and copy.deepcopy(profile) == profile
    with pytest.raises(ConfigurationError):
        with_model_profiles(object(), {})
    with pytest.raises(ConfigurationError):
        with_model_profiles(create_vllm(), {"a": 3})


async def test_gpt6_cyber_profile():
    fetch = AsyncMock(return_value=ok())
    provider = create_openai(api_key="k", fetch=fetch)
    model = provider.native("gpt-6-cyber")
    assert model.capabilities.web_search and not model.capabilities.embeddings
    await generate_text(model=model, messages=IMAGE, tools=lookup_tools([]),
                        provider_options={"access_programs": {"cyber": "daybreak_red"}})
    assert body(fetch)["access_programs"] == {"cyber": "daybreak_red"}
    with pytest.raises(UnsupportedFeatureError, match="Responses"):
        await generate_text(model=model, prompt="q", provider_options={"api_mode": "chat"})
    assert default_model_catalog.find("openai", "gpt-6-cyber").availability == "limited"


@pytest.mark.parametrize("model_id", ["gpt-6-luna", "gpt-6.1-sol-2026-09-29", "gpt-6.2-sol", "gpt-6-cyber"])
async def test_openai_output_limit(model_id):
    fetch = AsyncMock(return_value=ok())
    model = create_openai(api_key="k", fetch=fetch).native(model_id)
    await generate_text(model=model, prompt="q", max_tokens=128_000)
    with pytest.raises(ValidationError, match="128000"):
        await generate_text(model=model, prompt="q", max_tokens=2_000_000)
    if model_id == "gpt-6.2-sol":
        with pytest.raises(ValidationError, match="128000"):
            await generate_text(model=model, prompt="q", max_tokens=128_001, provider_options={"api_mode": "chat"})


@pytest.mark.parametrize(("model_id", "allows_none"), [
    ("gpt-6-sol", True), ("gpt-6-luna", True), ("gpt-6.1-terra", True), ("gpt-6.1-sol", False)])
async def test_azure_early_gpt6(model_id, allows_none):
    fetch = AsyncMock(return_value=responses())
    model = azure(fetch)(model_id)
    await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(effort="none" if allows_none else "max"))
    assert body(fetch)["include"] == ["reasoning.encrypted_content"]
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(effort="minimal" if allows_none else "none"))
    with pytest.raises(ValidationError):
        await generate_text(model=model, prompt="q", max_tokens=200_000)
    assert default_model_catalog.find("azure-openai", model_id).retirement_date
    assert default_model_catalog.find("azure-openai", "gpt-5.5").retirement_date == "2027-10-26"


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_unprofiled_gemini_keeps_generation_config(host):
    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    native = client(host, fetch).native
    for key in ("generationConfig", "generation_config"):
        options = {key: {"seed": 7, "maxOutputTokens": 5}}
        await generate_text(model=native("gemini-lithium"), prompt="q", max_tokens=50, provider_options=options)
        assert body(fetch)["generationConfig"] == {"seed": 7, "maxOutputTokens": 50}
        assert "generation_config" not in body(fetch)
        await generate_grounded_text(model=native.grounded_language_model("gemini-lithium"), prompt="q",
                                     provider_options=options)
        assert body(fetch)["generationConfig"]["seed"] == 7
    with pytest.raises(ValidationError):
        await generate_text(model=native("gemini-lithium"), prompt="q", provider_options={"generationConfig": [1]})


async def test_vertex_cyber_thinking_levels():
    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    provider = client("vertex", fetch)
    model = provider("gemini-helium-cyber-permissive")
    await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(effort="minimal"))
    assert body(fetch)["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=provider("gemini-4-carbon-cyber-permissive"), prompt="q",
                            reasoning=ReasoningConfig(effort="xhigh"))
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=model, prompt="q", reasoning=ReasoningConfig(budget_tokens=100))


async def test_deepseek_responses_profile_and_media_clients():
    from zhivex_ai.experimental.media import deepseek_tools

    fetch = AsyncMock(return_value=ok())
    provider = with_model_profiles(create_deepseek(api_key="test", fetch=fetch, api_mode="responses"), {
        "prod": "deepseek-v4-pro",
        "custom": ModelProfile(base_model="deepseek-v4-pro", capabilities={"files": True}),
    })
    assert provider.native("prod").capabilities.web_search
    assert provider.native("custom").capabilities.files
    await generate_text(model=provider("prod"), prompt="q")
    assert fetch.await_args.args[0].endswith("/responses") and body(fetch)["model"] == "prod"
    assert deepseek_tools(provider) is deepseek_tools(provider.native)
