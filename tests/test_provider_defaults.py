"""Gemini content mapping, refreshed provider defaults, and current certification targets."""

import json
import warnings
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from zhivex_ai import (
    FilePart,
    ImagePart,
    ModelMessage,
    ReasoningConfig,
    TextPart,
    ToolCall,
    ToolExecutionResult,
    UnsupportedFeatureError,
    ValidationError,
    create_anthropic,
    create_azure_openai,
    create_bedrock,
    create_openai,
    create_text_message,
    default_model_catalog,
    generate_grounded_text,
    generate_text,
    stream_text,
)
from zhivex_ai.provider_support import TIER_1_PROVIDERS
from zhivex_ai.types import ModelGenerateInput, ProviderDataPart, ToolCallPart, ToolResultPart
from scripts import run_live_smoke, verify_provider_certification
from scripts.prepare_provider_certification import CURRENT_POLICY_PATH, prepare
from scripts.provider_certification import load_policy, validate_tier1_inventory
from tests.test_bedrock_provider import FakeBedrockClient, FakeBedrockStreamClient
from tests.test_gemini_4 import client, json_response, segment, sse
from tests.test_model_families import THINKING, claude, claude_stream, lookup_tools

GEMINI_MODELS = ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-neon"]


def body(fetch):
    return fetch.await_args.kwargs["json_body"]


@pytest.mark.parametrize("host", ["gemini", "vertex"])
@pytest.mark.parametrize("model", GEMINI_MODELS)
async def test_gemini_maps_remote_images_and_data_url_files(host, model):
    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    language_model = client(host, fetch).native.language_model(model)
    parts = [
        ImagePart(image="https://example.com/a.webp?sig=1"),
        ImagePart(image="gs://bucket/b"),
        ImagePart(image="https://example.com/c.png", media_type="image/jpeg"),
        ImagePart(image="data:image/png;base64,AAAA"),
        FilePart(data="data:application/pdf;base64,BBBB", media_type="application/pdf"),
        FilePart(data="CCCC", media_type="application/pdf"),
    ]
    await generate_text(model=language_model, messages=[ModelMessage(role="user", parts=parts)])
    assert body(fetch)["contents"][0]["parts"] == [
        {"fileData": {"mimeType": "image/webp", "fileUri": "https://example.com/a.webp?sig=1"}},
        {"fileData": {"mimeType": "image/jpeg", "fileUri": "gs://bucket/b"}},
        {"fileData": {"mimeType": "image/jpeg", "fileUri": "https://example.com/c.png"}},
        {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
        {"inlineData": {"mimeType": "application/pdf", "data": "BBBB"}},
        {"inlineData": {"mimeType": "application/pdf", "data": "CCCC"}},
    ]
    invalid = ModelMessage(role="user", parts=[FilePart(data="data:text/plain,hello", media_type="text/plain")])
    with pytest.raises(ValidationError, match="base64"):
        await generate_text(model=language_model, messages=[invalid])


@pytest.mark.parametrize("model", GEMINI_MODELS)
async def test_gemini_drops_foreign_provider_history(model):
    anthropic = create_anthropic(api_key="test", fetch=AsyncMock(return_value=claude(THINKING, reason="max_tokens")))
    previous = await generate_text(model=anthropic("claude-opus-5-5"), prompt="hi")
    assert any(part.type == "provider-data" for message in previous.messages for part in message.parts)
    openai = create_openai(api_key="test", fetch=AsyncMock(return_value=json_response({
        "id": "resp_1", "status": "completed", "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]},
        ],
    })))
    second = await generate_text(model=openai("gpt-6-luna"), prompt="again")
    history = [*previous.messages, *second.messages, create_text_message("user", "next")]

    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    await generate_text(model=client("gemini", fetch)(model), messages=history)
    contents = body(fetch)["contents"]
    assert "ProviderDataPart" not in json.dumps(contents)
    assert contents == [
        {"role": "user", "parts": [{"text": "hi"}]},
        {"role": "user", "parts": [{"text": "again"}]},
        {"role": "model", "parts": [{"text": "hello"}]},
        {"role": "user", "parts": [{"text": "next"}]},
    ]


@pytest.mark.parametrize("host", ["gemini", "vertex"])
@pytest.mark.parametrize("model", GEMINI_MODELS)
async def test_gemini_excludes_thoughts_from_answers(host, model):
    payload = segment("answer", "STOP")
    candidate = payload["candidates"][0]
    candidate["content"]["parts"].insert(0, {"thought": True, "text": "thinking"})
    candidate["groundingMetadata"] = {
        "groundingChunks": [{"web": {"uri": "https://a.test/"}}],
        "groundingSupports": [{"segment": {"text": "answer", "partIndex": 1, "startIndex": 0, "endIndex": 6},
                               "groundingChunkIndices": [0]}],
    }
    fetch = AsyncMock(side_effect=[json_response(payload), sse(payload), json_response(payload),
                                   json_response(segment("ok", "STOP"))])
    provider = client(host, fetch)
    result = await generate_text(model=provider(model), prompt="q")
    assert result.text == "answer"
    assert (await stream_text(model=provider(model), prompt="q").collect()).text == "answer"
    grounded = await generate_grounded_text(model=provider.grounded_language_model(model), prompt="q")
    assert grounded.text == "answer"
    assert (grounded.supports[0].start_index, grounded.supports[0].end_index) == (0, 6)
    await generate_text(model=provider(model), messages=[*result.messages, create_text_message("user", "more")])
    assert "thinking" not in json.dumps(body(fetch))


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_gemini_default_models_are_current(host):
    fetch = AsyncMock(return_value=json_response({"name": "batches/1"}))
    provider = client(host, fetch)
    await provider.images().generate(prompt="cat")
    await provider.images().edit(prompt="cat", image=b"png")
    await provider.images().variation(image=b"png")
    assert all("/gemini-3.1-flash-lite-image:generateContent" in call.args[0] for call in fetch.await_args_list)
    assert default_model_catalog.find(host, "gemini-3.1-flash-lite-image").availability == "stable"
    if host == "gemini":
        await provider.batches().create({"batch": {}})
        assert "/models/gemini-3.5-flash-lite:batchGenerateContent" in fetch.await_args.args[0]
        assert default_model_catalog.find(host, "gemini-3.5-flash-lite").availability == "stable"


def test_azure_default_construction_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        create_azure_openai(api_key="test", endpoint="https://example.openai.azure.com")


@pytest.mark.parametrize(("model", "options", "expected"), [
    ("claude-opus-5-6", {}, 16000),
    ("claude-sonnet-4-6", {}, 1024),
    ("claude-sonnet-4-6", {"reasoning": ReasoningConfig(budget_tokens=2000)}, 16000),
    ("claude-sonnet-4-6", {"reasoning": ReasoningConfig(budget_tokens=20000)}, 21024),
    ("claude-sonnet-5", {"reasoning": ReasoningConfig(effort="none")}, 1024),
    ("claude-opus-5-6", {"max_tokens": 300}, 300),
])
async def test_anthropic_default_max_tokens(model, options, expected):
    fetch = AsyncMock(side_effect=[claude(), claude_stream("end_turn", {"type": "text", "text": "ok"}), claude()])
    provider = create_anthropic(api_key="test", fetch=fetch)
    await generate_text(model=provider(model), prompt="q", **options)
    await stream_text(model=provider(model), prompt="q", **options).collect()
    await generate_grounded_text(model=provider.grounded_language_model(model), prompt="q", **options)
    assert [call.kwargs["json_body"]["max_tokens"] for call in fetch.await_args_list] == [expected] * 3


async def test_anthropic_2026_api_version_validates_removed_shapes():
    fetch = AsyncMock(return_value=claude())
    provider = create_anthropic(api_key="test", fetch=fetch, anthropic_version="2026-10-21")
    model = provider.native.language_model("claude-sonnet-4-6")
    question = create_text_message("user", "q")
    document = ModelMessage(role="assistant", parts=[FilePart(data="AAAA", media_type="application/pdf")])
    cited = {"type": "text", "text": "q", "citations": [{"type": "char_location"}]}
    citations = ModelMessage(role="user", parts=[ProviderDataPart(provider="anthropic", data={
        "type": "raw_content_block", "block": {"type": "search_result", "content": [cited]},
    })])
    for request in (
        ModelGenerateInput(messages=[question], temperature=1),
        ModelGenerateInput(messages=[question], provider_options={"top_k": 5}),
        ModelGenerateInput(messages=[question, document, question]),
        ModelGenerateInput(messages=[citations]),
    ):
        with pytest.raises(UnsupportedFeatureError, match="2026-10-21"):
            await model.generate(request)
        with pytest.raises(UnsupportedFeatureError, match="2026-10-21"):
            await model.stream(request)
    with pytest.raises(UnsupportedFeatureError, match="2026-10-21"):
        await generate_grounded_text(model=provider.grounded_language_model("claude-sonnet-4-6"), prompt="q", temperature=0)
    with pytest.raises(UnsupportedFeatureError, match="2026-10-21"):
        await provider.tokens().count(model_id="claude-sonnet-4-6", messages=[citations])
    with pytest.raises(UnsupportedFeatureError, match="2026-10-21"):
        await provider.native.messages().create({"model": "claude-sonnet-4-6", "top_p": 0.5})
    fetch.assert_not_awaited()

    await generate_text(model=model, prompt="q")
    assert fetch.await_args.kwargs["headers"]["anthropic-version"] == "2026-10-21"
    legacy = create_anthropic(api_key="test", fetch=fetch)("claude-sonnet-4-6")
    await generate_text(model=legacy, prompt="q", temperature=0.2)
    assert fetch.await_args.kwargs["headers"]["anthropic-version"] == "2023-06-01"
    assert body(fetch)["temperature"] == 0.2


async def test_bedrock_tool_choice_none_withholds_tools_across_turns():
    fake = FakeBedrockStreamClient()
    model = create_bedrock(client=fake).native.language_model("anthropic.claude-sonnet-4-6")
    tools = lookup_tools([])
    await generate_text(model=model, prompt="q", tools=tools, tool_choice="none")
    history = [
        create_text_message("user", "q"),
        ModelMessage(role="assistant", parts=[ToolCallPart(tool_call=ToolCall(id="t1", name="lookup", input={"value": "a"}))]),
        ModelMessage(role="tool", parts=[ToolResultPart(tool_result=ToolExecutionResult(
            tool_call_id="t1", tool_name="lookup", output={"found": True}))]),
    ]
    await generate_text(model=model, messages=history, tools=tools, tool_choice="none")
    stream = await model.stream(ModelGenerateInput(messages=history, tools=tools, tool_choice="none"))
    assert [event async for event in stream]
    assert all("toolConfig" not in payload for payload in fake.payloads)
    for payload in fake.payloads[1:]:
        assert payload["messages"][1]["content"] == [{"text": '[Tool call lookup (t1): {"value": "a"}]'}]
        assert payload["messages"][2]["content"] == [{"text": '[Tool result (t1): {"found": true}]'}]

    plain = FakeBedrockClient()
    model = create_bedrock(client=plain).native.language_model("anthropic.claude-sonnet-4-6")
    await generate_text(model=model, messages=[*history, ModelMessage(role="assistant", parts=[TextPart(text="x")]),
                                               create_text_message("user", "again")], tools=tools, tool_choice="auto")
    assert "toolConfig" in plain.payloads[0] and "toolUse" in plain.payloads[0]["messages"][1]["content"][0]


def test_certification_policies_expect_stable_models():
    for name in (CURRENT_POLICY_PATH, CURRENT_POLICY_PATH.with_name("provider-release-canary-policy.json")):
        policy = load_policy(name)
        validate_tier1_inventory(policy, TIER_1_PROVIDERS)
        for target in policy.targets:
            if target.expected_model:
                entry = default_model_catalog.find(target.provider, target.expected_model)
                allowed = ("stable",) if target.tier1 else ("stable", "preview")
                assert entry is not None and entry.availability in allowed, target.expected_model


@pytest.mark.parametrize("provider", TIER_1_PROVIDERS)
def test_prepared_certification_binds_wheel_and_target(provider, tmp_path, monkeypatch):
    version = run_live_smoke._source_package_version()
    wheel = tmp_path / f"zhivex_ai_sdk-{version}-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    environment = prepare(provider, wheel=wheel, revision="a" * 40, output_dir=tmp_path / "out")
    model_env = run_live_smoke._PROVIDER_MODEL_ENV[provider]
    for name, value in {
        model_env: "deployment", **environment,
        "ZHIVEX_SMOKE_USE_INSTALLED": "1", "ZHIVEX_SMOKE_STRICT": "1", "ZHIVEX_SMOKE_AGENTS": "1",
        "ZHIVEX_SMOKE_PORTABLE_CERTIFICATION": "1", "ZHIVEX_SMOKE_META_CERTIFICATION": "1",
        "GITHUB_REPOSITORY": "Zhivex/zhivex-ai-sdk-py", "GITHUB_RUN_ID": "1", "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_WORKFLOW": "Tier-1 provider certification",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(run_live_smoke, "_observed_package_version", lambda: version)

    policy = run_live_smoke._load_release_smoke_policy()
    run_live_smoke._validate_release_smoke_configuration(policy, selected={provider})
    operations = run_live_smoke._operations_for_outcome(provider, agent_ran=True)
    assert operations == set(policy["required_providers"][provider]["operations"])
    run_live_smoke._write_release_smoke_evidence(policy=policy, executed_operations={provider: operations}, failures=0)
    assert verify_provider_certification.main([
        "--policy", environment["ZHIVEX_CERTIFICATION_POLICY"],
        "--evidence", environment["ZHIVEX_SMOKE_EVIDENCE_PATH"],
        "--require-target", environment["ZHIVEX_CERTIFICATION_TARGET"],
        "--report", str(tmp_path / "report.json"),
    ]) == 0
    wheel.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA256"):
        run_live_smoke._validate_release_smoke_configuration(policy, selected={provider})


def test_prepared_certification_rejects_unknown_inputs(tmp_path):
    with pytest.raises(ValueError, match="wheel"):
        prepare("openai", wheel=Path("zhivex_ai_sdk-0.23.0-py3-none-any.whl"), revision="a" * 40, output_dir=tmp_path)
    with pytest.raises(ValueError, match="target"):
        prepare("ollama", wheel=tmp_path, revision="a" * 40, output_dir=tmp_path)
