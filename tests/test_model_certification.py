"""Per-model certification targets, exercised without provider calls."""

import functools
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scripts import run_live_smoke as smoke
from scripts import verify_provider_certification
from scripts.prepare_provider_certification import CURRENT_POLICY_PATH, prepare
from scripts.provider_certification import load_policy
from zhivex_ai import default_model_catalog

POLICY = load_policy(CURRENT_POLICY_PATH)
TARGETS = [target for target in POLICY.targets if not target.tier1]
CREDENTIALS = [
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "AZURE_OPENAI_API_KEY", "VERTEX_ACCESS_TOKEN",
    "GOOGLE_CLOUD_PROJECT", "QWEN_API_KEY", "MOONSHOT_API_KEY", "DEEPSEEK_API_KEY", "MODEL_API_KEY",
    "OPENROUTER_API_KEY", "OLLAMA_API_KEY",
]
FACTORIES = [name for name in vars(smoke) if name.startswith("create_")]


def bind(target, tmp_path, monkeypatch, **extra):
    version = smoke._source_package_version()
    wheel = tmp_path / f"zhivex_ai_sdk-{version}-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    environment = prepare(target.provider, wheel=wheel, revision="a" * 40, output_dir=tmp_path / "out", **extra)
    for name, value in {
        **environment, "ZHIVEX_SMOKE_USE_INSTALLED": "1", "ZHIVEX_SMOKE_STRICT": "1", "ZHIVEX_SMOKE_AGENTS": "1",
        "ZHIVEX_SMOKE_PORTABLE_CERTIFICATION": "1", "ZHIVEX_SMOKE_META_CERTIFICATION": "1",
        "GITHUB_REPOSITORY": "Zhivex/zhivex-ai-sdk-py", "GITHUB_RUN_ID": "1", "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_WORKFLOW": "Tier-1 provider certification",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(smoke, "_observed_package_version", lambda: version)
    monkeypatch.setattr(smoke, "_load_dotenv_if_available", lambda: None)
    return environment


def verify(environment, tmp_path):
    return verify_provider_certification.main([
        "--policy", environment["ZHIVEX_CERTIFICATION_POLICY"],
        "--evidence", environment["ZHIVEX_SMOKE_EVIDENCE_PATH"],
        "--require-target", environment["ZHIVEX_CERTIFICATION_TARGET"],
        "--report", str(tmp_path / "report.json"),
    ])


def configure(monkeypatch):
    for name in CREDENTIALS:
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.test")
    monkeypatch.setenv("ZHIVEX_SMOKE_OLLAMA_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("VERTEX_LOCATION", "global")


def fake_calls(monkeypatch, *, text=None):
    def reply(**kwargs):
        return SimpleNamespace(text=text or kwargs["prompt"].removeprefix("Reply with exactly "))

    async def structured(**kwargs):
        return SimpleNamespace(object=SimpleNamespace(nonce=json.loads(kwargs["prompt"].split("shape ")[1][:-1])["nonce"]))

    generate = AsyncMock(side_effect=reply)
    monkeypatch.setattr(smoke, "generate_text", generate)
    monkeypatch.setattr(smoke, "stream_text", lambda **kw: SimpleNamespace(collect=AsyncMock(side_effect=lambda: reply(**kw))))
    monkeypatch.setattr(smoke, "generate_object", structured)
    agent = AsyncMock()
    monkeypatch.setattr(smoke, "_run_agent_tool_smoke", agent)
    return generate, agent


def test_model_targets_match_the_catalog():
    canonical = {(t.provider, t.expected_model) for t in POLICY.targets if t.tier1}
    workflow = (CURRENT_POLICY_PATH.parents[1] / ".github/workflows/provider-certification.yml").read_text()
    assert TARGETS
    for target in TARGETS:
        entry = default_model_catalog.find(target.provider, target.expected_model)
        assert entry is not None and entry.model_id == target.expected_model
        assert entry.api_surface == "language" and entry.availability in ("stable", "preview")
        assert (target.provider, target.expected_model) not in canonical
        assert ("structured-output" in target.required_operations) == entry.capabilities.structured_output
        assert f"          - {target.provider}\n" in workflow


def test_selection_keeps_canonical_runs_unchanged(tmp_path, monkeypatch):
    canonical = next(t for t in POLICY.targets if t.provider == "openai" and t.tier1)
    environment = bind(canonical, tmp_path, monkeypatch)
    assert all(t.tier1 for t in load_policy(tmp_path / "out/certification-policy.json").targets)
    assert "target_id" not in smoke._load_release_smoke_policy()["required_providers"]["openai"]
    assert environment["ZHIVEX_CERTIFICATION_TARGET"] == "openai-standard"
    with pytest.raises(ValueError, match="No certification target"):
        prepare("kimi", wheel=tmp_path, revision="a" * 40, output_dir=tmp_path, target_id="openai-standard")


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: t.id)
async def test_model_target_round_trip(target, tmp_path, monkeypatch):
    configure(monkeypatch)
    environment = bind(target, tmp_path, monkeypatch, target_id=target.id)
    generate, agent = fake_calls(monkeypatch)
    assert await smoke.main() == 0
    assert generate.await_args.kwargs["model"].model_id == target.expected_model
    assert agent.await_args.kwargs["model_target"] is True
    assert verify(environment, tmp_path) == 0


@pytest.mark.parametrize("target", TARGETS, ids=lambda t: t.id)
async def test_adapters_accept_model_target_requests(target, monkeypatch):
    configure(monkeypatch)
    fetch = AsyncMock(side_effect=RuntimeError("offline"))
    for name in FACTORIES:
        monkeypatch.setattr(smoke, name, functools.partial(getattr(smoke, name), fetch=fetch))
    client = smoke._model_target_client(target.provider, target.surface)
    native = target.provider in ("openrouter", "ollama")
    model = client.native.language_model(target.expected_model) if native else client(target.expected_model)
    reasoning = smoke._model_target_reasoning(target.provider, target.expected_model)
    options = {"model": model, "prompt": "x", "reasoning": reasoning,
               "max_tokens": smoke._MODEL_TARGET_MAX_TOKENS, "max_retries": 0}
    calls = [lambda: smoke.generate_text(**options),
             lambda: smoke._run_agent_tool_smoke(provider=target.provider, model=model, model_target=True,
                                                 target_reasoning=reasoning)]
    if "structured-output" in target.required_operations:
        calls.append(lambda: smoke.generate_object(schema=smoke._PortableStructuredSmokeOutput, **options))
    for call in calls:
        fetch.reset_mock()
        with pytest.raises(Exception):
            await call()
        assert fetch.await_count, "the adapter rejected the request before sending it"


async def test_model_target_failures_keep_their_identity(tmp_path, monkeypatch):
    target = next(t for t in TARGETS if t.provider == "openrouter")
    environment = bind(target, tmp_path, monkeypatch, target_id=target.id)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def evidence():
        return json.loads(Path(environment["ZHIVEX_SMOKE_EVIDENCE_PATH"]).read_text())["targets"][0]

    assert await smoke.main() == 1
    assert (evidence()["target_id"], evidence()["result"]) == (target.id, "blocked")
    configure(monkeypatch)
    fake_calls(monkeypatch, text="nope")
    assert await smoke.main() == 1
    assert (evidence()["target_id"], evidence()["diagnostic_code"]) == (target.id, "SMOKE_OUTPUT_MISMATCH")
    assert verify(environment, tmp_path) == 1
