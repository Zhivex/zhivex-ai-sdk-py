from __future__ import annotations

import argparse
from email.parser import Parser
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import tomllib
import venv
import zipfile


ROOT = Path(__file__).resolve().parents[1]
EXTRAS_IMPORTS = {
    "vertex": ["google.auth", "google.auth.transport.requests"],
    "realtime": ["websockets"],
    "postgres": ["asyncpg"],
    "mcp": ["mcp"],
    "api": ["fastapi", "uvicorn"],
    "a2a": ["a2a", "fastapi"],
    "ag-ui": ["ag_ui"],
    "otel": ["opentelemetry", "opentelemetry.sdk"],
    "docx": ["docx"],
}


def _package_version() -> str:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    return str(pyproject["project"]["version"])


def _canonical_project_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def _artifact_version(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", value)


def _run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command))
    subprocess.run(command, check=True, env=env)


def _venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _venv_bin(venv_dir: Path, name: str) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / f"{name}.exe"
    return venv_dir / "bin" / name


def _create_venv(path: Path) -> Path:
    builder = venv.EnvBuilder(with_pip=True, clear=True)
    try:
        builder.create(path)
    except subprocess.CalledProcessError:
        uv = shutil.which("uv")
        if uv is None:
            raise
        _run([uv, "venv", "--seed", str(path)])
    return _venv_python(path)


def _select_release_artifact(dist_dir: Path, *, version: str, kind: str) -> Path:
    normalized_version = _artifact_version(version)
    if kind == "wheel":
        candidates = sorted(dist_dir.glob("zhivex_ai_sdk-*.whl"))
        matches = [path for path in candidates if path.name.startswith(f"zhivex_ai_sdk-{normalized_version}-")]
    elif kind == "sdist":
        candidates = sorted(dist_dir.glob("zhivex_ai_sdk-*.tar.gz"))
        matches = [path for path in candidates if path.name == f"zhivex_ai_sdk-{normalized_version}.tar.gz"]
    else:
        raise ValueError(f"Unknown release artifact kind: {kind}")

    if len(candidates) != 1 or len(matches) != 1:
        names = ", ".join(path.name for path in candidates) or "none"
        raise RuntimeError(
            f"Expected exactly one {kind} artifact for version {version} in {dist_dir}; found: {names}. "
            "Remove stale or mismatched artifacts and rebuild the release candidate."
        )
    return matches[0]


def _verify_wheel_metadata(wheel: Path, *, expected_version: str) -> None:
    with zipfile.ZipFile(wheel) as archive:
        metadata_names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            raise RuntimeError(f"Expected exactly one METADATA file in {wheel.name}; found {len(metadata_names)}.")
        metadata = Parser().parsestr(archive.read(metadata_names[0]).decode("utf-8"))

    project_name = str(metadata.get("Name") or "")
    version = str(metadata.get("Version") or "")
    if _canonical_project_name(project_name) != "zhivex-ai-sdk":
        raise RuntimeError(f'Wheel {wheel.name} has unexpected project name {project_name!r}.')
    if version != expected_version:
        raise RuntimeError(
            f'Wheel {wheel.name} metadata version mismatch: expected {expected_version!r}, received {version!r}.'
        )


def _verify_sdist_metadata(sdist: Path, *, expected_version: str) -> None:
    with tarfile.open(sdist, "r:gz") as archive:
        pyproject_members = [
            member
            for member in archive.getmembers()
            if member.isfile() and len(Path(member.name).parts) == 2 and Path(member.name).name == "pyproject.toml"
        ]
        if len(pyproject_members) != 1:
            raise RuntimeError(
                f"Expected exactly one top-level pyproject.toml in {sdist.name}; found {len(pyproject_members)}."
            )
        stream = archive.extractfile(pyproject_members[0])
        if stream is None:
            raise RuntimeError(f"Could not read pyproject.toml from {sdist.name}.")
        pyproject = tomllib.loads(stream.read().decode("utf-8"))

    project = pyproject.get("project") or {}
    project_name = str(project.get("name") or "")
    version = str(project.get("version") or "")
    if _canonical_project_name(project_name) != "zhivex-ai-sdk":
        raise RuntimeError(f'Sdist {sdist.name} has unexpected project name {project_name!r}.')
    if version != expected_version:
        raise RuntimeError(
            f'Sdist {sdist.name} metadata version mismatch: expected {expected_version!r}, received {version!r}.'
        )


def _install(python: Path, requirement: str) -> None:
    _run([str(python), "-m", "pip", "install", "--disable-pip-version-check", requirement])


def _smoke_code(expected_version: str) -> str:
    return textwrap.dedent(
        f"""
        import asyncio
        import importlib.util
        assert importlib.util.find_spec("websockets") is None, "core unexpectedly installs websockets"
        from dataclasses import dataclass
        from importlib import metadata, resources

        import zhivex_ai
        astra = zhivex_ai.create_openai(api_key="artifact-test")("gpt-6.3-astra")
        assert astra.capabilities.audio_input and astra.capabilities.tools
        assert zhivex_ai.create_gemini(api_key="artifact-test")("gemini-4-neon").capabilities.parallel_tool_calls
        assert zhivex_ai.create_qwen(api_key="artifact-test")("qwen4-max").capabilities.files
        from zhivex_ai.catalog import default_model_catalog
        assert default_model_catalog.find("openai", astra.model_id).max_output_tokens == 128_000
        from datetime import date
        flash = default_model_catalog.find("gemini", "gemini-3.8-flash").pricing
        assert flash.for_date(date(2026, 12, 31)).output_per_1m_tokens == 3.75
        assert flash.for_date(date(2027, 1, 1)).output_per_1m_tokens == 7.5
        assert default_model_catalog.find("meta", "muse-spark-1.2-contributor").availability == "retired"
        omni = zhivex_ai.create_qwen(api_key="artifact-test").native.language_model("qwen3.8-omni-flash")
        assert omni.capabilities.files and omni.capabilities.audio_input
        assert not omni.capabilities.audio_output and not omni.capabilities.structured_output
        from pydantic import BaseModel
        from zhivex_ai.api_stability import BETA_EXPORTS, STABLE_EXPORTS
        from zhivex_ai import (
            Agent,
            AgentContext,
            AgentHooks,
            AgentMiddleware,
            AgentRunRequest,
            GatewayConfig,
            GatewayError,
            GatewayMessage,
            GatewayModelTarget,
            ModelCatalogEntry,
            ModelMessage,
            ToolCall,
            create_deepseek,
            create_gateway,
            create_meta,
            create_model_catalog,
            create_openai,
            create_qwen,
            create_text_message,
            generate_text,
            run_agent,
            tool,
        )
        from zhivex_ai.evals import (
            AgentEvaluationCase,
            AgentEvaluationGate,
            GenerateResult,
            create_mock_language_model,
            run_agent_evaluation_experiment,
        )
        from zhivex_ai.experimental import stream_live_agent as experimental_stream_live_agent
        from zhivex_ai.live import stream_live_agent as stable_stream_live_agent
        from zhivex_ai.beta.models import default_model_catalog as beta_catalog
        assert beta_catalog is zhivex_ai.default_model_catalog
        from zhivex_ai.decisions import PredicateQuestion, create_decision_model
        from zhivex_ai.integrations.protocols import A2AAgentExecutor, ProtocolLimits, create_a2a_agent_card
        from zhivex_ai.integrations.responses import InMemoryResponsesEventStore, ResponsesAgentHost
        from zhivex_ai.model_profiles import ModelProfile, with_model_profiles
        from zhivex_ai.providers.base import ProviderAdapter
        from zhivex_ai.workflows import (
            SequentialAgent,
            WorkflowBuilder,
            WorkflowCheckpoint,
            WorkflowStep,
            create_in_memory_workflow_checkpoint_store,
            create_in_memory_workflow_lease_manager,
            migrate_workflow_checkpoint,
        )
        from zhivex_ai.types import ToolCallPart

        assert metadata.version("zhivex-ai-sdk") == {expected_version!r}
        assert "Agent" in zhivex_ai.__all__
        assert "AgentHooks" in zhivex_ai.__all__
        assert "AgentMiddleware" in zhivex_ai.__all__
        assert "AgentRunRequest" in zhivex_ai.__all__
        assert "create_deepseek" in zhivex_ai.__all__
        assert "create_meta" in zhivex_ai.__all__
        assert "create_meta" in STABLE_EXPORTS
        assert "ModelCatalog" in STABLE_EXPORTS
        assert "ModelPricing" in STABLE_EXPORTS
        assert "SQLiteAgentRunStore" in STABLE_EXPORTS
        assert "create_sqlite_agent_memory_store" in STABLE_EXPORTS
        assert "default_model_catalog" in BETA_EXPORTS
        catalog = zhivex_ai.create_model_catalog([
            zhivex_ai.ModelCatalogEntry(
                provider="example", model_id="reviewed-v1", aliases=("reviewed",),
                pricing=zhivex_ai.ModelPricing(
                    currency="USD", source_url="https://example.com/pricing",
                    input_per_1m_tokens=2,
                ),
            ),
        ])
        assert catalog.find("example", "reviewed").pricing.conservative_cost_per_1k_tokens() == 0.002
        assert "meta_hosted_tool" in BETA_EXPORTS
        assert "meta_tool_search_tool" in BETA_EXPORTS
        assert "meta_web_search_tool" in BETA_EXPORTS
        assert "generate_text" in zhivex_ai.__all__
        assert "WorkflowGraph" in zhivex_ai.__all__
        assert "resume_workflow" in zhivex_ai.__all__
        assert "run_agent_evaluation_experiment" in zhivex_ai.__all__
        assert "AgentEvaluationTrialResult" in zhivex_ai.__all__
        assert "ProtocolLimits" in zhivex_ai.__all__
        assert "ResponsesEventStore" in zhivex_ai.__all__
        assert "WorkflowLeaseManager" in zhivex_ai.__all__
        assert "cancel_workflow" in zhivex_ai.__all__
        assert "WorkflowGraph" in STABLE_EXPORTS
        assert "WorkflowCheckpoint" in STABLE_EXPORTS
        assert "migrate_workflow_checkpoint" in STABLE_EXPORTS
        assert "create_temporal_workflow_adapter" in BETA_EXPORTS
        assert "create_a2a_app" in zhivex_ai.__all__
        assert "create_responses_app" in zhivex_ai.__all__
        assert experimental_stream_live_agent is zhivex_ai.stream_live_agent
        assert stable_stream_live_agent is zhivex_ai.stream_live_agent
        assert create_decision_model(create_openai(api_key="smoke")).model_id == "gpt-6-luna"
        assert PredicateQuestion("ok?").type == "predicate"
        assert "stream_live_agent" in STABLE_EXPORTS
        assert with_model_profiles(create_openai(api_key="smoke"), dict(smoke=ModelProfile(base_model="gpt-6.2-sol")))("smoke").model_id == "smoke"
        assert resources.files("zhivex_ai").joinpath("py.typed").is_file()
        assert resources.files("zhivex_ai").joinpath("__init__.pyi").is_file()
        deepseek = create_deepseek(api_key="artifact-smoke-key")
        assert deepseek("deepseek-v4-flash").provider == "deepseek"
        meta = create_meta(api_key="artifact-smoke-key")
        assert meta("muse-spark-1.2").provider == "meta"
        legacy_checkpoint = WorkflowCheckpoint(
            checkpoint_id="artifact-legacy-checkpoint",
            run_id="artifact-legacy-run",
            workflow_name="artifact_legacy",
            definition_version="1",
            definition_digest="sha256:artifact",
            schema_version=1,
        )
        migrated_checkpoint = migrate_workflow_checkpoint(
            legacy_checkpoint,
            applied_at_ms=1725000000000,
        )
        assert legacy_checkpoint.schema_version == 1
        assert migrated_checkpoint.schema_version == 2
        assert migrated_checkpoint.migration_history[0].migration_id == "workflow-checkpoint-v1-to-v2"

        async def main():
            model = create_mock_language_model(responses=[GenerateResult(text="hello", finish_reason="stop")])
            text = await generate_text(model=model, prompt="hello")
            assert text.text == "hello"

            gateway_attempts = []
            gateway = create_gateway(
                GatewayConfig(
                    adapters={{"openai": create_openai(api_key="artifact-smoke-key")}},
                    max_retries=0,
                    on_attempt=lambda payload: gateway_attempts.append(payload),
                )
            )
            try:
                await gateway.generate(
                    messages=[GatewayMessage(role="user", content="must-not-reach-provider")],
                    primary=GatewayModelTarget(provider="openai", model_id="unknown-artifact-price"),
                    max_cost_per_1k_tokens=1,
                )
            except GatewayError as error:
                assert not error.retryable
            else:
                raise AssertionError("Unknown gateway pricing must fail closed under a configured budget.")
            assert gateway_attempts == [
                {{
                    "attemptId": "0:0",
                    "phase": "finished",
                    "terminal": True,
                    "provider": "openai",
                    "modelId": "unknown-artifact-price",
                    "ok": False,
                    "latencyMs": 0,
                    "errorMessage": "Skipped because model cost is unknown under the configured budget.",
                    "errorType": "policy_skip",
                    "retryable": False,
                    "reason": "cost_unknown",
                    "retry": 0,
                    "targetRank": 0,
                }}
            ]
            assert "must-not-reach-provider" not in str(gateway_attempts)

            class FailingArtifactModel:
                capabilities = model.capabilities

                async def generate(self, input):
                    raise RuntimeError("503 artifact primary failure")

            artifact_models = {{
                "primary-fails": FailingArtifactModel(),
                "ultra-pro-flash-lite": create_mock_language_model(
                    responses=[GenerateResult(text="heuristic", finish_reason="stop")]
                ),
                "plain-model": create_mock_language_model(
                    responses=[GenerateResult(text="catalog", finish_reason="stop")]
                ),
            }}
            catalog_gateway = create_gateway(
                GatewayConfig(
                    adapters={{
                        "openai": ProviderAdapter(
                            name="openai",
                            language_model_factory=lambda model_id: artifact_models[model_id],
                        )
                    }},
                    model_catalog=create_model_catalog(
                        [
                            ModelCatalogEntry(
                                provider="openai",
                                model_id="primary-fails",
                                recommended_for=["chat"],
                            ),
                            ModelCatalogEntry(
                                provider="openai",
                                model_id="ultra-pro-flash-lite",
                                recommended_for=["chat"],
                            ),
                            ModelCatalogEntry(
                                provider="openai",
                                model_id="canonical-speed-model",
                                aliases=["plain-model"],
                                cost_per_1k_tokens=0.25,
                                recommended_for=["speed"],
                                availability="preview",
                            ),
                        ]
                    ),
                    max_retries=0,
                )
            )
            catalog_result = await catalog_gateway.generate(
                messages=[GatewayMessage(role="user", content="catalog route")],
                primary=GatewayModelTarget(provider="openai", model_id="primary-fails"),
                fallbacks=[
                    GatewayModelTarget(provider="openai", model_id="ultra-pro-flash-lite"),
                    GatewayModelTarget(provider="openai", model_id="plain-model"),
                ],
                routing_mode="speed",
            )
            assert catalog_result.text == "catalog"
            assert catalog_result.model_used == "plain-model"
            catalog_evidence = catalog_result.route_decision.target_evidence[1]
            assert catalog_evidence.canonical_model_id == "canonical-speed-model"
            assert catalog_evidence.scoring_source == "model_catalog"
            assert catalog_evidence.recommended_for == ("speed",)
            assert catalog_evidence.availability == "preview"
            assert catalog_evidence.cost_per_1k_tokens == 0.25
            assert catalog_evidence.cost_source == "model_catalog"

            tool_executions = []

            def validate_release(input):
                tool_executions.append(dict(input))
                return {{"nonce": input.get("nonce"), "validated": input.get("nonce") == "artifact-smoke"}}

            agent = Agent(
                name="assistant",
                model=create_mock_language_model(
                    responses=[
                        GenerateResult(
                            messages=[
                                ModelMessage(
                                    role="assistant",
                                    parts=[
                                        ToolCallPart(
                                            tool_call=ToolCall(
                                                id="artifact-tool-call",
                                                name="validate_release",
                                                input={{"nonce": "artifact-smoke"}},
                                            )
                                        )
                                    ],
                                )
                            ]
                        ),
                        GenerateResult(
                            text="agent-tool-ok",
                            messages=[create_text_message("assistant", "agent-tool-ok")],
                            finish_reason="stop",
                        ),
                    ]
                ),
                tools={{
                    "validate_release": tool(
                        name="validate_release",
                        schema=dict,
                        execute=validate_release,
                    )
                }},
            )
            run = await run_agent(agent=agent, prompt="go")
            assert run.text == "agent-tool-ok"
            assert tool_executions == [{{"nonce": "artifact-smoke"}}]
            assert len(run.tool_results) == 1
            assert run.tool_results[0].output == {{"nonce": "artifact-smoke", "validated": True}}

            @dataclass
            class Deps:
                tenant: str

            class Decision(BaseModel):
                approved: bool

            lifecycle = []

            class Hooks(AgentHooks):
                async def on_agent_start(self, context, agent):
                    lifecycle.append(("start", context.deps.tenant))

                async def on_agent_end(self, context, agent, result):
                    lifecycle.append(("end", result.output.approved))

            def instructions(context: AgentContext[Deps]):
                return f"Review for tenant {{context.deps.tenant}}."

            async def require_deps(request, call_next):
                assert request.deps is not None
                return await call_next(request)

            typed_agent: Agent[Deps, Decision] = Agent(
                name="typed",
                model=create_mock_language_model(
                    responses=[
                        GenerateResult(
                            text='{{"approved":true}}',
                            messages=[create_text_message("assistant", '{{"approved":true}}')],
                            finish_reason="stop",
                        )
                    ]
                ),
                instructions=instructions,
                output_type=Decision,
                hooks=[Hooks()],
            )
            typed = await run_agent(
                agent=typed_agent,
                prompt="go",
                deps=Deps(tenant="artifact"),
                middleware=[require_deps],
            )
            assert typed.output == Decision(approved=True)
            assert lifecycle == [("start", "artifact"), ("end", True)]

            workflow = SequentialAgent(
                name="release_smoke",
                steps=[
                    WorkflowStep(
                        "step",
                        Agent(
                            name="worker",
                            model=create_mock_language_model(
                                responses=[GenerateResult(text="workflow-ok", finish_reason="stop")]
                            ),
                        ),
                        prompt="go",
                        output_key="out",
                    )
                ],
            )
            result = await workflow.run()
            assert result.state["out"] == "workflow-ok"

            workflow_leases = create_in_memory_workflow_lease_manager()
            graph = (
                WorkflowBuilder("release_graph")
                .add_step(
                    WorkflowStep(
                        "step",
                        Agent(
                            name="graph-worker",
                            model=create_mock_language_model(
                                responses=[GenerateResult(text="graph-ok", finish_reason="stop")]
                            ),
                        ),
                        output_key="out",
                    ),
                    entrypoint=True,
                )
                .build(
                    checkpoint_store=create_in_memory_workflow_checkpoint_store(),
                    lease_manager=workflow_leases,
                )
            )
            graph_result = await graph.run(idempotency_key="artifact-graph")
            assert graph_result.state["out"] == "graph-ok"
            assert graph_result.checkpoint.sequence > 0
            assert graph_result.checkpoint.metadata["execution_lease"]["fencing_token"] == 1

            def evaluation_agent(_case):
                return Agent(
                    name="evaluation",
                    model=create_mock_language_model(
                        responses=[GenerateResult(text="eval-ok", finish_reason="stop")]
                    ),
                )

            experiment = await run_agent_evaluation_experiment(
                variants={{"baseline": evaluation_agent, "candidate": evaluation_agent}},
                dataset=[AgentEvaluationCase(name="artifact", prompt="go")],
                gates=[AgentEvaluationGate("pass_rate", minimum=1.0, max_regression=0.0)],
                repetitions=2,
                max_concurrency=2,
            )
            assert experiment.ok
            assert experiment.to_dict()["baseline"] == "baseline"
            assert experiment.variants[0].report.trial_total == 2
            assert "testsuites" in experiment.to_junit_xml()

            hosted_agent = Agent(
                name="hosted",
                model=create_mock_language_model(
                    responses=[GenerateResult(text="responses-ok", finish_reason="stop")]
                ),
            )
            response_store = InMemoryResponsesEventStore()
            hosted = await ResponsesAgentHost(
                {{"default": hosted_agent}},
                limits=ProtocolLimits(max_text_chars=1024),
                event_store=response_store,
            ).create(
                {{"model": "default", "input": "go"}}
            )
            assert hosted["output"][0]["content"][0]["text"] == "responses-ok"
            stored = await response_store.get(
                hosted["id"],
                invocation=zhivex_ai.ProtocolInvocation(
                    protocol="responses",
                    action="artifact-smoke",
                    external_ids={{"response_id": hosted["id"]}},
                ),
            )
            assert stored is not None and stored.status == "completed"

            card = create_a2a_agent_card(
                hosted_agent,
                url="https://example.com/a2a",
                version={expected_version!r},
            )
            assert card.to_dict()["supportedInterfaces"][0]["protocolVersion"] == "1.0"
            assert A2AAgentExecutor(hosted_agent).agent is hosted_agent

        asyncio.run(main())
        """
    )


def _architecture_smoke_code() -> str:
    """Exercise architecture additions through public APIs in the installed package."""
    return textwrap.dedent(
        """
        import asyncio
        from importlib import resources
        from pathlib import Path
        import tempfile

        from zhivex_ai import (
            Agent, AgentRunState, SQLiteAgentRunStore, ValidationError,
            create_sqlite_agent_memory_store, create_sqlite_checkpoint_store,
            generate_text, run_agent, stream_agent, stream_text,
        )
        from zhivex_ai.evals import GenerateResult, create_mock_language_model
        from zhivex_ai.types import StreamTextDeltaEvent

        # Packaging must retain internal modules used by the public runtime.
        for module in (
            "_agent_contracts.py", "_agent_context.py", "_agent_memory.py",
            "_agent_persistence.py", "_agent_execution.py", "_agent_tools.py",
            "_agent_skills.py", "_agent_streams.py", "_agent_live.py",
            "_agent_run_state.py", "_agent_approvals.py", "_postgres_store.py",
            "providers/_native_extensions.py",
        ):
            assert resources.files("zhivex_ai").joinpath(module).is_file(), module

        async def main():
            with tempfile.TemporaryDirectory(prefix="installed-agent-store-") as directory:
                path = str(Path(directory) / "agent.sqlite")
                stores = await asyncio.gather(*(SQLiteAgentRunStore.open(path) for _ in range(3)))
                claims = await asyncio.gather(*(
                    store.claim_idempotency_key(AgentRunState(
                        run_id=f"artifact-{index}", agent_name="artifact", provider="mock",
                        model_id="offline", idempotency_key="installed-claim",
                    )) for index, store in enumerate(stores)
                ))
                assert len({state.run_id for state in claims}) == 1
                memory = create_sqlite_agent_memory_store(path)
                checkpoints = create_sqlite_checkpoint_store(path)
                agent = Agent(
                    name="installed-architecture",
                    model=create_mock_language_model(responses=[GenerateResult(text="durable-ok", finish_reason="stop")]),
                    run_store=stores[0], memory=memory, checkpoint_store=checkpoints,
                )
                result = await run_agent(agent=agent, prompt="offline", total_timeout_ms=5000)
                restored = await stores[1].load(result.run_id)
                assert restored is not None and restored.status == "completed"
                assert restored.output_text == "durable-ok"
                assert (await memory.load(result.session.id)).messages
                assert await checkpoints.get_latest(run_id=result.run_id) is not None

            limited = Agent(
                name="installed-retention", trace_event_limit=1,
                model=create_mock_language_model(responses=[GenerateResult(text="retained-ok", finish_reason="stop")]),
            )
            async with stream_agent(agent=limited, prompt="offline", total_timeout_ms=5000) as stream:
                retained = await stream.collect()
                assert retained.text == "retained-ok"
                assert retained.trace is not None
                assert len(retained.trace.events) == 1
                assert retained.trace.events_dropped > 0
                try:
                    await anext(aiter(stream.event_stream()))
                except ValidationError:
                    pass
                else:
                    raise AssertionError("Evicted stream replay must fail explicitly.")

            class SlowModel:
                provider = "mock"
                model_id = "deadline"
                capabilities = create_mock_language_model().capabilities

                def __init__(self):
                    self.closed = False
                    self.cancelled = False

                async def generate(self, request):
                    try:
                        await asyncio.sleep(10)
                    finally:
                        self.cancelled = True

                async def stream(self, request):
                    async def events():
                        try:
                            yield StreamTextDeltaEvent(text_delta="started")
                            await asyncio.sleep(10)
                        finally:
                            self.closed = True
                    return events()

            slow = SlowModel()
            try:
                await generate_text(model=slow, prompt="offline", total_timeout_ms=20)
            except TimeoutError:
                assert slow.cancelled
            else:
                raise AssertionError("Generation must enforce its total deadline.")

            async def on_event(event):
                await asyncio.sleep(10)

            async with stream_text(model=slow, prompt="offline", total_timeout_ms=20, on_event=on_event) as stream:
                try:
                    await stream.collect()
                except TimeoutError:
                    assert slow.closed
                else:
                    raise AssertionError("Streaming callbacks must consume the total budget.")

            for invalid in (True, 1.5, float("nan"), float("inf")):
                try:
                    stream_text(model=slow, prompt="offline", total_timeout_ms=invalid)
                except ValidationError:
                    pass
                else:
                    raise AssertionError("Invalid deadline accepted before starting a stream.")

        asyncio.run(main())
        print("installed-architecture-ok")
        """
    )


def _run_base_smoke(python: Path, *, expected_version: str) -> None:
    _run([str(python), "-I", "-c", _smoke_code(expected_version)])
    _run([str(python), "-I", "-c", _architecture_smoke_code()])
    _run([str(python), "-I", str(ROOT / "scripts" / "smoke_live_runtime.py")])
    cli = _venv_bin(python.parent.parent, "zhivex-skills")
    _run([str(cli), "--help"])
    general_cli = _venv_bin(python.parent.parent, "zhivex")
    _run([str(general_cli), "--help"])


def _postgres_workflow_smoke_code() -> str:
    return textwrap.dedent(
        """
        import asyncio
        import os
        import re
        import uuid

        import asyncpg
        from zhivex_ai import (
            Agent,
            GenerateResult,
            WorkflowBuilder,
            WorkflowCheckpoint,
            WorkflowGraph,
            WorkflowStep,
            create_mock_language_model,
            create_postgres_agent_memory_store,
            create_postgres_agent_run_store,
            create_postgres_checkpoint_store,
            run_agent,
            create_postgres_workflow_checkpoint_store,
            create_postgres_workflow_lease_manager,
            migrate_workflow_run_checkpoint,
        )

        async def main():
            dsn = os.environ["ZHIVEX_TEST_POSTGRES_DSN"]
            table_prefix = f"zhivex_release_{uuid.uuid4().hex[:12]}"
            assert re.fullmatch(r"zhivex_release_[a-f0-9]{12}", table_prefix)
            pool = await asyncpg.create_pool(dsn=dsn, min_size=1, max_size=4)
            checkpoint_store = create_postgres_workflow_checkpoint_store(
                table_prefix=table_prefix,
                pool=pool,
            )
            lease_manager = create_postgres_workflow_lease_manager(
                table_prefix=table_prefix,
                pool=pool,
            )
            memory = create_postgres_agent_memory_store(table_prefix=table_prefix, pool=pool)
            agent_checkpoints = create_postgres_checkpoint_store(table_prefix=table_prefix, pool=pool)
            runs = create_postgres_agent_run_store(table_prefix=table_prefix, pool=pool)
            try:
                await asyncio.gather(memory.initialize(), agent_checkpoints.initialize(), runs.initialize())
                durable_agent = Agent(
                    name="installed-postgres-agent",
                    model=create_mock_language_model(responses=[GenerateResult(text="postgres-agent-ok", finish_reason="stop")]),
                    run_store=runs, memory=memory, checkpoint_store=agent_checkpoints,
                )
                agent_result = await run_agent(agent=durable_agent, prompt="offline", idempotency_key=f"{table_prefix}-agent")
                persisted = await runs.load(agent_result.run_id)
                assert persisted is not None and persisted.status == "completed"
                assert persisted.output_text == "postgres-agent-ok"
                assert (await memory.load(agent_result.session.id)).messages
                assert await agent_checkpoints.get_latest(run_id=agent_result.run_id) is not None
                async with create_postgres_agent_run_store(
                    dsn, table_prefix=table_prefix, pool_min_size=0, pool_max_size=2,
                ) as owned_runs:
                    restored_agent = await owned_runs.load(agent_result.run_id)
                    assert restored_agent is not None and restored_agent.output_text == "postgres-agent-ok"
                await owned_runs.close()
                graph = (
                    WorkflowBuilder("installed_postgres_release_smoke", definition_version="1")
                    .add_step(
                        WorkflowStep(
                            "persist",
                            Agent(
                                name="installed-postgres-worker",
                                model=create_mock_language_model(
                                    responses=[
                                        GenerateResult(
                                            text="postgres-workflow-ok",
                                            finish_reason="stop",
                                        )
                                    ]
                                ),
                            ),
                            output_key="result",
                        ),
                        entrypoint=True,
                    )
                    .build(
                        checkpoint_store=checkpoint_store,
                        lease_manager=lease_manager,
                    )
                )
                assert isinstance(graph, WorkflowGraph)
                result = await graph.run(idempotency_key=f"{table_prefix}-run")
                restored = await checkpoint_store.load_latest(result.run_id)
                history = await checkpoint_store.list_checkpoints(result.run_id)
                assert result.status == "completed"
                assert result.state["result"] == "postgres-workflow-ok"
                assert result.checkpoint.metadata["execution_lease"]["fencing_token"] == 1
                assert restored is not None
                assert restored.checkpoint_id == result.checkpoint.checkpoint_id
                assert restored.status == "completed"
                assert len(history) >= 3

                legacy_run_id = f"{table_prefix}-legacy"
                await checkpoint_store.append(
                    WorkflowCheckpoint(
                        checkpoint_id=f"{table_prefix}-legacy-cp",
                        run_id=legacy_run_id,
                        workflow_name="installed_postgres_migration_smoke",
                        definition_version="1",
                        definition_digest="sha256:installed-postgres-migration",
                        schema_version=1,
                    )
                )
                migrated = await migrate_workflow_run_checkpoint(
                    checkpoint_store,
                    legacy_run_id,
                    applied_at_ms=1725000000000,
                )
                migration_history = await checkpoint_store.list_checkpoints(legacy_run_id)
                assert [item.schema_version for item in migration_history] == [1, 2]
                assert migrated.transition.type == "workflow-checkpoint-schema-migrated"
                assert migrated.migration_history[0].migration_id == "workflow-checkpoint-v1-to-v2"
            finally:
                await memory.close()
                await agent_checkpoints.close()
                await runs.close()
                # Agent stores borrow this pool; close() must preserve its owner.
                async with pool.acquire() as borrowed_connection:
                    assert await borrowed_connection.fetchval("SELECT 1") == 1
                await checkpoint_store.close()
                await lease_manager.close()
                await pool.close()
                connection = await asyncpg.connect(dsn)
                try:
                    for suffix in (
                        "agent_memory",
                        "agent_checkpoints",
                        "runs",
                        "workflow_checkpoints",
                        "workflow_runs",
                        "workflow_leases",
                        "workflow_schema",
                    ):
                        await connection.execute(f'DROP TABLE IF EXISTS "{table_prefix}_{suffix}"')
                finally:
                    await connection.close()

        asyncio.run(main())
        print("postgres-workflow-ok")
        """
    )


def _run_postgres_workflow_smoke(python: Path, *, required: bool) -> None:
    if not os.getenv("ZHIVEX_TEST_POSTGRES_DSN"):
        if required:
            raise RuntimeError(
                "The installed Postgres workflow smoke is required, but ZHIVEX_TEST_POSTGRES_DSN is not set."
            )
        print("Skipping installed Postgres workflow smoke: ZHIVEX_TEST_POSTGRES_DSN is not set.")
        return
    _run([str(python), "-I", "-c", _postgres_workflow_smoke_code()])


def _run_extra_smoke(
    python: Path,
    extra: str,
    *,
    require_postgres_workflow_smoke: bool = False,
) -> None:
    imports = EXTRAS_IMPORTS[extra]
    lines = [
        "import importlib",
        "import zhivex_ai",
        *[f'importlib.import_module("{name}")' for name in imports],
    ]
    if extra == "a2a":
        lines.extend(
            [
                "from fastapi.testclient import TestClient",
                "from zhivex_ai import Agent, A2AAgentExecutor, create_a2a_agent_card, create_a2a_app, create_mock_language_model",
                "from zhivex_ai import GenerateResult",
                'agent = Agent(name="artifact-a2a", model=create_mock_language_model(responses=[GenerateResult(text="ok", finish_reason="stop")]))',
                'card = create_a2a_agent_card(agent, url="http://testserver/a2a", version="1.0.0")',
                "app = create_a2a_app(executor=A2AAgentExecutor(agent), card=card)",
                "with TestClient(app) as client:",
                '    response = client.post("/a2a/message:send", headers={"A2A-Version": "1.0"}, json={"message": {"messageId": "artifact", "role": "ROLE_USER", "parts": [{"text": "go"}]}})',
                "assert response.status_code == 200, response.text",
                'assert response.json()["task"]["status"]["state"] == "TASK_STATE_COMPLETED"',
            ]
        )
    elif extra == "ag-ui":
        lines.extend(
            [
                "import asyncio",
                "from zhivex_ai import Agent, create_mock_language_model, stream_agent_ag_ui, to_ag_ui_sse_response",
                "from zhivex_ai import GenerateResult",
                "async def smoke_ag_ui():",
                '    agent = Agent(name="artifact-ag-ui", model=create_mock_language_model(responses=[GenerateResult(text="ok", finish_reason="stop")]))',
                '    response = to_ag_ui_sse_response(stream_agent_ag_ui(agent=agent, prompt="go", thread_id="thread", run_id="run"))',
                "    frames = [frame async for frame in response.body]",
                '    assert b\'"type":"RUN_STARTED"\' in frames[0]',
                '    assert b\'"type":"RUN_FINISHED"\' in frames[-1]',
                "asyncio.run(smoke_ag_ui())",
            ]
        )
    lines.append('print("ok")')
    code = "\n".join(lines)
    _run([str(python), "-I", "-c", code])
    if extra == "postgres":
        _run_postgres_workflow_smoke(
            python,
            required=require_postgres_workflow_smoke,
        )


def verify_wheel(
    wheel: Path,
    *,
    extras: list[str],
    expected_version: str,
    require_postgres_workflow_smoke: bool = False,
) -> None:
    _verify_wheel_metadata(wheel, expected_version=expected_version)
    with tempfile.TemporaryDirectory(prefix="zhivex-wheel-smoke-") as temp_dir:
        python = _create_venv(Path(temp_dir) / "venv")
        _install(python, str(wheel))
        _run_base_smoke(python, expected_version=expected_version)

    for extra in extras:
        with tempfile.TemporaryDirectory(prefix=f"zhivex-extra-{extra}-") as temp_dir:
            python = _create_venv(Path(temp_dir) / "venv")
            requirement = f"zhivex-ai-sdk[{extra}] @ {wheel.resolve().as_uri()}"
            _install(python, requirement)
            _run_extra_smoke(
                python,
                extra,
                require_postgres_workflow_smoke=require_postgres_workflow_smoke,
            )


def verify_sdist(sdist: Path, *, expected_version: str) -> None:
    _verify_sdist_metadata(sdist, expected_version=expected_version)
    with tempfile.TemporaryDirectory(prefix="zhivex-sdist-smoke-") as temp_dir:
        python = _create_venv(Path(temp_dir) / "venv")
        _install(python, str(sdist))
        _run_base_smoke(python, expected_version=expected_version)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify built Zhivex AI SDK release artifacts in fresh venvs.")
    parser.add_argument("--dist-dir", default=str(ROOT / "dist"))
    parser.add_argument("--skip-sdist", action="store_true", help="Skip installing the source distribution.")
    parser.add_argument(
        "--extras",
        default="postgres,mcp,api,a2a,ag-ui,otel,docx,realtime,vertex",
        help="Comma-separated optional extras to install and import-check.",
    )
    parser.add_argument(
        "--require-postgres-workflow-smoke",
        action="store_true",
        help="Fail unless the installed wheel runs durable agents and WorkflowGraph against ZHIVEX_TEST_POSTGRES_DSN.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dist_dir = Path(args.dist_dir)
    version = _package_version()
    wheel = _select_release_artifact(dist_dir, version=version, kind="wheel")
    sdist = None if args.skip_sdist else _select_release_artifact(dist_dir, version=version, kind="sdist")
    extras = [item.strip() for item in args.extras.split(",") if item.strip()]
    unknown = sorted(set(extras) - set(EXTRAS_IMPORTS))
    if unknown:
        raise ValueError(f"Unknown extras requested: {', '.join(unknown)}")
    if args.require_postgres_workflow_smoke and "postgres" not in extras:
        raise ValueError("The required Postgres workflow smoke needs the postgres extra.")
    if args.require_postgres_workflow_smoke and not os.getenv("ZHIVEX_TEST_POSTGRES_DSN"):
        raise RuntimeError(
            "The required Postgres workflow smoke needs ZHIVEX_TEST_POSTGRES_DSN."
        )

    env_hint = os.getenv("ZHIVEX_RELEASE_VERIFY_NETWORK")
    if env_hint:
        print(f"ZHIVEX_RELEASE_VERIFY_NETWORK={env_hint}")

    verify_wheel(
        wheel,
        extras=extras,
        expected_version=version,
        require_postgres_workflow_smoke=args.require_postgres_workflow_smoke,
    )
    if sdist is not None:
        verify_sdist(sdist, expected_version=version)
    print("Release artifacts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
