from __future__ import annotations

import hashlib
import sys
import tomllib
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import zhivex_ai
from zhivex_ai.api_stability import BETA_EXPORTS, STABLE_EXPORTS
from zhivex_ai.errors import ValidationError, WorkflowConflictError
from zhivex_ai.workflows import __all__ as WORKFLOW_EXPORTS


DOCUMENTED_STABLE_EXPORTS = {
    "AgentCancellationToken",
    "AgentCheckpointEvent",
    "AgentDelegationFinishEvent",
    "AgentDelegationStartEvent",
    "AgentErrorEvent",
    "AgentFinishEvent",
    "AgentGuardrailEvent",
    "AgentHandoffEvent",
    "AgentHandoffFailedEvent",
    "AgentHandoffRequestedEvent",
    "AgentHandoffResolvedEvent",
    "AgentLiveEvent",
    "AgentRunStartEvent",
    "AgentSkillArtifactCreatedEvent",
    "AgentSkillDependencyCheckEvent",
    "AgentSkillExecutionFinishEvent",
    "AgentSkillExecutionStartEvent",
    "AgentSkillResolvedEvent",
    "AgentSummaryUpdateEvent",
    "AgentTextDeltaEvent",
    "AgentToolCallEvent",
    "AgentToolResultEvent",
    "AnyToolDefinition",
    "AudioFrame",
    "HostedToolClass",
    "HostedToolDefinition",
    "LiveAgentStreamResult",
    "RealtimeAudioOutputEvent",
    "RealtimeConnectOptions",
    "RealtimeErrorEvent",
    "RealtimeEvent",
    "RealtimeGoAwayEvent",
    "RealtimeModel",
    "RealtimeResponseCompletedEvent",
    "RealtimeSession",
    "RealtimeSessionConfig",
    "RealtimeSessionEndedEvent",
    "RealtimeSessionResumptionEvent",
    "RealtimeSessionStartedEvent",
    "RealtimeTextDeltaEvent",
    "RealtimeTokenResult",
    "RealtimeToolCallEvent",
    "RealtimeToolResultEvent",
    "RealtimeTranscriptEvent",
    "SkillArtifact",
    "ToolChoiceName",
    "ToolGuardrailStage",
    "open_websocket_connection",
    "stream_live_agent",

    "AgentCapabilities",
    "AgentMemoryState",
    "AgentSupportTier",
    "CatalogProviderId",
    "InMemoryAgentRunStore",
    "ModelApiSurface",
    "ModelAvailability",
    "ModelCapabilities",
    "ModelCatalog",
    "ModelCatalogEntry",
    "ModelPricing",
    "ModelSupportEvidence",
    "RecommendedUse",
    "SQLiteAgentRunStore",
    "SummaryConfig",
    "create_in_memory_agent_memory_store",
    "create_in_memory_agent_run_store",
    "create_in_memory_checkpoint_store",
    "create_model_catalog",
    "create_sqlite_agent_memory_store",
    "create_sqlite_agent_run_store",
    "create_sqlite_checkpoint_store",

    "HTTPTransport",
    "aclose_default_clients",
    "AgentCheckpoint",
    "AgentTrace",
    "EmbedOutput",
    "EmbeddingContent",
    "EmbeddingModel",
    "FinishReason",
    "GenerateGroundedTextOutput",
    "GenerateObjectOutput",
    "GenerateTextOutput",
    "GroundedLanguageModel",
    "LanguageModel",
    "ModelMessage",
    "StreamEvent",
    "StreamObjectResult",
    "StreamTextResult",
    "TokenUsage",
    "ToolCall",
    "create_openai",
    "create_anthropic",
    "create_azure_openai",
    "create_deepseek",
    "create_gemini",
    "create_kimi",
    "create_meta",
    "create_qwen",
    "create_vertex",
    "create_vllm",
    "generate_text",
    "stream_text",
    "generate_object",
    "stream_object",
    "generate_grounded_text",
    "embed",
    "embed_many",
    "embed_content",
    "embed_content_many",
    "Agent",
    "AgentContext",
    "AgentHooks",
    "AgentHandoff",
    "AgentMiddleware",
    "AgentMiddlewareNext",
    "AgentObserver",
    "AgentRegistry",
    "AgentReplayEvent",
    "AgentReplayResult",
    "AgentRuntime",
    "AgentSession",
    "AgentChildRun",
    "AgentRunResult",
    "AgentRunRequest",
    "AgentEventDeliveryError",
    "AgentRunCancelled",
    "AgentRunSnapshot",
    "AgentRunState",
    "AgentRunStatus",
    "AgentRunStep",
    "AgentRunStore",
    "AgentRunTreeCancellationResult",
    "AgentStreamResult",
    "AgentSkillActivatedEvent",
    "AgentSkillSkippedEvent",
    "AgentToolApprovalEvent",
    "ApprovalDecision",
    "DynamicInstructions",
    "PendingApproval",
    "ToolApprovalRequest",
    "ToolDefinition",
    "ToolExecutionContext",
    "ToolExecutionError",
    "ToolExecutionOptions",
    "ToolExecutionResult",
    "ToolRegistry",
    "ToolSet",
    "handoff_to",
    "tool",
    "run_agent",
    "stream_agent",
    "resume_agent",
    "create_agent_session",
    "load_agent_session",
    "SkillDefinition",
    "SkillDependency",
    "SkillRegistry",
    "skill",
    "load_skill",
    "discover_skills",
    "set_agent_session_skills",
    "get_agent_session_skills",
    "clear_agent_session_skills",
    "create_postgres_agent_memory_store",
    "create_postgres_agent_run_store",
    "create_postgres_checkpoint_store",
    "PostgresAgentRunStore",
    "serialize_agent_run_state",
    "deserialize_agent_run_state",
    "agent_run_state_to_json",
    "agent_run_state_from_json",
    "cancel_agent_run",
    "cancel_agent_run_tree",
    "create_agent_run_snapshot",
    "replay_agent_run",
    "get_pending_agent_approvals",
    "resume_agent_run",
    "discover_mcp_tools",
    "mcp_stdio_server",
    "mcp_http_server",
    "create_mcp_tool_registry",
    "GatewayAttempt",
    "GatewayConfig",
    "GatewayError",
    "GatewayImageAttachment",
    "GatewayMessage",
    "GatewayModelTarget",
    "GatewayObjectResponse",
    "GatewayResponse",
    "create_gateway",
    "ProviderConnectionError",
    "ProviderHTTPError",
    "ProviderResponseError",
    "ZhivexAIError",
    "ToolExecutionOutcomeUnknown",
    "ConfigurationError",
    "ValidationError",
    "UnsupportedFeatureError",
    "HTTPResponse",
    "stream_sse",
    "to_sse_response",
    "to_sse_stream",
    "to_text_stream",
    "to_text_stream_response",
    "to_ui_message_stream_response",
}

WORKFLOW_STABLE_EXPORTS = {
    name
    for name in WORKFLOW_EXPORTS
    if name
    not in {
        "create_dbos_workflow_adapter",
        "create_prefect_workflow_adapter",
        "create_restate_workflow_adapter",
        "create_temporal_workflow_adapter",
    }
}
DOCUMENTED_STABLE_EXPORTS |= WORKFLOW_STABLE_EXPORTS | {"JsonValue"}

COMPATIBILITY_ROOT_EXPORTS_SHA256 = "d22ce6e95e67a809941a50000faa14b813251c96ede124d32b097364171c89b3"


class PublicContractTests(TestCase):
    def test_token_usage_breakdown_fields_are_additive(self) -> None:
        usage = zhivex_ai.TokenUsage(1, 2, 3)
        self.assertEqual((usage.input_tokens, usage.output_tokens, usage.total_tokens), (1, 2, 3))
        self.assertIsNone(usage.cached_input_tokens)
        self.assertIsNone(usage.cache_write_input_tokens)
        self.assertIsNone(usage.reasoning_tokens)

    def test_catalog_token_limits_and_cache_write_rate_are_optional(self) -> None:
        from dataclasses import fields

        price = zhivex_ai.ModelPricing("USD", "https://example.org/pricing", 1.0)
        entry = zhivex_ai.ModelCatalogEntry("custom", "v1", pricing=price)
        self.assertIsNone(entry.max_input_tokens)
        self.assertIsNone(price.cache_write_per_1m_tokens)
        self.assertIsNone(price.next_pricing)
        self.assertIsNone(price.per_minute)
        self.assertIsNone(price.per_image)
        self.assertIsNone(price.per_request)

        # Slotted dataclasses write positional pickle states. Restore the state
        # layout from before and after the optional cache-write rate was added.
        for record, new_fields in ((entry, 4), (entry, 1), (price, 5), (price, 4), (price, 3)):
            state = [getattr(record, field.name) for field in fields(record)]
            restored = type(record).__new__(type(record))
            restored.__setstate__(state[:-new_fields])
            self.assertEqual(restored, record)

        with self.assertRaises(ValidationError):
            zhivex_ai.ModelCatalogEntry("custom", "v1", max_output_tokens=True)
        with self.assertRaises(ValidationError):
            zhivex_ai.ModelCatalogEntry("custom", "v1", retirement_date="soon")
        with self.assertRaises(ValidationError):
            zhivex_ai.ModelCatalogEntry(
                "custom", "v1", context_window_tokens=10, max_input_tokens=11
            )
        with self.assertRaises(ValidationError):
            zhivex_ai.ModelPricing(
                "USD", "https://example.org/pricing", 1.0, cache_write_per_1m_tokens=-1
            )
        self.assertEqual(
            zhivex_ai.ModelPricing(
                "USD", "https://example.org/pricing", 1.0, cache_write_per_1m_tokens=2
            ).conservative_cost_per_1k_tokens(),
            0.002,
        )

    def test_gateway_stream_buffer_is_optional_and_defaults_to_full_replay(self) -> None:
        self.assertIsNone(zhivex_ai.GatewayConfig({}).stream_buffer_size)
        self.assertEqual(zhivex_ai.GatewayConfig({}, stream_buffer_size=32).stream_buffer_size, 32)

    def test_stream_metadata_is_additive_and_beta_helpers_stay_focused(self) -> None:
        from zhivex_ai.types import StreamTextDeltaEvent
        from zhivex_ai.experimental.gemini import GeminiVoicesClient

        first = StreamTextDeltaEvent("text-delta", "hello")
        second = StreamTextDeltaEvent(text_delta="world")
        self.assertEqual(first.text_delta, "hello")
        first.provider_metadata["agent"] = {"agent_name": "/root"}
        self.assertEqual(second.provider_metadata, {})
        self.assertIsNotNone(GeminiVoicesClient)
        self.assertNotIn("GeminiVoicesClient", zhivex_ai.__all__)
        self.assertNotIn("QwenRerankClient", zhivex_ai.__all__)

    def test_live_api_surface_is_additive_to_realtime(self) -> None:
        from typing import get_args

        self.assertIn("decisions", get_args(zhivex_ai.ModelApiSurface))
        self.assertIn("live", get_args(zhivex_ai.ModelApiSurface))
        self.assertIn("realtime", get_args(zhivex_ai.ModelApiSurface))


    def test_package_root_does_not_expand_without_an_explicit_contract_update(self) -> None:
        payload = "\n".join(sorted(zhivex_ai.__all__)).encode("utf-8")

        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            COMPATIBILITY_ROOT_EXPORTS_SHA256,
            "Keep new Beta and Experimental APIs in focused namespaces. If the root must change, "
            "review STABILITY.md, VERSIONING.md, CHANGELOG.md, the public stub, and this snapshot together.",
        )

    def test_meta_factory_is_stable_while_native_helpers_remain_lazy_beta_exports(self) -> None:
        meta_exports = {
            "create_meta",
            "meta_hosted_tool",
            "meta_tool_search_tool",
            "meta_web_search_tool",
        }
        sys.modules.pop("zhivex_ai.providers.meta", None)
        for name in meta_exports:
            zhivex_ai.__dict__.pop(name, None)

        self.assertTrue(meta_exports.issubset(zhivex_ai.__all__))
        self.assertIn("create_meta", STABLE_EXPORTS)
        self.assertTrue((meta_exports - {"create_meta"}).issubset(BETA_EXPORTS))
        self.assertNotIn("zhivex_ai.providers.meta", sys.modules)

        factory = zhivex_ai.create_meta

        self.assertIn("zhivex_ai.providers.meta", sys.modules)
        self.assertIs(factory, sys.modules["zhivex_ai.providers.meta"].create_meta)
        for name in meta_exports - {"create_meta"}:
            self.assertIs(getattr(zhivex_ai, name), getattr(sys.modules["zhivex_ai.providers.meta"], name))

    def test_example_fixture_types_keep_their_documented_stability(self) -> None:
        beta_fixture_types = {"GenerateResult", "ModelGenerateInput"}

        self.assertTrue((beta_fixture_types | {"JsonValue"}).issubset(zhivex_ai.__all__))
        self.assertTrue(beta_fixture_types.issubset(BETA_EXPORTS))
        self.assertIn("JsonValue", STABLE_EXPORTS)
        for name in beta_fixture_types | {"JsonValue"}:
            self.assertIsNotNone(getattr(zhivex_ai, name))

    def test_workflow_errors_are_typed_stable_top_level_exports(self) -> None:
        workflow_errors = {
            "WorkflowConflictError",
            "WorkflowDefinitionMismatchError",
            "WorkflowInterruptError",
            "WorkflowLeaseLostError",
            "WorkflowRunNotFoundError",
        }

        self.assertTrue(workflow_errors.issubset(zhivex_ai.__all__))
        self.assertTrue(workflow_errors.issubset(STABLE_EXPORTS))
        for name in workflow_errors:
            error_type = getattr(zhivex_ai, name)
            self.assertTrue(issubclass(error_type, ValidationError))
            self.assertIs(error_type, getattr(sys.modules["zhivex_ai.errors"], name))
        self.assertTrue(issubclass(zhivex_ai.WorkflowLeaseLostError, WorkflowConflictError))

    def test_stable_exports_are_available_from_top_level_package(self) -> None:
        exported = set(zhivex_ai.__all__)
        self.assertTrue(DOCUMENTED_STABLE_EXPORTS.issubset(exported))

    def test_stability_doc_lists_the_stable_exports(self) -> None:
        stability = (ROOT / "STABILITY.md").read_text("utf-8")
        for symbol in sorted(DOCUMENTED_STABLE_EXPORTS):
            self.assertIn(f"`{symbol}`", stability)

    def test_stable_manifest_matches_public_contract(self) -> None:
        self.assertEqual(DOCUMENTED_STABLE_EXPORTS, set(STABLE_EXPORTS))

    def test_core_docs_link_to_each_other(self) -> None:
        readme = (ROOT / "README.md").read_text("utf-8")
        stability = (ROOT / "STABILITY.md").read_text("utf-8")
        support = (ROOT / "SUPPORT.md").read_text("utf-8")
        versioning = (ROOT / "VERSIONING.md").read_text("utf-8")
        changelog = (ROOT / "CHANGELOG.md").read_text("utf-8")

        self.assertIn("[STABILITY.md](./STABILITY.md)", readme)
        self.assertIn("[VERSIONING.md](./VERSIONING.md)", readme)
        self.assertIn("[SUPPORT.md](./SUPPORT.md)", readme)
        self.assertIn("[CHANGELOG.md](./CHANGELOG.md)", readme)

        self.assertIn("[README.md](./README.md)", stability)
        self.assertIn("[VERSIONING.md](./VERSIONING.md)", stability)
        self.assertIn("[CHANGELOG.md](./CHANGELOG.md)", stability)

        self.assertIn("[README.md](./README.md)", support)
        self.assertIn("[STABILITY.md](./STABILITY.md)", support)
        self.assertIn("[VERSIONING.md](./VERSIONING.md)", support)
        self.assertIn("[CHANGELOG.md](./CHANGELOG.md)", support)

        self.assertIn("[README.md](./README.md)", versioning)
        self.assertIn("[STABILITY.md](./STABILITY.md)", versioning)
        self.assertIn("[CHANGELOG.md](./CHANGELOG.md)", versioning)

        self.assertIn("[README.md](./README.md)", changelog)
        self.assertIn("[STABILITY.md](./STABILITY.md)", changelog)
        self.assertIn("[VERSIONING.md](./VERSIONING.md)", changelog)

    def test_readme_keeps_realtime_marked_as_stable(self) -> None:
        readme = (ROOT / "README.md").read_text("utf-8")
        self.assertIn("Stable realtime/live voice sessions plus `stream_live_agent()`", readme)

    def test_live_namespace_has_stable_contract_and_preserves_aliases(self) -> None:
        from zhivex_ai import live
        from zhivex_ai.api_stability import STABLE_EXPORTS
        from zhivex_ai.experimental import realtime as legacy

        self.assertIn("stream_live_agent", live.__all__)
        for name in live.__all__:
            with self.subTest(name=name):
                self.assertIn(name, STABLE_EXPORTS)
                self.assertIs(getattr(live, name), getattr(zhivex_ai, name))
                self.assertIs(getattr(live, name), getattr(legacy, name))

    def test_beta_package_signal_is_consistent_in_metadata_and_docs(self) -> None:
        readme = (ROOT / "README.md").read_text("utf-8")
        pyproject = (ROOT / "pyproject.toml").read_text("utf-8")

        self.assertIn("beta package", readme)
        version = tomllib.loads(pyproject)["project"]["version"]
        self.assertIn(f"Version {version} ", readme)
        self.assertIn('Development Status :: 4 - Beta', pyproject)

    def test_readme_mentions_beta_packaged_skills_and_docx_extra(self) -> None:
        readme = (ROOT / "README.md").read_text("utf-8")
        pyproject = (ROOT / "pyproject.toml").read_text("utf-8")

        self.assertIn("beta skill-package layer", readme)
        self.assertIn('pip install "zhivex-ai-sdk[docx]"', readme)
        self.assertIn('zhivex-skills = "zhivex_ai.skill_cli:main"', pyproject)

    def test_stable_provider_factory_controls(self) -> None:
        import inspect

        for factory, name, default in (
            ("create_gemini", "store", False),
            ("create_anthropic", "prefix_mismatch_behavior", None),
        ):
            with self.subTest(factory=factory):
                self.assertIn(factory, STABLE_EXPORTS)
                parameter = inspect.signature(getattr(zhivex_ai, factory)).parameters[name]
                self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertIs(parameter.default, default)
                for doc in ("STABILITY.md", "VERSIONING.md"):
                    self.assertIn(name, (ROOT / doc).read_text("utf-8"))
