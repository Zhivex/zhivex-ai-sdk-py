from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
import pytest
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhivex_ai import (
    GatewayConfig,
    GatewayError,
    ValidationError,
    GatewayImageAttachment,
    GatewayMessage,
    GatewayModelTarget,
    ModelCatalog,
    ModelCatalogEntry,
    create_gateway,
    create_model_catalog,
)
from zhivex_ai.catalog import ModelPricing
from zhivex_ai.errors import ProviderHTTPError
from zhivex_ai.gateway import supports_vision_input
from zhivex_ai.messages import create_text_message
from zhivex_ai.providers.base import ProviderAdapter
from zhivex_ai.types import (
    GenerateResult,
    ModelCapabilities,
    ModelGenerateInput,
    StreamErrorEvent,
    StreamFinishEvent,
    StreamTextDeltaEvent,
    TokenUsage,
)


class FailingModel:
    provider = "openai"
    model_id = "bad"
    capabilities = ModelCapabilities(
        streaming=True,
        tools=True,
        structured_output=True,
        json_mode=True,
        tool_choice=True,
        parallel_tool_calls=False,
        vision=True,
        files=False,
        audio_input=False,
        audio_output=False,
        embeddings=False,
        reasoning=True,
        web_search=False,
    )

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        raise RuntimeError("503 upstream failed")

    async def stream(self, input: ModelGenerateInput):
        raise RuntimeError("not used")


class WorkingModel:
    provider = "anthropic"
    model_id = "good"
    capabilities = FailingModel.capabilities

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        return GenerateResult(
            messages=[create_text_message("assistant", "fallback ok")],
            text="fallback ok",
        )

    async def stream(self, input: ModelGenerateInput):
        raise RuntimeError("not used")


class RecordingModel(WorkingModel):
    def __init__(self) -> None:
        self.generate_calls = 0

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        self.generate_calls += 1
        return await super().generate(input)


class RefusalModel(WorkingModel):
    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        return GenerateResult(
            messages=[create_text_message("assistant", "I cannot help with that.")],
            text="I cannot help with that.",
            finish_reason="refusal",
            provider_finish_reason="refusal",
        )


class NoVisionModel(WorkingModel):
    capabilities = ModelCapabilities(
        streaming=True,
        tools=True,
        structured_output=True,
        json_mode=True,
        tool_choice=True,
        parallel_tool_calls=False,
        vision=False,
        files=False,
        audio_input=False,
        audio_output=False,
        embeddings=False,
        reasoning=True,
        web_search=False,
    )


class TimeoutModel(WorkingModel):
    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        raise asyncio.TimeoutError()


class RateLimitedModel(WorkingModel):
    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        raise ProviderHTTPError("OpenAI request failed with status 429.", 429)


class NonRetryableHTTPModel(WorkingModel):
    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        raise ProviderHTTPError(
            "OpenAI request failed with status 503.", 503, retryable=False
        )


class SecretHTTPModel(WorkingModel):
    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        raise ProviderHTTPError(
            "OpenAI request failed with status 400.",
            400,
            response_body='{"api_key":"sk-live-secret","message":"Bad schema"}',
        )


class SensitiveErrorModel(WorkingModel):
    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        raise RuntimeError("prompt=do not log this prompt token=super-secret-value")


class StreamingModel(WorkingModel):
    async def stream(self, input: ModelGenerateInput):
        async def generator():
            yield StreamTextDeltaEvent(text_delta='{"status":"ok"}')
            yield StreamFinishEvent(
                finish_reason="stop",
                usage=TokenUsage(input_tokens=2, output_tokens=2, total_tokens=4),
            )

        return generator()


class ObjectModel(WorkingModel):
    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        return GenerateResult(
            messages=[create_text_message("assistant", '{"status":"ok"}')],
            text='{"status":"ok"}',
        )


class Payload(BaseModel):
    status: str


class GatewayTests(IsolatedAsyncioTestCase):
    def test_deepseek_gateway_vision_follows_adapter_models(self) -> None:
        self.assertTrue(supports_vision_input("deepseek", "deepseek-v4-flash"))
        self.assertFalse(supports_vision_input("deepseek", "deepseek-v4-pro"))

    async def test_gateway_falls_back_to_second_provider(self) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: FailingModel(),
                    ),
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                latency_bias_ms={"anthropic": 1000},
            )
        )
        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="claude-3-5-sonnet")
            ],
        )
        self.assertEqual(result.text, "fallback ok")
        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(len(result.attempts), 2)

    async def test_gateway_keeps_primary_first_even_if_fallback_scores_higher(
        self,
    ) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                latency_bias_ms={"openai": 5000},
            )
        )
        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="claude-3-5-sonnet")
            ],
            routing_mode="quality",
            task_intent="reasoning",
        )
        self.assertEqual(result.provider_used, "openai")
        self.assertEqual(result.attempts[0].provider, "openai")
        self.assertEqual(result.route_decision.ordered_targets[0].provider, "openai")

    async def test_gateway_falls_back_when_primary_returns_refusal_if_enabled(
        self,
    ) -> None:
        attempt_events: list[dict[str, object]] = []
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: RefusalModel(),
                    ),
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                fallback_on_refusal=True,
                on_attempt=lambda payload: attempt_events.append(payload),
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="anthropic", model_id="claude-fable-5"),
            fallbacks=[GatewayModelTarget(provider="openai", model_id="gpt-5.4-mini")],
        )

        self.assertEqual(result.text, "fallback ok")
        self.assertEqual(result.provider_used, "openai")
        self.assertFalse(result.attempts[0].ok)
        self.assertIn("refusal", result.attempts[0].error_message or "")
        self.assertEqual([event["ok"] for event in attempt_events], [False, True])
        self.assertEqual(attempt_events[0]["errorType"], "refusal")
        self.assertEqual(attempt_events[0]["reason"], "provider_refusal")

    async def test_gateway_returns_refusal_by_default_without_trying_fallbacks(
        self,
    ) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: RefusalModel(),
                    ),
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="anthropic", model_id="claude-fable-5"),
            fallbacks=[GatewayModelTarget(provider="openai", model_id="gpt-5.4-mini")],
        )

        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(result.finish_reason, "refusal")
        self.assertEqual(result.provider_finish_reason, "refusal")
        self.assertFalse(result.attempts[0].ok)
        self.assertEqual(result.attempts[0].error_type, "refusal")
        self.assertEqual(len(result.attempts), 1)

    async def test_gateway_can_disable_fallback_on_refusal(self) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: RefusalModel(),
                    ),
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                fallback_on_refusal=False,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="anthropic", model_id="claude-fable-5"),
            fallbacks=[GatewayModelTarget(provider="openai", model_id="gpt-5.4-mini")],
        )

        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(result.finish_reason, "refusal")
        self.assertFalse(result.attempts[0].ok)
        self.assertEqual(result.attempts[0].error_type, "refusal")

    async def test_gateway_on_attempt_emits_structured_attempt_payloads(self) -> None:
        attempt_events: list[dict[str, object]] = []

        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: FailingModel(),
                    ),
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                on_attempt=lambda payload: attempt_events.append(payload),
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="claude-3-5-sonnet")
            ],
        )

        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(len(attempt_events), 2)
        self.assertEqual(
            [event["provider"] for event in attempt_events], ["openai", "anthropic"]
        )
        self.assertEqual([event["ok"] for event in attempt_events], [False, True])
        self.assertEqual(
            [event["attemptId"] for event in attempt_events], ["0:0", "1:0"]
        )
        self.assertEqual([event["targetRank"] for event in attempt_events], [0, 1])
        self.assertEqual([event["retry"] for event in attempt_events], [0, 0])
        self.assertTrue(all(event["phase"] == "finished" for event in attempt_events))
        self.assertTrue(all(event["terminal"] is True for event in attempt_events))
        self.assertTrue(all(int(event["latencyMs"]) >= 1 for event in attempt_events))
        self.assertEqual(attempt_events[0]["errorType"], "provider_error")
        self.assertIsNone(attempt_events[1]["errorType"])

    async def test_gateway_on_attempt_reports_non_zero_terminal_success_latency_with_controlled_clock(
        self,
    ) -> None:
        attempt_events: list[dict[str, object]] = []
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                on_attempt=lambda payload: attempt_events.append(payload),
            )
        )

        with patch(
            "zhivex_ai.gateway.time.monotonic_ns",
            side_effect=[1_000_000_000, 1_000_000_001],
        ):
            result = await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            )

        self.assertEqual(len(attempt_events), 1)
        self.assertEqual(attempt_events[0]["latencyMs"], 1)
        self.assertEqual(result.attempts[0].latency_ms, 1)

    async def test_gateway_on_attempt_supports_async_observers(self) -> None:
        attempt_events: list[dict[str, object]] = []

        async def observe(payload: dict[str, object]) -> None:
            attempt_events.append(payload)

        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                on_attempt=observe,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
        )

        self.assertEqual(result.text, "fallback ok")
        self.assertEqual(len(attempt_events), 1)
        self.assertEqual(attempt_events[0]["ok"], True)

    async def test_gateway_observer_failures_do_not_change_provider_outcomes(
        self,
    ) -> None:
        def failing_sync_observer(payload: dict[str, object]) -> None:
            raise RuntimeError("sync telemetry unavailable")

        async def failing_async_observer(payload: dict[str, object]) -> None:
            raise RuntimeError("async telemetry unavailable")

        for observer in (failing_sync_observer, failing_async_observer):
            with self.subTest(observer=observer.__name__):
                gateway = create_gateway(
                    GatewayConfig(
                        adapters={
                            "openai": ProviderAdapter(
                                name="openai",
                                language_model_factory=lambda model_id: WorkingModel(),
                            ),
                        },
                        max_retries=0,
                        on_attempt=observer,
                    )
                )

                result = await gateway.generate(
                    messages=[GatewayMessage(role="user", content="hello")],
                    primary=GatewayModelTarget(
                        provider="openai", model_id="gpt-4o-mini"
                    ),
                )

                self.assertEqual(result.text, "fallback ok")
                self.assertEqual(len(result.attempts), 1)
                self.assertTrue(result.attempts[0].ok)

    async def test_gateway_redacts_provider_http_error_body_in_attempts(self) -> None:
        attempt_events: list[dict[str, object]] = []

        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: SecretHTTPModel(),
                    ),
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                on_attempt=lambda payload: attempt_events.append(payload),
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="claude-3-5-sonnet")
            ],
        )

        failed_message = result.attempts[0].error_message or ""
        callback_message = str(attempt_events[0]["errorMessage"])
        self.assertEqual(result.provider_used, "anthropic")
        self.assertNotIn("sk-live-secret", failed_message)
        self.assertNotIn("sk-live-secret", callback_message)
        self.assertIn("[redacted]", failed_message)
        self.assertIn("Bad schema", failed_message)
        self.assertIn("400", failed_message)
        self.assertEqual(attempt_events[0]["errorType"], "provider_http_error")

    async def test_gateway_sanitizes_generic_provider_errors_in_terminal_events(
        self,
    ) -> None:
        attempt_events: list[dict[str, object]] = []
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: SensitiveErrorModel(),
                    ),
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                on_attempt=lambda payload: attempt_events.append(payload),
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="do not log this prompt")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="claude-3-5-sonnet")
            ],
        )

        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(attempt_events[0]["errorType"], "provider_error")
        self.assertNotIn("do not log this prompt", str(attempt_events[0]))
        self.assertNotIn("super-secret-value", str(attempt_events[0]))

    async def test_gateway_on_attempt_emits_skipped_targets(self) -> None:
        attempt_events: list[dict[str, object]] = []

        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
                on_attempt=lambda payload: attempt_events.append(payload),
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="claude-3-5-sonnet")
            ],
        )

        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(attempt_events[0]["provider"], "openai")
        self.assertEqual(attempt_events[0]["ok"], False)
        self.assertEqual(attempt_events[0]["targetRank"], 0)
        self.assertIn("No adapter registered", str(attempt_events[0]["errorMessage"]))

    async def test_gateway_fail_closes_unknown_cost_under_budget_and_falls_back(
        self,
    ) -> None:
        attempt_events: list[dict[str, object]] = []
        primary_model = RecordingModel()
        fallback_model = RecordingModel()
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: primary_model,
                    ),
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: fallback_model,
                    ),
                },
                max_retries=0,
                on_attempt=lambda payload: attempt_events.append(payload),
                model_costs_per_1k_tokens={"anthropic": {"priced-fallback": 0.5}},
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="do not log this prompt")],
            primary=GatewayModelTarget(provider="openai", model_id="unknown-price"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="priced-fallback")
            ],
            max_cost_per_1k_tokens=1,
        )

        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(primary_model.generate_calls, 0)
        self.assertEqual(fallback_model.generate_calls, 1)
        self.assertEqual(result.attempts[0].reason, "cost_unknown")
        self.assertEqual(attempt_events[0]["provider"], "openai")
        self.assertEqual(attempt_events[0]["modelId"], "unknown-price")
        self.assertEqual(attempt_events[0]["reason"], "cost_unknown")
        self.assertNotIn("do not log this prompt", str(attempt_events[0]))

    async def test_gateway_allows_unknown_cost_without_budget(self) -> None:
        model = RecordingModel()
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai", language_model_factory=lambda model_id: model
                    )
                },
                max_retries=0,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="unknown-price"),
        )

        self.assertEqual(result.provider_used, "openai")
        self.assertEqual(model.generate_calls, 1)

    async def test_gateway_treats_invalid_model_cost_as_unknown_before_resolving_adapter(
        self,
    ) -> None:
        factory_calls = 0

        def create_model(model_id: str) -> RecordingModel:
            nonlocal factory_calls
            factory_calls += 1
            return RecordingModel()

        for model_id, model_cost in (
            ("negative-price", -1.0),
            ("non-finite-price", float("nan")),
        ):
            with self.subTest(model_id=model_id):
                attempt_events: list[dict[str, object]] = []
                gateway = create_gateway(
                    GatewayConfig(
                        adapters={
                            "openai": ProviderAdapter(
                                name="openai", language_model_factory=create_model
                            )
                        },
                        max_retries=0,
                        on_attempt=lambda payload: attempt_events.append(payload),
                        model_costs_per_1k_tokens={"openai": {model_id: model_cost}},
                    )
                )

                with self.assertRaises(GatewayError):
                    await gateway.generate(
                        messages=[GatewayMessage(role="user", content="hello")],
                        primary=GatewayModelTarget(
                            provider="openai", model_id=model_id
                        ),
                        required_capabilities={"structured_output": True},
                        max_cost_per_1k_tokens=1,
                    )

                self.assertEqual(factory_calls, 0)
                self.assertEqual(attempt_events[0]["reason"], "cost_unknown")

    async def test_gateway_accepts_cost_less_than_or_equal_to_budget(self) -> None:
        for model_id, model_cost in (("under-budget", 0.5), ("at-budget", 1.0)):
            with self.subTest(model_id=model_id):
                model = RecordingModel()
                gateway = create_gateway(
                    GatewayConfig(
                        adapters={
                            "openai": ProviderAdapter(
                                name="openai", language_model_factory=lambda _: model
                            )
                        },
                        max_retries=0,
                        model_costs_per_1k_tokens={"openai": {model_id: model_cost}},
                    )
                )

                result = await gateway.generate(
                    messages=[GatewayMessage(role="user", content="hello")],
                    primary=GatewayModelTarget(provider="openai", model_id=model_id),
                    max_cost_per_1k_tokens=1,
                )

                self.assertEqual(result.provider_used, "openai")
                self.assertEqual(model.generate_calls, 1)

    async def test_gateway_skips_cost_above_budget_with_typed_reason(self) -> None:
        primary_model = RecordingModel()
        fallback_model = RecordingModel()
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: primary_model,
                    ),
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: fallback_model,
                    ),
                },
                provider_costs_per_1k_tokens={"openai": 0.1},
                max_retries=0,
                model_costs_per_1k_tokens={
                    "openai": {"over-budget": 1.01},
                    "anthropic": {"priced-fallback": 0.5},
                },
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="over-budget"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="priced-fallback")
            ],
            max_cost_per_1k_tokens=1,
        )

        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(primary_model.generate_calls, 0)
        self.assertEqual(fallback_model.generate_calls, 1)
        self.assertEqual(result.attempts[0].reason, "cost_exceeds_budget")

    async def test_gateway_uses_model_costs_to_rank_fallbacks(self) -> None:
        cheap_model = RecordingModel()
        expensive_model = RecordingModel()
        models = {
            "primary-fails": FailingModel(),
            "expensive-fallback": expensive_model,
            "cheap-fallback": cheap_model,
        }
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: models[model_id],
                    )
                },
                max_retries=0,
                model_costs_per_1k_tokens={
                    "openai": {
                        "primary-fails": 0.5,
                        "expensive-fallback": 2,
                        "cheap-fallback": 0.5,
                    }
                },
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="primary-fails"),
            fallbacks=[
                GatewayModelTarget(provider="openai", model_id="expensive-fallback"),
                GatewayModelTarget(provider="openai", model_id="cheap-fallback"),
            ],
            routing_mode="quality",
        )

        self.assertEqual(result.model_used, "cheap-fallback")
        self.assertEqual(cheap_model.generate_calls, 1)
        self.assertEqual(expensive_model.generate_calls, 0)

    async def test_gateway_catalog_changes_routing_without_model_name_heuristics(
        self,
    ) -> None:
        async def run_with(catalog: ModelCatalog | None):
            deceptive = RecordingModel()
            explicit_speed = RecordingModel()
            models = {
                "primary-fails": FailingModel(),
                "ultra-pro-flash-lite": deceptive,
                "plain-model": explicit_speed,
            }
            gateway = create_gateway(
                GatewayConfig(
                    adapters={
                        "openai": ProviderAdapter(
                            name="openai",
                            language_model_factory=lambda model_id: models[model_id],
                        )
                    },
                    model_catalog=catalog,
                    max_retries=0,
                )
            )
            return await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="openai", model_id="primary-fails"),
                fallbacks=[
                    GatewayModelTarget(
                        provider="openai", model_id="ultra-pro-flash-lite"
                    ),
                    GatewayModelTarget(provider="openai", model_id="plain-model"),
                ],
                routing_mode="speed",
            )

        legacy = await run_with(None)
        self.assertEqual(legacy.model_used, "ultra-pro-flash-lite")

        catalog = create_model_catalog(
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
        )
        catalog_driven = await run_with(catalog)

        self.assertEqual(catalog_driven.model_used, "plain-model")
        self.assertEqual(
            [
                target.model_id
                for target in catalog_driven.route_decision.ordered_targets
            ],
            ["primary-fails", "plain-model", "ultra-pro-flash-lite"],
        )
        evidence = catalog_driven.route_decision.target_evidence[1]
        self.assertEqual(evidence.canonical_model_id, "canonical-speed-model")
        self.assertEqual(evidence.scoring_source, "model_catalog")
        self.assertEqual(evidence.recommended_for, ("speed",))
        self.assertEqual(evidence.capabilities, {})
        self.assertEqual(evidence.availability, "preview")
        self.assertEqual(evidence.cost_per_1k_tokens, 0.25)
        self.assertEqual(evidence.cost_source, "model_catalog")
        self.assertIn(
            "Catalog metadata used for 3 target(s)",
            catalog_driven.route_decision.reason,
        )

    async def test_gateway_catalog_capabilities_fail_closed_when_required_metadata_is_missing(
        self,
    ) -> None:
        missing_capability_model = RecordingModel()
        explicit_capability_model = RecordingModel()
        models = {
            "looks-capable-pro": missing_capability_model,
            "explicit-capabilities": explicit_capability_model,
        }
        catalog = create_model_catalog(
            [
                ModelCatalogEntry(
                    provider="openai",
                    model_id="looks-capable-pro",
                    recommended_for=["chat", "tools"],
                ),
                ModelCatalogEntry(
                    provider="openai",
                    model_id="explicit-capabilities",
                    recommended_for=["chat"],
                    capabilities=FailingModel.capabilities,
                ),
            ]
        )
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: models[model_id],
                    )
                },
                model_catalog=catalog,
                max_retries=0,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="looks-capable-pro"),
            fallbacks=[
                GatewayModelTarget(provider="openai", model_id="explicit-capabilities")
            ],
            required_capabilities={"structuredOutput": True},
            routing_mode="quality",
        )

        self.assertEqual(result.model_used, "explicit-capabilities")
        self.assertEqual(missing_capability_model.generate_calls, 0)
        self.assertEqual(explicit_capability_model.generate_calls, 1)
        self.assertEqual(result.attempts[0].reason, "capability_mismatch")
        self.assertEqual(
            result.route_decision.required_capabilities, ("structuredOutput",)
        )
        self.assertNotIn(
            "structured_output", result.route_decision.target_evidence[0].capabilities
        )
        self.assertTrue(
            result.route_decision.target_evidence[1].capabilities["structured_output"]
        )

    @patch("zhivex_ai.catalog.date")
    async def test_gateway_uses_source_backed_catalog_pricing_and_exposes_provenance(
        self, mock_date,
    ) -> None:
        from datetime import date
        mock_date.today.return_value = date(2026, 8, 15)
        mock_date.fromisoformat.side_effect = date.fromisoformat
        model = RecordingModel()
        catalog = create_model_catalog(
            [
                ModelCatalogEntry(
                    provider="openai",
                    model_id="priced-model",
                    recommended_for=("chat",),
                    pricing=ModelPricing(
                        currency="USD",
                        source_url="https://example.test/pricing",
                        input_per_1m_tokens=5,
                        output_per_1m_tokens=30,
                        effective_from="2026-08-01",
                        effective_until="2026-08-31",
                    ),
                )
            ]
        )
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai", language_model_factory=lambda _: model
                    )
                },
                model_catalog=catalog,
                max_retries=0,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="priced-model"),
            max_cost_per_1k_tokens=0.03,
        )

        evidence = result.route_decision.target_evidence[0]
        self.assertEqual(evidence.cost_per_1k_tokens, 0.03)
        self.assertEqual(evidence.cost_source, "model_catalog")
        self.assertEqual(evidence.pricing_currency, "USD")
        self.assertEqual(evidence.pricing_source_url, "https://example.test/pricing")
        self.assertEqual(evidence.pricing_effective_until, "2026-08-31")

    @patch("zhivex_ai.catalog.date")
    async def test_flash_rollover_updates_cost_and_evidence_without_restarting(self, mock_date):
        from datetime import date
        from zhivex_ai import default_model_catalog

        mock_date.fromisoformat.side_effect = date.fromisoformat
        model = RecordingModel()
        gateway = create_gateway(GatewayConfig(
            adapters={"gemini": ProviderAdapter(name="gemini", language_model_factory=lambda _: model)},
            model_catalog=default_model_catalog, max_retries=0,
        ))
        for day, cost, start, end in (
            (date(2026, 12, 31), 0.00375, "2026-09-02", "2026-12-31"),
            (date(2027, 1, 1), 0.00750, "2027-01-01", None),
        ):
            mock_date.today.return_value = day
            result = await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="gemini", model_id="gemini-3.8-flash"),
                max_cost_per_1k_tokens=cost,
            )
            evidence = result.route_decision.target_evidence[0]
            self.assertEqual(evidence.cost_per_1k_tokens, cost)
            self.assertEqual(evidence.pricing_effective_from, start)
            self.assertEqual(evidence.pricing_effective_until, end)
            self.assertTrue(evidence.pricing_source_url.endswith("#gemini-3.8-flash"))
        with self.assertRaises(GatewayError):
            await gateway.generate(
                messages=[GatewayMessage(role="user", content="over budget")],
                primary=GatewayModelTarget(provider="gemini", model_id="gemini-3.8-flash"),
                max_cost_per_1k_tokens=0.00375,
            )
        self.assertEqual(model.generate_calls, 2)

    async def test_gateway_treats_expired_catalog_pricing_as_unknown(self) -> None:
        model = RecordingModel()
        catalog = create_model_catalog(
            [
                ModelCatalogEntry(
                    provider="openai",
                    model_id="expired-price",
                    pricing=ModelPricing(
                        currency="USD",
                        source_url="https://example.test/pricing",
                        input_per_1m_tokens=1,
                        output_per_1m_tokens=2,
                        effective_until="2000-01-01",
                    ),
                )
            ]
        )
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai", language_model_factory=lambda _: model
                    )
                },
                model_catalog=catalog,
                max_retries=0,
            )
        )

        with self.assertRaises(GatewayError):
            await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="openai", model_id="expired-price"),
                max_cost_per_1k_tokens=1,
            )

        self.assertEqual(model.generate_calls, 0)

    async def test_gateway_skips_retired_and_non_language_catalog_targets(self) -> None:
        retired = RecordingModel()
        image = RecordingModel()
        current = RecordingModel()
        models = {"retired": retired, "image": image, "current": current}
        catalog = create_model_catalog(
            [
                ModelCatalogEntry(
                    provider="openai",
                    model_id="retired",
                    availability="retired",
                    replacement_model_id="current",
                ),
                ModelCatalogEntry(
                    provider="openai", model_id="image", api_surface="image"
                ),
                ModelCatalogEntry(provider="openai", model_id="current"),
            ]
        )
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: models[model_id],
                    )
                },
                model_catalog=catalog,
                max_retries=0,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="retired"),
            fallbacks=[
                GatewayModelTarget(provider="openai", model_id="image"),
                GatewayModelTarget(provider="openai", model_id="current"),
            ],
        )

        self.assertEqual(result.model_used, "current")
        self.assertEqual(
            [attempt.reason for attempt in result.attempts[:2]],
            ["model_unavailable", "unsupported_api_surface"],
        )
        self.assertEqual(retired.generate_calls, 0)
        self.assertEqual(image.generate_calls, 0)
        self.assertEqual(current.generate_calls, 1)

    async def test_gateway_model_cost_precedes_provider_default(self) -> None:
        model = RecordingModel()
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai", language_model_factory=lambda model_id: model
                    )
                },
                provider_costs_per_1k_tokens={"openai": 10},
                max_retries=0,
                model_costs_per_1k_tokens={"openai": {"cheap-model": 0.5}},
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="cheap-model"),
            max_cost_per_1k_tokens=1,
        )

        self.assertEqual(result.provider_used, "openai")
        self.assertEqual(model.generate_calls, 1)

    async def test_gateway_catalog_model_cost_precedes_provider_default_and_resolves_alias(
        self,
    ) -> None:
        model = RecordingModel()
        catalog = create_model_catalog(
            [
                ModelCatalogEntry(
                    provider="openai",
                    model_id="canonical-model",
                    aliases=["model-alias"],
                    cost_per_1k_tokens=0.5,
                )
            ]
        )
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai", language_model_factory=lambda model_id: model
                    )
                },
                model_catalog=catalog,
                provider_costs_per_1k_tokens={"openai": 10},
                max_retries=0,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="model-alias"),
            max_cost_per_1k_tokens=1,
        )

        self.assertEqual(result.provider_used, "openai")
        self.assertEqual(model.generate_calls, 1)

    async def test_gateway_provider_cost_fallback_remains_compatible(self) -> None:
        model = RecordingModel()
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai", language_model_factory=lambda model_id: model
                    )
                },
                provider_costs_per_1k_tokens={"openai": 0.5},
                max_retries=0,
            )
        )

        result = await gateway.generate(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(
                provider="openai", model_id="legacy-provider-price"
            ),
            max_cost_per_1k_tokens=1,
        )

        self.assertEqual(result.provider_used, "openai")
        self.assertEqual(model.generate_calls, 1)

    async def test_gateway_can_fail_fast_when_adapter_is_missing(self) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                fail_on_missing_adapter=True,
            )
        )

        with self.assertRaises(GatewayError) as context:
            await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
                fallbacks=[
                    GatewayModelTarget(
                        provider="anthropic", model_id="claude-3-5-sonnet"
                    )
                ],
            )

        self.assertFalse(context.exception.retryable)
        self.assertIn(
            'No adapter registered for provider "openai"', str(context.exception)
        )

    async def test_gateway_skips_non_vision_targets_instead_of_dropping_images(
        self,
    ) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: NoVisionModel(),
                    ),
                    "anthropic": ProviderAdapter(
                        name="anthropic",
                        language_model_factory=lambda model_id: WorkingModel(),
                    ),
                },
                max_retries=0,
            )
        )
        result = await gateway.generate(
            messages=[
                GatewayMessage(
                    role="user",
                    content="describe this",
                    images=[
                        GatewayImageAttachment(
                            data_url="data:image/png;base64,aaaa", mime_type="image/png"
                        )
                    ],
                )
            ],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            fallbacks=[
                GatewayModelTarget(provider="anthropic", model_id="claude-3-5-sonnet")
            ],
        )
        self.assertEqual(result.provider_used, "anthropic")
        self.assertEqual(result.attempts[0].provider, "openai")
        self.assertIn(
            "does not support vision input", result.attempts[0].error_message or ""
        )

    async def test_gateway_timeout_error_has_clear_message_and_retryable_flag(
        self,
    ) -> None:
        attempt_events: list[dict[str, object]] = []
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: TimeoutModel(),
                    ),
                },
                max_retries=0,
                attempt_timeout_ms=3210,
                on_attempt=lambda payload: attempt_events.append(payload),
            )
        )
        with self.assertRaises(GatewayError) as context:
            await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            )
        self.assertTrue(context.exception.retryable)
        self.assertIn(
            'timed out for "openai/gpt-4o-mini" after 3210 ms', str(context.exception)
        )
        self.assertEqual(len(attempt_events), 1)
        self.assertEqual(attempt_events[0]["ok"], False)
        self.assertEqual(attempt_events[0]["errorType"], "timeout")
        self.assertEqual(attempt_events[0]["attemptId"], "0:0")

    async def test_gateway_retry_events_keep_deterministic_indexes_and_cardinality(
        self,
    ) -> None:
        attempt_events: list[dict[str, object]] = []
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: FailingModel(),
                    ),
                },
                max_retries=1,
                retry_backoff_ms=0,
                on_attempt=lambda payload: attempt_events.append(payload),
            )
        )

        with self.assertRaises(GatewayError):
            await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            )

        self.assertEqual(len(attempt_events), 2)
        self.assertEqual(
            [event["attemptId"] for event in attempt_events], ["0:0", "0:1"]
        )
        self.assertEqual([event["retry"] for event in attempt_events], [0, 1])
        self.assertEqual([event["targetRank"] for event in attempt_events], [0, 0])
        self.assertTrue(all(event["ok"] is False for event in attempt_events))
        self.assertTrue(all(event["phase"] == "finished" for event in attempt_events))

    async def test_gateway_provider_http_error_preserves_retryable_status(self) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: RateLimitedModel(),
                    ),
                },
                max_retries=0,
            )
        )
        with self.assertRaises(GatewayError) as context:
            await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            )
        self.assertTrue(context.exception.retryable)
        self.assertIn("429", str(context.exception))

    async def test_gateway_respects_explicit_non_retryable_http_error(self) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: NonRetryableHTTPModel(),
                    ),
                },
                max_retries=0,
            )
        )
        with self.assertRaises(GatewayError) as context:
            await gateway.generate(
                messages=[GatewayMessage(role="user", content="hello")],
                primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
            )
        self.assertFalse(context.exception.retryable)
        self.assertIn("503", str(context.exception))

    async def test_gateway_stream_text_collects_result(self) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: StreamingModel(),
                    ),
                },
                max_retries=0,
            )
        )
        result = gateway.stream_text(
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
        )
        final = await result.collect()
        self.assertEqual(final.text, '{"status":"ok"}')
        self.assertEqual(final.provider_used, "openai")

    async def test_gateway_generate_object_enriches_gateway_metadata(self) -> None:
        gateway = create_gateway(
            GatewayConfig(
                adapters={
                    "openai": ProviderAdapter(
                        name="openai",
                        language_model_factory=lambda model_id: ObjectModel(),
                    ),
                },
                max_retries=0,
            )
        )
        result = await gateway.generate_object(
            schema=Payload,
            messages=[GatewayMessage(role="user", content="hello")],
            primary=GatewayModelTarget(provider="openai", model_id="gpt-4o-mini"),
        )
        self.assertEqual(result.object.status, "ok")
        self.assertEqual(result.provider_used, "openai")



class ScriptedStreamModel(WorkingModel):
    def __init__(self, *script):
        self.script = script
        self.calls = 0
        self.started = asyncio.Event()
        self.closed = asyncio.Event()

    async def stream(self, input):
        self.calls += 1

        async def events():
            self.started.set()
            try:
                for item in self.script:
                    if isinstance(item, asyncio.Event):
                        await item.wait()
                    elif isinstance(item, Exception):
                        raise item
                    else:
                        yield item
            finally:
                self.closed.set()

        return events()


def routed_test_stream(kind, primary_model, fallback_model, attempts, **config):
    config.setdefault("on_attempt", attempts.append)
    gateway = create_gateway(GatewayConfig(
        adapters={
            "openai": ProviderAdapter(name="openai", language_model_factory=lambda _: primary_model),
            "anthropic": ProviderAdapter(name="anthropic", language_model_factory=lambda _: fallback_model),
        },
        **config,
    ))
    route = dict(
        messages=[GatewayMessage(role="user", content="hello")],
        primary=GatewayModelTarget(provider="openai", model_id="primary"),
        fallbacks=[GatewayModelTarget(provider="anthropic", model_id="fallback")],
    )
    if kind == "object":
        return gateway.stream_object(schema=Payload, **route)
    return gateway.stream_text(**route)


@pytest.mark.parametrize("kind", ["text", "object"])
@pytest.mark.parametrize("failure", ["exception", "error_event", "timeout"])
async def test_gateway_stream_fails_over_before_output_and_replays_winning_stream(kind, failure):
    error = ProviderHTTPError("Unavailable", 503)
    startup = {"exception": error, "error_event": StreamErrorEvent(error=error), "timeout": asyncio.Event()}
    primary = ScriptedStreamModel(startup[failure])
    release = asyncio.Event()
    first = StreamTextDeltaEvent(text_delta='{"status":"ok"}')
    fallback = ScriptedStreamModel(first, release, StreamFinishEvent(finish_reason="stop"))
    attempts = []
    stream = routed_test_stream(kind, primary, fallback, attempts, max_retries=0, attempt_timeouts_ms={"openai": 20})
    first_reader = stream.event_stream()
    assert await asyncio.wait_for(anext(first_reader), 1) == first
    assert primary.closed.is_set()
    assert [attempt["ok"] for attempt in attempts] == [False]
    assert attempts[0]["errorType"] == ("timeout" if failure == "timeout" else "provider_http_error")
    assert await anext(stream.text_stream()) == first.text_delta
    release.set()
    result = await stream.collect()
    assert result.text == first.text_delta
    assert result.provider_used == "anthropic"
    assert result.finish_reason == "stop"
    assert result.attempts[1].ok
    assert [attempt["ok"] for attempt in attempts] == [False, True]
    assert [event async for event in stream.event_stream()] == [first, *[event async for event in first_reader]]
    assert [chunk async for chunk in stream.text_stream()] == [first.text_delta]
    if kind == "object":
        assert result.object.status == "ok"
        assert [partial async for partial in stream.partial_object_stream()] == [{"status": "ok"}]
    assert fallback.calls == 1
    assert fallback.closed.is_set()


@pytest.mark.parametrize("kind", ["text", "object"])
async def test_gateway_stream_failure_after_output_keeps_original_error_and_provider(kind):
    error = ProviderHTTPError("Unavailable", 503)
    release = asyncio.Event()
    first = StreamTextDeltaEvent(text_delta='{"status":"partial"}')
    primary = ScriptedStreamModel(first, release, error)
    fallback = ScriptedStreamModel(StreamTextDeltaEvent(text_delta="unreachable"))
    attempts = []
    stream = routed_test_stream(kind, primary, fallback, attempts, max_retries=1)
    async with stream:
        reader = stream.text_stream()
        assert await anext(reader) == first.text_delta
        assert attempts == []
        release.set()
        with pytest.raises(ProviderHTTPError) as failure:
            await stream.collect()
        assert failure.value is error
        with pytest.raises(ProviderHTTPError):
            await anext(reader)
        if kind == "object":
            partials = stream.partial_object_stream()
            assert await anext(partials) == {"status": "partial"}
            with pytest.raises(ProviderHTTPError):
                await anext(partials)
        assert [item.type async for item in stream.event_stream()].count("error") == 1
    assert primary.calls == 1 and fallback.calls == 0
    assert len(attempts) == 1
    assert (attempts[0]["ok"], attempts[0]["retryable"], attempts[0]["errorType"]) == (False, False, "provider_http_error")


@pytest.mark.parametrize("kind", ["text", "object"])
async def test_gateway_stream_all_targets_fail_for_filtered_subscribers(kind):
    error = ProviderHTTPError("Unavailable", 503)
    primary = ScriptedStreamModel(error)
    fallback = ScriptedStreamModel(error)
    attempts = []
    stream = routed_test_stream(kind, primary, fallback, attempts, max_retries=1, retry_backoff_ms=0)
    async with stream:
        with pytest.raises(GatewayError):
            await anext(stream.text_stream())
        if kind == "object":
            with pytest.raises(GatewayError):
                await anext(stream.partial_object_stream())
        with pytest.raises(GatewayError):
            await stream.collect()
    assert [a["attemptId"] for a in attempts] == ["0:0", "0:1", "1:0", "1:1"]
    assert primary.closed.is_set() and fallback.closed.is_set()


@pytest.mark.parametrize("kind", ["text", "object"])
@pytest.mark.parametrize("after_output", [False, True])
async def test_closing_gateway_stream_joins_active_provider_without_retry(kind, after_output):
    prefix = [StreamTextDeltaEvent(text_delta='{"status":"pending"}')] if after_output else []
    primary = ScriptedStreamModel(*prefix, asyncio.Event())
    fallback = ScriptedStreamModel()
    attempts = []
    stream = routed_test_stream(kind, primary, fallback, attempts, max_retries=1)
    await primary.started.wait()
    if after_output:
        assert await anext(stream.text_stream()) == prefix[0].text_delta
    await asyncio.wait_for(stream.aclose(), 1)
    with pytest.raises(asyncio.CancelledError):
        await stream.collect()
    assert primary.closed.is_set()
    assert fallback.calls == 0
    assert [(item["errorType"], item["ok"]) for item in attempts] == [("cancelled", False)]


@pytest.mark.parametrize("kind", ["text", "object"])
async def test_gateway_close_waits_for_async_attempt_observer(kind):
    recorded = []

    async def observe(attempt):
        await asyncio.sleep(0)
        recorded.append(attempt)

    primary = ScriptedStreamModel(asyncio.Event())
    fallback = ScriptedStreamModel()
    stream = routed_test_stream(kind, primary, fallback, recorded, on_attempt=observe)
    await primary.started.wait()
    await asyncio.wait_for(stream.aclose(), 1)
    assert [item["errorType"] for item in recorded] == ["cancelled"]
    assert primary.closed.is_set() and fallback.calls == 0


async def test_gateway_stream_can_fall_back_on_finish_only_refusal():
    refusal = StreamFinishEvent(finish_reason="refusal")
    primary = ScriptedStreamModel(refusal)
    fallback = ScriptedStreamModel(StreamTextDeltaEvent(text_delta="ok"), StreamFinishEvent(finish_reason="stop"))
    attempts = []
    stream = routed_test_stream("text", primary, fallback, attempts, max_retries=0, fallback_on_refusal=True)
    async with stream:
        events = [event async for event in stream.event_stream()]
        assert refusal not in events
        assert (await stream.collect()).text == "ok"
    assert [a["reason"] for a in attempts] == ["provider_refusal", None]



async def test_gateway_stream_deadline_disposes_of_suspended_provider_and_observer():
    recorded = []
    observer_closed = asyncio.Event()

    async def observe(attempt):
        await asyncio.sleep(0)
        recorded.append(attempt)
        try:
            await asyncio.Event().wait()
        finally:
            observer_closed.set()

    primary = ScriptedStreamModel(StreamTextDeltaEvent(text_delta="ready"), asyncio.Event())
    fallback = ScriptedStreamModel()
    stream = routed_test_stream(
        "text", primary, fallback, recorded, total_timeout_ms=50, max_retries=1, on_attempt=observe,
    )
    assert await anext(stream.text_stream()) == "ready"
    # An outer watchdog detects leaks. Distinguish it from the gateway timeout.
    async def outcome():
        with pytest.raises(TimeoutError):
            await stream.collect()

    await asyncio.wait_for(outcome(), 1)
    assert [(item["ok"], item["errorType"]) for item in recorded] == [(False, "timeout")]
    assert primary.closed.is_set() and observer_closed.is_set()
    assert fallback.calls == 0


async def test_gateway_attempt_timeout_ends_at_first_event():
    release = asyncio.Event()
    primary = ScriptedStreamModel(StreamTextDeltaEvent(text_delta="ready"), release, StreamFinishEvent(finish_reason="stop"))
    fallback = ScriptedStreamModel()
    attempts = []
    stream = routed_test_stream("text", primary, fallback, attempts, attempt_timeout_ms=30)
    reader = stream.text_stream()
    assert await anext(reader) == "ready"
    await asyncio.sleep(0.06)
    assert attempts == []
    release.set()
    result = await asyncio.wait_for(stream.collect(), 1)
    assert result.text == "ready"
    assert [(a.provider, a.ok) for a in result.attempts] == [("openai", True)]
    assert fallback.calls == 0


async def test_gateway_object_replay_reconstructs_prefixes_without_retaining_snapshots():
    deltas = ['{"status":"', *(["x" * 8] * 1024), '"}']
    model = ScriptedStreamModel(
        *(StreamTextDeltaEvent(text_delta=d) for d in deltas), StreamFinishEvent(finish_reason="stop")
    )
    stream = routed_test_stream("object", model, None, [])
    result = await stream.collect()
    assert result.text == "".join(deltas)
    assert not any(e.type in {"object-delta", "object-partial"} for e in stream._broadcast.history)
    prefix = ""
    async for event in stream.event_stream():
        if event.type == "object-delta":
            prefix += event.text_delta
            assert event.partial_text == prefix
    assert prefix == result.text
    assert [value async for value in stream.partial_object_stream()][-1] == {"status": "x" * 8192}


@pytest.mark.parametrize("kind", ["text", "object"])
async def test_gateway_finite_replay_preserves_collection_on_bursts(kind):
    model = ScriptedStreamModel(
        *(StreamTextDeltaEvent(text_delta=c) for c in '{"status":"ok"}'),
        StreamFinishEvent(finish_reason="stop"),
    )
    stream = routed_test_stream(kind, model, None, [], stream_buffer_size=2)
    assert (await stream.collect()).text == '{"status":"ok"}'
    assert len(stream._broadcast.history) == 2
    with pytest.raises(ValidationError, match="retained event history"):
        await anext(stream.event_stream())


async def test_gateway_stream_buffer_override_and_validation():
    model = ScriptedStreamModel(StreamTextDeltaEvent(text_delta="ok"), StreamFinishEvent(finish_reason="stop"))
    gateway = create_gateway(GatewayConfig(
        adapters={"openai": ProviderAdapter(name="openai", language_model_factory=lambda _: model)},
        stream_buffer_size=1,
    ))
    route = dict(messages=[GatewayMessage(role="user", content="hi")],
                 primary=GatewayModelTarget(provider="openai", model_id="primary"))
    with pytest.raises(ValidationError, match="stream_buffer_size"):
        gateway.stream_object(schema=Payload, stream_buffer_size=0, **route)
    assert not model.calls
    stream = gateway.stream_text(stream_buffer_size=2, **route)
    assert (await stream.collect()).text == "ok"
    assert [item async for item in stream.text_stream()] == ["ok"]
