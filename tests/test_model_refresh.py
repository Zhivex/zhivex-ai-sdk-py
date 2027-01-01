from __future__ import annotations

from datetime import date
import json
from unittest import IsolatedAsyncioTestCase, TestCase

from zhivex_ai import (
    ImagePart,
    ModelMessage,
    ReasoningConfig,
    TextPart,
    ToolChoiceName,
    UnsupportedFeatureError,
    create_anthropic,
    create_azure_openai,
    create_deepseek,
    create_gemini,
    create_kimi,
    create_meta,
    create_openai,
    create_qwen,
    create_vertex,
    generate_text,
    stream_text,
    tool,
)
from zhivex_ai.catalog import ModelPricing, default_model_catalog
from tests.test_anthropic_provider import FakeResponse
from scripts.check_catalog_freshness import pricing_alerts


class ModelRefreshTests(IsolatedAsyncioTestCase):
    async def test_refreshed_models_stream_normalized_text(self):
        responses_events = [
            {"type": "response.output_text.delta", "delta": "ok"},
            {
                "type": "response.completed",
                "response": {"status": "completed", "output": []},
            },
        ]
        cases = [
            (create_openai, {"api_key": "test"}, "gpt-6-astra", responses_events),
            (
                create_azure_openai,
                {"api_key": "test", "endpoint": "https://example.test"},
                "gpt-6-astra",
                responses_events,
            ),
            (
                create_qwen,
                {"api_key": "test", "region": "intl"},
                "qwen3.8-max-0902",
                responses_events,
            ),
            (
                create_anthropic,
                {"api_key": "test"},
                "claude-fable-5-1",
                [
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "ok"},
                    },
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
                    {"type": "message_stop"},
                ],
            ),
            (
                create_gemini,
                {"api_key": "test"},
                "gemini-3.8-flash",
                [
                    {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "ok"}]},
                                "finishReason": "STOP",
                            }
                        ]
                    }
                ],
            ),
            (
                create_vertex,
                {"access_token": "test", "project_id": "test", "location": "global"},
                "gemini-3.8-flash",
                [
                    {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "ok"}]},
                                "finishReason": "STOP",
                            }
                        ]
                    }
                ],
            ),
            (
                create_deepseek,
                {"api_key": "test"},
                "deepseek-v4-flash-vision-exp",
                [{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}],
            ),
        ]
        for factory, options, model_id, events in cases:

            async def fetch(url, **kwargs):
                self.assertTrue(kwargs["stream"])
                return FakeResponse(
                    200,
                    body_text="".join(
                        ("event: " + event["type"] + "\n" if "type" in event else "")
                        + "data: "
                        + json.dumps(event)
                        + "\n\n"
                        for event in events
                    ),
                )

            with self.subTest(model=model_id, factory=factory.__name__):
                async with stream_text(
                    model=factory(fetch=fetch, **options)(model_id),
                    prompt="test",
                    stream_buffer_size=16,
                ) as result:
                    self.assertEqual(
                        "".join([text async for text in result.text_stream()]), "ok"
                    )
                    self.assertEqual((await result.collect()).text, "ok")

    async def test_fable_token_count_rejects_forced_choice(self):
        async def fetch(*args, **kwargs):
            self.fail("Invalid count requests must not reach the provider")

        provider = create_anthropic(api_key="test", fetch=fetch)
        with self.assertRaises(UnsupportedFeatureError):
            await provider.tokens().count(
                model_id="claude-fable-5-1",
                prompt="test",
                provider_options={"tool_choice": {"type": "any"}},
            )

    async def test_astra_uses_responses_for_text_and_tools(self):
        requests = []

        async def fetch(url, **kwargs):
            requests.append((url, kwargs["json_body"]))
            return FakeResponse(
                200,
                {
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }
                    ],
                },
            )

        for provider in (
            create_openai(api_key="test", fetch=fetch),
            create_azure_openai(
                api_key="test", endpoint="https://example.test", fetch=fetch
            ),
        ):
            result = await generate_text(
                model=provider("gpt-6-astra"),
                prompt="test",
                reasoning=ReasoningConfig(effort="max"),
                tools={
                    "lookup": tool(
                        name="lookup",
                        schema={
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                        execute=lambda value: value,
                    )
                },
            )
            self.assertEqual(result.text, "ok")
            self.assertTrue(requests[-1][0].endswith("/responses"))
            self.assertEqual(requests[-1][1]["reasoning"], {"effort": "max"})
            self.assertEqual(requests[-1][1]["tools"][0]["name"], "lookup")

    async def test_astra_rejects_unsupported_parameters_before_dispatch(self):
        async def fetch(*args, **kwargs):
            self.fail("Invalid requests must not reach the provider")

        model = create_openai(api_key="test", fetch=fetch).native.language_model(
            "gpt-6-astra"
        )
        for kwargs in (
            {"temperature": 1},
            {"reasoning": ReasoningConfig(effort="none")},
            {"reasoning": ReasoningConfig(effort="minimal")},
            {"provider_options": {"top_p": 1}},
            {"provider_options": {"include": ["message.output_text.logprobs"]}},
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaises(UnsupportedFeatureError),
            ):
                await generate_text(model=model, prompt="test", **kwargs)
            async with stream_text(model=model, prompt="test", **kwargs) as result:
                with self.assertRaises(UnsupportedFeatureError):
                    await result.collect()

    async def test_fable_51_forced_tools_and_thinking_fail_before_dispatch(self):
        async def fetch(*args, **kwargs):
            self.fail("Invalid requests must not reach the provider")

        tools = {
            "lookup": tool(
                name="lookup",
                schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                execute=lambda value: value,
            )
        }
        for model_id in ("claude-fable-5-1", "claude-mythos-5-1"):
            model = create_anthropic(api_key="test", fetch=fetch).native.language_model(
                model_id
            )
            for kwargs in (
                {"tool_choice": "required"},
                {"tool_choice": ToolChoiceName(tool_name="lookup")},
                {"reasoning": ReasoningConfig(effort="none")},
                {"reasoning": ReasoningConfig(budget_tokens=1024)},
                {"provider_options": {"tool_choice": {"type": "any"}}},
            ):
                with (
                    self.subTest(model=model_id, kwargs=kwargs),
                    self.assertRaises(UnsupportedFeatureError),
                ):
                    await generate_text(
                        model=model, prompt="test", tools=tools, **kwargs
                    )
                async with stream_text(
                    model=model, prompt="test", tools=tools, **kwargs
                ) as result:
                    with self.assertRaises(UnsupportedFeatureError):
                        await result.collect()

    async def test_fable_51_none_choice_and_adaptive_reasoning(self):
        requests = []

        async def fetch(url, **kwargs):
            requests.append(kwargs["json_body"])
            return FakeResponse(
                200,
                {
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                },
            )

        model = create_anthropic(api_key="test", fetch=fetch)("claude-fable-5-1")
        await generate_text(
            model=model,
            prompt="test",
            tools={
                "lookup": tool(
                    name="lookup",
                    schema={
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                    execute=lambda value: value,
                )
            },
            tool_choice="none",
            reasoning=ReasoningConfig(effort="high"),
        )
        self.assertEqual(requests[0]["thinking"], {"type": "adaptive"})
        self.assertEqual(requests[0]["tool_choice"], {"type": "none"})

    async def test_gemini_38_and_vertex_reject_minimal_but_accept_medium(self):
        requests = []

        async def fetch(url, **kwargs):
            requests.append((url, kwargs["json_body"]))
            return FakeResponse(
                200,
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
                    ]
                },
            )

        providers = (
            create_gemini(api_key="test", fetch=fetch),
            create_vertex(
                project_id="test", location="global", access_token="test", fetch=fetch
            ),
        )
        for provider in providers:
            model = provider("gemini-3.8-flash")
            with self.assertRaises(UnsupportedFeatureError):
                await generate_text(
                    model=model,
                    prompt="test",
                    reasoning=ReasoningConfig(effort="minimal"),
                )
            output = await generate_text(
                model=model, prompt="test", reasoning=ReasoningConfig(effort="medium")
            )
            self.assertEqual(output.text, "ok")
            self.assertIn("gemini-3.8-flash", requests[-1][0])
            self.assertEqual(
                requests[-1][1]["generationConfig"]["thinkingConfig"]["thinkingLevel"],
                "medium",
            )

    async def test_qwen_snapshot_keeps_responses_routing_and_model_id(self):
        requests = []

        async def fetch(url, **kwargs):
            requests.append((url, kwargs["json_body"]))
            return FakeResponse(
                200,
                {
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }
                    ],
                },
            )

        provider = create_qwen(api_key="test", region="intl", fetch=fetch)
        for model_id in ("qwen3.8-max-0902", "qwen3.8-max-2026-09-02"):
            await generate_text(model=provider(model_id), prompt="test")
            self.assertTrue(requests[-1][0].endswith("/responses"))
            self.assertEqual(requests[-1][1]["model"], model_id)

    async def test_deepseek_vision_preserves_images_and_text_models_reject_them(self):
        requests = []

        async def fetch(url, **kwargs):
            requests.append(kwargs["json_body"])
            return FakeResponse(
                200,
                {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
            )

        provider = create_deepseek(api_key="test", fetch=fetch)
        messages = [
            ModelMessage(
                role="user",
                parts=[
                    TextPart(text="Describe"),
                    ImagePart(image="https://example.test/image.png"),
                ],
            )
        ]
        await generate_text(
            model=provider("deepseek-v4-flash-vision-exp"), messages=messages
        )
        self.assertEqual(
            requests[-1]["messages"][0]["content"][1],
            {
                "type": "image_url",
                "image_url": {"url": "https://example.test/image.png"},
            },
        )
        for model_id in ("deepseek-v4-pro",):
            with self.assertRaises(UnsupportedFeatureError):
                await generate_text(model=provider(model_id), messages=messages)
        with self.assertRaises(UnsupportedFeatureError):
            await generate_text(
                model=provider("deepseek-v4-flash-vision-exp"),
                messages=[ModelMessage(role="assistant", parts=messages[0].parts)],
            )
        self.assertEqual(len(requests), 1)


class CatalogFreshnessTests(TestCase):
    def test_pricing_boundaries_are_deterministic(self):
        pricing = ModelPricing(
            currency="USD",
            source_url="https://example.test/pricing",
            input_per_1m_tokens=2,
            output_per_1m_tokens=10,
            effective_from="2026-08-01",
            effective_until="2026-08-31",
        )
        for day, expected in (
            (date(2026, 7, 31), None),
            (date(2026, 8, 1), 0.01),
            (date(2026, 8, 31), 0.01),
            (date(2026, 9, 1), None),
        ):
            self.assertEqual(
                pricing.conservative_cost_per_1k_tokens(as_of=day), expected
            )

    def test_flash_rates_are_continuous_and_host_specific(self):
        for model in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash",
                      "gemini-3.5-flash", "gemini-flash-latest"):
            with self.subTest(model=model):
                entry = default_model_catalog.find("gemini", model)
                self.assertEqual((entry.max_input_tokens, entry.max_output_tokens), (1_048_576, 65_536))
                self.assertIsNone(default_model_catalog.find("vertex", model).pricing)
                for day, rates in (
                    (date(2026, 12, 31), (0.75, 3.75, 0.075)),
                    (date(2027, 1, 1), (1.50, 7.50, 0.15)),
                ):
                    price = entry.pricing.for_date(day)
                    self.assertEqual((price.input_per_1m_tokens, price.output_per_1m_tokens,
                                      price.cached_input_per_1m_tokens), rates)
                    self.assertEqual(entry.pricing.conservative_cost_per_1k_tokens(as_of=day), rates[1] / 1000)
                    self.assertEqual(pricing_alerts(default_model_catalog, as_of=day), [])
        flash37 = default_model_catalog.find("gemini", "gemini-3.7-flash").pricing
        self.assertIsNone(flash37.for_date(date(2026, 8, 12)))
        self.assertEqual(flash37.for_date(date(2026, 8, 13)).output_per_1m_tokens, 3.75)
        redirected = default_model_catalog.find("gemini", "gemini-2.5-pro").pricing
        self.assertIsNone(redirected.for_date(date(2026, 11, 30)))
        self.assertEqual(redirected.for_date(date(2027, 1, 1)).output_per_1m_tokens, 7.5)
        lite = default_model_catalog.find("gemini", "gemini-3.5-flash-lite")
        self.assertEqual(lite.pricing.for_date(date(2027, 1, 1)).output_per_1m_tokens, 2.5)

    def test_reviewed_rates_and_vertex_location_example(self):
        from examples.integrations.model_catalog import vertex_flash_pricing
        for location, old, new in (("global", 3.75, 7.5), ("us", 4.125, 8.25), ("eu", 4.125, 8.25)):
            pricing = vertex_flash_pricing(location)
            self.assertEqual(pricing.for_date(date(2026, 12, 31)).output_per_1m_tokens, old)
            self.assertEqual(pricing.for_date(date(2027, 1, 1)).output_per_1m_tokens, new)
        with self.assertRaises(ValueError):
            vertex_flash_pricing("unknown")
        lookup = default_model_catalog.find
        self.assertEqual(lookup("anthropic", "claude-sonnet-5-5").pricing.cached_input_per_1m_tokens, 0.10)
        self.assertEqual(lookup("openai", "gpt-5.5").pricing.conservative_cost_per_1k_tokens(), 0.045)
        self.assertEqual(lookup("meta", "muse-spark-1.2").pricing.output_per_1m_tokens, 4.25)
        self.assertIsNone(lookup("meta", "muse-spark-1.2-contributor").pricing)

    def test_lifecycle_depends_on_the_host_and_redirect(self):
        for host, model, status, replacement in (
            ("gemini", "gemini-2.5-flash", "deprecated", "gemini-3.5-flash-lite"),
            ("vertex", "gemini-2.5-flash", "retired", "gemini-3.8-flash"),
            ("vertex", "gemini-3.7-flash", "deprecated", "gemini-4-hydrogen"),
            ("gemini", "gemini-3.7-flash", "deprecated", "gemini-3.8-flash"),
            ("qwen", "qwen3.8-max-preview", "deprecated", "qwen3.8-max"),
            ("openai", "gpt-image-1.5", "retired", "gpt-image-2.6-sunburst"),
            ("azure-openai", "gpt-image-1.5", "deprecated", "gpt-image-2.6-flare"),
        ):
            entry = default_model_catalog.find(host, model)
            self.assertEqual((entry.availability, entry.replacement_model_id), (status, replacement))

    def test_restricted_models_and_snapshot_aliases_remain_distinct(self):
        self.assertEqual(
            default_model_catalog.find(
                provider="anthropic", model_id="claude-mythos-5-1"
            ).availability,
            "limited",
        )
        self.assertEqual(
            default_model_catalog.find(
                provider="qwen", model_id="qwen3.8-max-2026-09-02"
            ).model_id,
            "qwen3.8-max-0902",
        )
        self.assertEqual(
            default_model_catalog.find(
                provider="qwen", model_id="qwen3.8-max"
            ).model_id,
            "qwen3.8-max",
        )


class DecemberCatalogTests(TestCase):
    def test_catalog_capabilities_match_the_selected_operation(self):
        from dataclasses import fields
        from zhivex_ai.experimental import create_bedrock, create_openrouter

        providers = {
            "bedrock": create_bedrock(region="us-east-1", api_mode="converse"),
            "openai": create_openai(api_key="test"),
            "gemini": create_gemini(api_key="test"),
            "vertex": create_vertex(
                project_id="p", location="global", access_token="test"
            ),
            "qwen": create_qwen(api_key="test"),
            "openrouter": create_openrouter(api_key="test"),
            "azure-openai": create_azure_openai(api_key="test", endpoint="https://example.test"),
            "anthropic": create_anthropic(api_key="test"),
            "kimi": create_kimi(api_key="test"),
            "meta": create_meta(api_key="test"),
            "deepseek": create_deepseek(api_key="test"),
        }
        for entry in default_model_catalog.list():
            if entry.api_surface not in ("language", "realtime", "transcription") or entry.support_evidence != "offline-contract":
                continue
            with self.subTest(provider=entry.provider, model=entry.model_id):
                native = providers[entry.provider].native
                factory = getattr(native, f"{entry.api_surface}_model")
                capabilities = factory(entry.model_id).capabilities
                for field in fields(capabilities):
                    if field.name != "agent_capabilities":
                        self.assertEqual(
                            getattr(entry.capabilities, field.name),
                            getattr(capabilities, field.name),
                            field.name,
                        )

    def test_limits_lifecycle_and_pricing_are_route_specific(self):
        lookup = default_model_catalog.find
        for provider, model_id, input_rate, output_rate, cached, write in (
            ("openai", "gpt-6.3-astra", 8, 40, 0.4, 10),
            ("openai", "gpt-6.2-astra", 8, 40, 0.4, 10),
            ("openai", "gpt-6.2-sol", 2, 10, 0.1, 2.5),
            ("openrouter", "openai/gpt-6.2-sol", 2, 10, 0.1, 2.5),
        ):
            entry = lookup(provider, model_id)
            self.assertEqual(entry.context_window_tokens, 1_050_000)
            self.assertEqual(entry.max_output_tokens, 128_000)
            self.assertEqual(
                entry.max_input_tokens, None if provider == "openrouter" else 922_000
            )
            price = entry.pricing
            self.assertEqual(
                (
                    price.input_per_1m_tokens,
                    price.output_per_1m_tokens,
                    price.cached_input_per_1m_tokens,
                    price.cache_write_per_1m_tokens,
                ),
                (input_rate, output_rate, cached, write),
            )
            self.assertEqual(price.long_context_threshold_tokens, 272_000)
            self.assertEqual(price.long_context_output_per_1m_tokens, output_rate * 1.5)
            self.assertEqual(price.long_context_input_per_1m_tokens, input_rate * 2)
        for suffix, input_rate, output_rate, max_output in (
            ("carbon", 4, 20, 1048576),
            ("argon", 4, 20, None),
            ("hydrogen", 1.5, 7.5, 1048576),
            ("neon", 3, 15, 1048576),
        ):
            direct = lookup("gemini", f"gemini-4-{suffix}")
            self.assertEqual(direct.max_output_tokens, max_output)
            self.assertEqual(
                (
                    direct.pricing.input_per_1m_tokens,
                    direct.pricing.output_per_1m_tokens,
                ),
                (input_rate, output_rate),
            )
            vertex = lookup("vertex", direct.model_id)
            self.assertEqual(vertex.regions, ("global", "us", "eu"))
            self.assertEqual(vertex.availability, "stable")
            self.assertIsNone(vertex.pricing)
        self.assertEqual(
            lookup("gemini", "gemini-4-argon").replacement_model_id, "gemini-4-carbon"
        )
        preview = lookup("qwen", "qwen4-max-preview")
        self.assertEqual(
            (preview.availability, preview.replacement_model_id),
            ("retired", "qwen4-max"),
        )
        self.assertEqual(preview.max_output_tokens, 393216)
        self.assertEqual(lookup("qwen", "qwen4-max").max_output_tokens, 262144)
        for provider, model_id in (
            ("vertex", "gemini-4-live"),
            ("openrouter", "openai/gpt-6.2-astra"),
        ):
            self.assertIsNone(lookup(provider, model_id))
