"""Catalog prices, limits, lifecycle and routes completed in January 2027."""

import pickle
from datetime import date
from unittest.mock import AsyncMock

import pytest

from zhivex_ai import (
    AudioInput,
    ConfigurationError,
    GatewayConfig,
    GatewayMessage,
    GatewayModelTarget,
    ModelCatalogEntry,
    ModelPricing,
    ReasoningConfig,
    create_gateway,
    create_model_catalog,
    create_openai,
    create_qwen,
    default_model_catalog,
    generate_text,
    transcribe_audio,
)
from zhivex_ai.catalog import _catalog_completion, _completed_fields
from zhivex_ai.errors import ValidationError
from zhivex_ai.experimental import create_ollama, create_openrouter
from zhivex_ai.providers import _gemini_4 as g4
from zhivex_ai.providers.base import ProviderAdapter
from tests.test_gateway import RecordingModel
from tests.test_gemini_4 import client, json_response, segment
from tests.test_model_families import chat, responses

find = default_model_catalog.find
SOURCE = "https://example.test/pricing"
ADDED = list(_catalog_completion())


def rates(provider, model_id):
    price = find(provider, model_id).pricing
    return (price.input_per_1m_tokens, price.output_per_1m_tokens,
            price.cached_input_per_1m_tokens, price.cache_write_per_1m_tokens)


@pytest.mark.parametrize("unit", ["per_minute", "per_image", "per_request"])
def test_unit_rates_stand_alone_without_a_token_rate(unit):
    price = ModelPricing("USD", SOURCE, **{unit: 0.05})
    assert getattr(price, unit) == 0.05
    assert price.conservative_cost_per_1k_tokens() is None
    assert pickle.loads(pickle.dumps(price)) == price
    with pytest.raises(ValidationError):
        ModelPricing("USD", SOURCE, **{unit: -1})
    with pytest.raises(ValidationError, match="input or output token rate"):
        ModelPricing("USD", SOURCE)


async def test_gateway_treats_unit_only_pricing_as_unknown_token_cost():
    model = RecordingModel()
    catalog = create_model_catalog([ModelCatalogEntry("openai", "timed", pricing=ModelPricing("USD", SOURCE, per_minute=1))])
    gateway = create_gateway(GatewayConfig(
        adapters={"openai": ProviderAdapter(name="openai", language_model_factory=lambda _: model)},
        model_catalog=catalog, max_retries=0,
    ))
    result = await gateway.generate(messages=[GatewayMessage(role="user", content="hi")],
                                    primary=GatewayModelTarget(provider="openai", model_id="timed"))
    assert result.route_decision.target_evidence[0].cost_source == "unknown"


def test_every_update_targets_an_existing_entry():
    for provider, model_id in _completed_fields():
        assert find(provider, model_id).verified_at == "2027-01-01"


@pytest.mark.parametrize("provider,model_id,expected", [
    ("anthropic", "claude-fable-5-2", (8, 40, 0.2, 10)),
    ("anthropic", "claude-mythos-5-1", (10, 50, 0.25, 12.5)),
    ("anthropic", "claude-haiku-5-5", (0.1, 0.5, 0.01, 0.125)),
    ("anthropic", "claude-opus-4-8", (5, 25, 0.5, 6.25)),
    ("openai", "gpt-6-astra", (10, 50, 1, 12.5)),
    ("openai", "gpt-6-cyber", (20, 100, 2, 25)),
    ("openai", "gpt-image-2.6-flare", (8, 30, 2, None)),
    ("kimi", "kimi-k3.1-pro", (2, 10, 0.2, 2)),
    ("kimi", "kimi-k3.1-pro-highspeed", (4, 20, 0.2, 4)),
    ("deepseek", "deepseek-flash", (0.3, 1.2, 0.006, None)),
    ("deepseek", "deepseek-v4-pro", (1.32, 3.96, 0.044, None)),
    ("gemini", "gemini-nano-banana-3", (1.5, 30, None, None)),
    ("openrouter", "z-ai/glm-5.4", (1.4, 4.4, 0.26, None)),
    ("openrouter", "google/gemini-nano-banana-3", (1.5, 30, None, None)),
    ("ollama", "ergo:cloud", (1.1, 3.3, 0.033, None)),
])
def test_token_rates(provider, model_id, expected):
    assert rates(provider, model_id) == expected


def test_unit_and_scheduled_rates():
    assert find("openai", "gpt-live-1.2").pricing.per_minute == 0.05
    assert find("openai", "gpt-transcribe").pricing.per_minute == 0.0045
    assert find("gemini", "lyria-4").pricing.per_request == 0.10
    assert find("openai", "gpt-live-transcribe").pricing.per_minute == 0.017
    assert find("openrouter", "google/lyria-4").pricing.per_request == 0.10
    assert find("meta", "muse-image-2.0").pricing.per_image == 0.01
    assert find("meta", "muse-video-2.0").pricing.per_minute == pytest.approx(0.08 * 60)
    assert find("meta", "muse-voice-transcribe-1.0").pricing.per_minute == pytest.approx(0.18 / 60)
    duplex = find("gemini", "gemini-live-duplex-1").pricing
    assert (duplex.per_minute, duplex.output_per_1m_tokens) == (0.09, 7.5)
    for model_id in ("gemini-helium", "gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon"):
        schedule = find("gemini", model_id).pricing
        before, after = schedule.for_date(date(2027, 1, 11)), schedule.for_date(date(2027, 1, 12))
        assert before.cache_write_per_1m_tokens is None
        assert after.cache_write_per_1m_tokens == pytest.approx(before.input_per_1m_tokens * 1.25)
        assert after.output_per_1m_tokens == before.output_per_1m_tokens
    assert find("gemini", "gemini-3.8-flash-tts").pricing.for_date(date(2027, 1, 1)).output_per_1m_tokens == 18
    astra = find("openai", "gpt-6-astra").pricing
    assert (astra.long_context_input_per_1m_tokens, astra.long_context_output_per_1m_tokens) == (20, 75)
    assert find("openai", "gpt-6-rosalind").pricing is None


def test_limits_and_lifecycle():
    for model_id in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
        entry = find("anthropic", model_id)
        assert (entry.context_window_tokens, entry.max_output_tokens) == (1_000_000, 128_000)
    assert find("anthropic", "claude-haiku-4-5").context_window_tokens == 200_000
    qwen = find("qwen", "qwen4-max")
    assert (qwen.context_window_tokens, qwen.max_input_tokens) == (1_000_000, 991_808)
    assert find("deepseek", "deepseek-flash").max_output_tokens == 393_216
    for model_id in ("kimi-k2", "kimi-k2.5", "moonshot-v1-8k"):
        assert find("kimi", model_id).availability == "retired"
    assert find("kimi", "kimi-k2.6").availability == "deprecated"
    image = find("gemini", "gemini-3.1-flash-image")
    assert (image.availability, image.replacement_model_id) == ("deprecated", "gemini-nano-banana-3")
    assert find("azure-openai", "gpt-6.1-terra").retirement_date == "2027-10-26"
    assert find("vertex", "gemini-embedding-2").regions == ("global", "us", "eu")


@pytest.mark.parametrize("entry", [e for e in ADDED if e.api_surface == "language" ],
                         ids=lambda e: f"{e.provider}:{e.model_id}")
async def test_added_language_routes(entry):
    fetch = AsyncMock(side_effect=lambda url, **_: chat() if url.endswith("/chat/completions") else responses())
    provider = {
        "openai": lambda: create_openai(api_key="test", fetch=fetch),
        "qwen": lambda: create_qwen(api_key="test", fetch=fetch),
        "openrouter": lambda: create_openrouter(api_key="test", fetch=fetch),
        "ollama": lambda: create_ollama(fetch=fetch),
    }[entry.provider]()
    reasoning = ReasoningConfig(effort="high") if entry.capabilities.reasoning else None
    result = await generate_text(model=provider.native.language_model(entry.model_id), prompt="q", reasoning=reasoning)
    assert result.text == "ok"
    assert fetch.await_args.kwargs["json_body"]["model"] == entry.model_id
    if entry.provider == "qwen":
        assert fetch.await_args.args[0].endswith("/responses")


@pytest.mark.parametrize("model_id", sorted(g4.CYBER_THINKING_LEVELS))
async def test_vertex_cyber_variants_keep_the_conservative_scope(model_id):
    entry = find("vertex", model_id)
    assert entry.regions == g4.vertex_locations(model_id)
    assert (entry.context_window_tokens, entry.max_output_tokens) == (1_048_576, None)
    assert model_id not in g4.LONG_DECODE and model_id not in g4.IMPLICIT_CACHE_ONLY
    fetch = AsyncMock(return_value=json_response(segment("b", "STOP")))
    await generate_text(model=client("vertex", fetch)(model_id), prompt="q", reasoning=ReasoningConfig(effort="high"))
    config = fetch.await_args.kwargs["json_body"]["generationConfig"]
    assert config["thinkingConfig"]["thinkingLevel"] == "HIGH"
    with pytest.raises(ConfigurationError):
        client("vertex", fetch, location="us-central1")(model_id)


def test_profiled_entries_keep_their_evidence():
    for provider, model_id in (("openai", "gpt-6-cyber"), ("openai", "gpt-transcribe"),
                               ("azure-openai", "gpt-6-sol"), ("vertex", "gemini-helium-cyber-permissive")):
        assert find(provider, model_id).support_evidence == "offline-contract"
    assert find("openai", "chat-latest") is not None and find("openai", "gpt-6-rosalind") is not None
    assert find("gemini", "gemini-4-hydrogen").max_output_tokens == 1_048_576


async def test_added_media_routes():
    fetch = AsyncMock(return_value=json_response({"text": "hello"}))
    result = await transcribe_audio(model=create_openai(api_key="test", fetch=fetch).transcription_model("gpt-transcribe"),
                                    audio=AudioInput(data=b"abc", media_type="audio/wav", filename="clip.wav"))
    assert result.text == "hello" and fetch.await_args.args[0].endswith("/audio/transcriptions")
    for host in ("gemini", "vertex"):
        fetch = AsyncMock(return_value=json_response({}))
        await client(host, fetch).images().generate(prompt="cat", model="gemini-nano-banana-2.1")
        assert "/gemini-nano-banana-2.1:generateContent" in fetch.await_args.args[0]
