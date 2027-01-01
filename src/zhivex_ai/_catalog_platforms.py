"""Catalog entries for models served through multi-vendor cloud platforms."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial
from typing import Any

from .providers._bedrock_profiles import REALTIME_CAPABILITIES, bedrock_capabilities, bedrock_profile
from .providers._vertex_partner import (
    DEEPSEEK_MODELS,
    GPT_MODELS,
    GPT_PREVIEW_MODELS,
    GROK_MODELS,
    MUSE_MODELS,
    partner_capabilities,
    partner_route,
)

_VERTEX_DOCS = "https://docs.cloud.google.com/gemini/platform/models"
_GENERAL = ("chat", "reasoning", "tools", "vision")


def _vertex_entries(entry: Callable[..., Any]) -> Iterable[Any]:
    def add(model_id: str, page: str, **fields: Any) -> Any:
        route = partner_route(model_id)
        assert route is not None
        fields.setdefault("recommended_for", _GENERAL)
        return entry(
            "vertex", route.model_id, aliases=(route.model,), regions=route.locations,
            capabilities=replace(partner_capabilities(route), agent_capabilities=None),
            source_urls=(f"{_VERTEX_DOCS}/{page}",), **fields,
        )

    for name in ("opus-5-6", "sonnet-5-6", "fable-5-2", "haiku-5-5"):
        yield add(f"anthropic/claude-{name}", f"partner-models/claude/{name}",
                  context_window_tokens=1_000_000, max_output_tokens=128_000)
    for model in MUSE_MODELS:
        ember = model.startswith("muse-ember")
        yield add(f"meta/{model}", f"partner-models/meta/{model.replace('.', '-')}", availability="preview",
                  recommended_for=("speed", "tools", "vision") if ember else _GENERAL,
                  max_input_tokens=1_048_576, max_output_tokens=524_288 if ember else None)
    for model in (*GPT_MODELS, *GPT_PREVIEW_MODELS):
        yield add(f"openai/{model}", f"partner-models/openai/{model.replace('.', '-')}",
                  availability="preview" if model in GPT_PREVIEW_MODELS else "limited",
                  context_window_tokens=1_050_000, max_input_tokens=922_000, max_output_tokens=128_000)
    for model_id in GROK_MODELS:
        page = "grok-4-20" if "4.20" in model_id else model_id.split("/")[1].replace(".", "-")
        uses = ("chat", "tools", "vision") if "non-reasoning" in model_id else _GENERAL
        yield add(model_id, f"partner-models/grok/{page}", recommended_for=uses,
                  availability="preview" if model_id == "xai/grok-4.3" else "stable")
    for model_id in DEEPSEEK_MODELS:
        yield add(model_id, "maas/use-open-models", availability="preview", context_window_tokens=1_000_000)




_BEDROCK_CARDS = "https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-"
# model, card, launch, input, output, cache read, cache write, long-context input and output
_BEDROCK_PRICED: tuple[tuple[str, str, str, float, float, float, float, tuple[float, float] | None], ...] = (
    ("openai.gpt-6.3-astra", "openai-gpt-6-3-astra", "2026-12-11", 8, 40, 0.4, 10, (16, 60)),
    ("openai.gpt-6.2-astra", "openai-gpt-6-2-astra", "2026-11-17", 8, 40, 0.4, 10, (16, 60)),
    ("openai.gpt-6.2-sol", "openai-gpt-6-2-sol", "2026-11-17", 2, 10, 0.1, 2.5, (4, 15)),
    ("openai.gpt-6.2-cyber", "openai-gpt-6-2-cyber", "2026-12-21", 40, 200, 2, 50, (80, 300)),
    ("moonshotai.kimi-k3.2-flash", "moonshot-ai-kimi-k3-2-flash", "2026-12-30", 0.36, 1.44, 0.0072, 0.54, None),
    ("moonshotai.kimi-k3.1", "moonshot-ai-kimi-k3-1-highspeed", "2026-11-04", 4, 20, 0.2, 5, None),
    ("moonshotai.kimi-k3", "moonshot-ai-kimi-k3", "2026-09-18", 3, 15, 0.3, 3.75, None),
    ("amazon.ergo-1.0", "amazon-ergo-1-0", "2026-12-01", 1, 3, 0.03, 1.25, None),
)


def _bedrock_entries(entry: Callable[..., Any], pricing: Callable[..., Any]) -> Iterable[Any]:
    def add(model: str, card: str, **fields: Any) -> Any:
        profile = bedrock_profile(model)
        uses = _GENERAL if profile.vision else _GENERAL[:3]
        return entry(
            "bedrock", f"global.{model}", source_urls=(f"{_BEDROCK_CARDS}{card}.html",),
            availability="limited" if "cyber" in model or "mythos" in model else "stable",
            recommended_for=("speed", *uses[1:]) if model.endswith("flash") else uses,
            capabilities=replace(bedrock_capabilities(profile), agent_capabilities=None), **fields,
        )

    for model, card, launched, input_rate, output_rate, cached, write, long in _BEDROCK_PRICED:
        limits: dict[str, int] = {"context_window_tokens": 1_000_000}
        extra: dict[str, float] = {}
        if long:
            limits = {"context_window_tokens": 1_050_000, "max_output_tokens": 130_000 if "6.3" in model else 128_000}
            extra = {"long_context_threshold_tokens": 272_000, "long_context_input_per_1m_tokens": long[0],
                     "long_context_output_per_1m_tokens": long[1]}
        elif "ergo" in model:
            limits["max_output_tokens"] = 131_072
        yield add(model, card, **limits, pricing=pricing(
            "USD", f"{_BEDROCK_CARDS}{card}.html", input_rate, output_rate, cached, effective_from=launched,
            cache_write_per_1m_tokens=write, **extra))
    for name in ("opus-5-6", "sonnet-5-6", "fable-5-2", "mythos-5-2", "opus-5-5", "sonnet-5-5"):
        yield add(f"anthropic.claude-{name}", f"anthropic-claude-{name}",
                  context_window_tokens=1_000_000, max_output_tokens=128_000)
    for model, card, window in (("amazon.nova-2-5-sonic", "amazon-nova-2-5-sonic", 256_000),
                                ("amazon.nova-2-sonic-v1:0", "amazon-nova-2-sonic", 1_000_000)):
        yield entry("bedrock", model, api_surface="realtime", recommended_for=("audio", "realtime"),
                    source_urls=(f"{_BEDROCK_CARDS}{card}.html",), context_window_tokens=window,
                    max_output_tokens=64_000, capabilities=replace(REALTIME_CAPABILITIES, agent_capabilities=None))


def platform_entries(entry: Callable[..., Any], pricing: Callable[..., Any]) -> Iterable[Any]:
    entry = partial(entry, support_evidence="offline-contract", verified_at="2027-01-01")
    yield from _vertex_entries(entry)
    yield from _bedrock_entries(entry, pricing)
