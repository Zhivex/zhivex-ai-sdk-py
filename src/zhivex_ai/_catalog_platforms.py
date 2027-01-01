"""Catalog entries for models served through multi-vendor cloud platforms."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial
from typing import Any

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


def platform_entries(entry: Callable[..., Any]) -> Iterable[Any]:
    entry = partial(entry, support_evidence="offline-contract", verified_at="2027-01-01")
    yield from _vertex_entries(entry)
