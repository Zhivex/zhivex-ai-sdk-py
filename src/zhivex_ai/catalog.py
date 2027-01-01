from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from datetime import date
from typing import Any, Iterable, Literal, Sequence

from ._catalog_platforms import platform_entries
from ._media_catalog import media_catalog_entries
from .errors import ValidationError
from .types import ModelCapabilities

CatalogProviderId = str
ModelApiSurface = Literal[
    "language",
    "image",
    "realtime",
    "live",
    "embedding",
    "transcription",
    "speech",
    "video",
    "media",
    "rerank",
    "decisions",
    "interactions",
]
ModelAvailability = Literal["stable", "preview", "limited", "deprecated", "retired"]
ModelSupportEvidence = Literal["catalog-only", "offline-contract", "live-smoke"]
RecommendedUse = Literal[
    "chat",
    "reasoning",
    "speed",
    "vision",
    "tools",
    "embedding",
    "retrieval",
    "audio",
    "translation",
    "realtime",
]
_MODEL_API_SURFACES = {
    "language",
    "image",
    "realtime",
    "live",
    "embedding",
    "transcription",
    "speech",
    "video",
    "media",
    "rerank",
    "decisions",
    "interactions",
}
_MODEL_AVAILABILITIES = {"stable", "preview", "limited", "deprecated", "retired"}
_MODEL_SUPPORT_EVIDENCE = {"catalog-only", "offline-contract", "live-smoke"}
_RECOMMENDED_USES = {
    "chat",
    "reasoning",
    "speed",
    "vision",
    "tools",
    "embedding",
    "retrieval",
    "audio",
    "translation",
    "realtime",
}


def _validate_rate(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite, non-negative number.")
    if not math.isfinite(float(value)) or value < 0:
        raise ValidationError(f"{name} must be a finite, non-negative number.")


def _restore_catalog_fields(instance: ModelCatalogEntry | ModelPricing, state: list[Any]) -> None:
    # Frozen slotted dataclasses pickle fields positionally. Older snapshots
    # end before the optional fields appended to the catalog contract.
    for index, field in enumerate(fields(instance)):
        object.__setattr__(instance, field.name, state[index] if index < len(state) else field.default)


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Source-backed pricing used to derive a conservative routing rate.

    ``per_minute``, ``per_image`` and ``per_request`` hold rates billed outside
    token usage. They never contribute to the per-token routing rate.
    """

    currency: str
    source_url: str
    input_per_1m_tokens: float | None = None
    output_per_1m_tokens: float | None = None
    cached_input_per_1m_tokens: float | None = None
    effective_from: str | None = None
    effective_until: str | None = None
    long_context_threshold_tokens: int | None = None
    long_context_input_per_1m_tokens: float | None = None
    long_context_output_per_1m_tokens: float | None = None
    cache_write_per_1m_tokens: float | None = None
    next_pricing: ModelPricing | None = None
    per_minute: float | None = None
    per_image: float | None = None
    per_request: float | None = None

    def __setstate__(self, state: list[Any]) -> None:
        _restore_catalog_fields(self, state)

    def __post_init__(self) -> None:
        currency = self.currency.strip().upper()
        if len(currency) != 3 or not currency.isalpha():
            raise ValidationError(
                "ModelPricing.currency must be a three-letter currency code."
            )
        if not self.source_url.startswith("https://"):
            raise ValidationError("ModelPricing.source_url must be an HTTPS URL.")
        object.__setattr__(self, "currency", currency)
        for name in (
            "input_per_1m_tokens",
            "output_per_1m_tokens",
            "cached_input_per_1m_tokens",
            "cache_write_per_1m_tokens",
            "long_context_input_per_1m_tokens",
            "long_context_output_per_1m_tokens",
            "per_minute",
            "per_image",
            "per_request",
        ):
            _validate_rate(f"ModelPricing.{name}", getattr(self, name))
        threshold = self.long_context_threshold_tokens
        long_rates = (self.long_context_input_per_1m_tokens, self.long_context_output_per_1m_tokens)
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1):
            raise ValidationError("ModelPricing.long_context_threshold_tokens must be a positive integer.")
        if any(rate is not None for rate in long_rates) != (threshold is not None):
            raise ValidationError("Long-context pricing requires both a threshold and at least one rate.")
        if all(rate is None for rate in (
            self.input_per_1m_tokens, self.output_per_1m_tokens,
            self.per_minute, self.per_image, self.per_request,
        )):
            raise ValidationError(
                "ModelPricing requires an input or output token rate, "
                "or a per-minute, per-image or per-request rate."
            )
        try:
            start = (
                date.fromisoformat(self.effective_from) if self.effective_from else None
            )
            end = (
                date.fromisoformat(self.effective_until)
                if self.effective_until
                else None
            )
        except ValueError as error:
            raise ValidationError(
                "ModelPricing effective dates must use ISO YYYY-MM-DD format."
            ) from error
        if start is not None and end is not None and end < start:
            raise ValidationError(
                "ModelPricing.effective_until cannot precede effective_from."
            )

        if self.next_pricing is not None:
            following = self.next_pricing
            if not isinstance(following, ModelPricing) or following.currency != currency:
                raise ValidationError("next_pricing must be ModelPricing in the same currency.")
            if (
                end is None
                or not following.effective_from
                or (date.fromisoformat(following.effective_from) - end).days != 1
            ):
                raise ValidationError("next_pricing must start the day after effective_until.")

    def for_date(self, as_of: date | None = None) -> ModelPricing | None:
        """Select the effective window, including both boundary dates."""
        day = as_of or date.today()
        window = self
        if window.effective_from and day < date.fromisoformat(window.effective_from):
            return None
        while window.effective_until and day > date.fromisoformat(window.effective_until):
            if window.next_pricing is None:
                return None
            window = window.next_pricing
        return window

    def conservative_cost_per_1k_tokens(
        self, *, as_of: date | None = None
    ) -> float | None:
        price = self.for_date(as_of)
        return price._window_cost_per_1k_tokens() if price is not None else None

    def _window_cost_per_1k_tokens(self) -> float | None:
        """Price the already selected window without consulting the clock again."""
        rates = (
            self.input_per_1m_tokens, self.output_per_1m_tokens, self.cache_write_per_1m_tokens,
            self.long_context_input_per_1m_tokens, self.long_context_output_per_1m_tokens,
        )
        known_rates = [float(rate) for rate in rates if rate is not None]
        return max(known_rates) / 1_000 if known_rates else None


@dataclass(frozen=True, slots=True)
class ModelCatalogEntry:
    provider: CatalogProviderId
    model_id: str
    aliases: Sequence[str] = ()
    cost_per_1k_tokens: float | None = None
    recommended_for: Sequence[RecommendedUse] = ()
    api_surface: ModelApiSurface = "language"
    availability: ModelAvailability = "stable"
    regions: Sequence[str] = ()
    support_evidence: ModelSupportEvidence = "catalog-only"
    source_urls: Sequence[str] = ()
    max_tool_calls_per_turn: int | None = None
    parallel_tool_calls: bool | None = None
    structured_output: bool | None = None
    capabilities: ModelCapabilities | None = None
    pricing: ModelPricing | None = None
    verified_at: str | None = None
    replacement_model_id: str | None = None
    context_window_tokens: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    retirement_date: str | None = None

    def __setstate__(self, state: list[Any]) -> None:
        _restore_catalog_fields(self, state)

    def __post_init__(self) -> None:
        provider = self.provider.strip()
        model_id = self.model_id.strip()
        if not provider or not model_id:
            raise ValidationError(
                "Model catalog provider and model_id must be non-empty."
            )
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "model_id", model_id)
        for field_name in ("aliases", "recommended_for", "regions", "source_urls"):
            original = getattr(self, field_name)
            if isinstance(original, str):
                raise ValidationError(
                    f"ModelCatalogEntry.{field_name} must be a sequence, not a string."
                )
            values = tuple(original)
            if len(values) != len(set(values)):
                raise ValidationError(
                    f"ModelCatalogEntry.{field_name} cannot contain duplicates."
                )
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValidationError(
                    f"ModelCatalogEntry.{field_name} must contain non-empty strings."
                )
            object.__setattr__(self, field_name, values)
        for name in ("context_window_tokens", "max_input_tokens", "max_output_tokens"):
            limit = getattr(self, name)
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValidationError(f"ModelCatalogEntry.{name} must be a positive integer.")
        if self.context_window_tokens is not None and any(
            limit is not None and limit > self.context_window_tokens
            for limit in (self.max_input_tokens, self.max_output_tokens)
        ):
            raise ValidationError("Model token limits cannot exceed the combined context window.")
        if model_id in self.aliases:
            raise ValidationError("A canonical model_id cannot also be its own alias.")
        if self.api_surface not in _MODEL_API_SURFACES:
            raise ValidationError(
                f'Unsupported model api_surface "{self.api_surface}".'
            )
        if self.availability not in _MODEL_AVAILABILITIES:
            raise ValidationError(
                f'Unsupported model availability "{self.availability}".'
            )
        if self.support_evidence not in _MODEL_SUPPORT_EVIDENCE:
            raise ValidationError(
                f'Unsupported model support_evidence "{self.support_evidence}".'
            )
        invalid_recommendations = set(self.recommended_for) - _RECOMMENDED_USES
        if invalid_recommendations:
            raise ValidationError(
                f"Unsupported recommended_for values: {sorted(invalid_recommendations)}."
            )
        _validate_rate("ModelCatalogEntry.cost_per_1k_tokens", self.cost_per_1k_tokens)
        if self.cost_per_1k_tokens is not None and self.pricing is not None:
            raise ValidationError(
                "Use either legacy cost_per_1k_tokens or typed pricing, not both."
            )
        if (
            self.max_tool_calls_per_turn is not None
            and self.max_tool_calls_per_turn < 1
        ):
            raise ValidationError("max_tool_calls_per_turn must be positive when set.")
        if self.verified_at is not None:
            try:
                date.fromisoformat(self.verified_at)
            except ValueError as error:
                raise ValidationError(
                    "verified_at must use ISO YYYY-MM-DD format."
                ) from error
        if self.retirement_date is not None:
            try:
                date.fromisoformat(self.retirement_date)
            except (TypeError, ValueError) as error:
                raise ValidationError(
                    "retirement_date must use ISO YYYY-MM-DD format."
                ) from error
        if self.replacement_model_id == model_id:
            raise ValidationError("replacement_model_id must differ from model_id.")
        if (
            self.capabilities is not None
            and self.structured_output is not None
            and self.capabilities.structured_output != self.structured_output
        ):
            raise ValidationError(
                "structured_output conflicts with capabilities.structured_output."
            )
        if (
            self.capabilities is not None
            and self.parallel_tool_calls is not None
            and self.capabilities.parallel_tool_calls != self.parallel_tool_calls
        ):
            raise ValidationError(
                "parallel_tool_calls conflicts with capabilities.parallel_tool_calls."
            )


class ModelCatalog:
    def __init__(self, entries: Iterable[ModelCatalogEntry]) -> None:
        copied_entries = tuple(deepcopy(tuple(entries)))
        index: dict[tuple[str, str], ModelCatalogEntry] = {}
        for entry in copied_entries:
            if not isinstance(entry, ModelCatalogEntry):
                raise ValidationError(
                    "ModelCatalog entries must be ModelCatalogEntry instances."
                )
            for identifier in (entry.model_id, *entry.aliases):
                key = (entry.provider, identifier)
                if key in index:
                    existing = index[key]
                    raise ValidationError(
                        f'Catalog identifier collision for "{entry.provider}/{identifier}" '
                        f'between "{existing.model_id}" and "{entry.model_id}".'
                    )
                index[key] = entry
        self._entries = copied_entries
        self._index = index

    def find(
        self, provider: CatalogProviderId, model_id: str
    ) -> ModelCatalogEntry | None:
        entry = self._index.get((provider, model_id))
        return deepcopy(entry) if entry is not None else None

    def list(self) -> list[ModelCatalogEntry]:
        return list(deepcopy(self._entries))


def create_model_catalog(entries: Iterable[ModelCatalogEntry]) -> ModelCatalog:
    return ModelCatalog(entries)


_VERIFIED_AT = "2026-12-16"
_OPENAI_DEPRECATIONS = ("https://developers.openai.com/api/docs/deprecations",)
_VERTEX_LIFECYCLE = ("https://docs.cloud.google.com/gemini/platform/models/model-versions",)
_VERTEX_RELEASES = ("https://docs.cloud.google.com/vertex-ai/generative-ai/docs/release-notes",)
_OPENAI_MODELS = ("https://developers.openai.com/api/docs/models",)
_AZURE_MODELS = (
    "https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure",
    "https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule",
)
_ANTHROPIC_MODELS = ("https://platform.claude.com/docs/en/models/overview",)
_ANTHROPIC_PRICING = "https://platform.claude.com/docs/en/about-claude/pricing"
_GEMINI_MODELS = ("https://ai.google.dev/gemini-api/docs/models",)
_GEMINI_LIFECYCLE = (
    "https://ai.google.dev/gemini-api/docs/models",
    "https://ai.google.dev/gemini-api/docs/deprecations",
)
_GEMINI_PRICING = "https://aistudio.google.com/docs/pricing"
_VERTEX_MODELS = ("https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models",)
_QWEN_MODELS = (
    "https://help.aliyun.com/en/model-studio/models",
    "https://www.alibabacloud.com/help/en/model-studio/newly-released-models",
)
_QWEN_EMBEDDINGS = ("https://help.aliyun.com/en/model-studio/embedding",)
_QWEN_RERANK = ("https://help.aliyun.com/en/model-studio/embedding-rerank-model/",)
_KIMI_MODELS = ("https://www.kimi.ai/help/kimi-api/api-troubleshooting",)
_DEEPSEEK_MODELS = ("https://api-docs.deepseek.com/quick_start/pricing",)
_META_MODELS = ("https://dev.meta.ai/docs/models",)
_BEDROCK_MODELS = (
    "https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards-anthropic.html",
)


def _capabilities(
    *,
    streaming: bool = False,
    tools: bool = False,
    structured_output: bool = False,
    json_mode: bool = False,
    tool_choice: bool = False,
    parallel_tool_calls: bool = False,
    vision: bool = False,
    files: bool = False,
    audio_input: bool = False,
    audio_output: bool = False,
    embeddings: bool = False,
    reasoning: bool = False,
    web_search: bool = False,
    realtime: bool = False,
    realtime_audio_input: bool = False,
    realtime_audio_output: bool = False,
    realtime_tools: bool = False,
    realtime_browser_tokens: bool = False,
) -> ModelCapabilities:
    return ModelCapabilities(
        streaming=streaming,
        tools=tools,
        structured_output=structured_output,
        json_mode=json_mode,
        tool_choice=tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        vision=vision,
        files=files,
        audio_input=audio_input,
        audio_output=audio_output,
        embeddings=embeddings,
        reasoning=reasoning,
        web_search=web_search,
        realtime=realtime,
        realtime_audio_input=realtime_audio_input,
        realtime_audio_output=realtime_audio_output,
        realtime_tools=realtime_tools,
        realtime_browser_tokens=realtime_browser_tokens,
    )


_OPENAI_LANGUAGE = _capabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    parallel_tool_calls=True,
    vision=True,
    files=True,
    reasoning=True,
)
_ANTHROPIC_LANGUAGE = _capabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    parallel_tool_calls=True,
    vision=True,
    files=True,
    reasoning=True,
)
_GEMINI_LANGUAGE = _capabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    vision=True,
    files=True,
    audio_input=True,
    embeddings=True,
    reasoning=True,
)
_QWEN_LANGUAGE = _capabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    vision=True,
    reasoning=True,
)
_KIMI_LANGUAGE = _capabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    vision=True,
    reasoning=True,
)
_DEEPSEEK_LANGUAGE = _capabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    reasoning=True,
)
_META_LANGUAGE = _capabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    parallel_tool_calls=True,
    vision=True,
    files=True,
    reasoning=True,
)
_LOCAL_LANGUAGE = _capabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    vision=True,
    reasoning=True,
)
_IMAGE = _capabilities(vision=True)
_EMBEDDING = _capabilities(embeddings=True)
_TRANSCRIPTION = _capabilities(audio_input=True)
_SPEECH = _capabilities(audio_output=True)
_REALTIME = _capabilities(
    streaming=True,
    tools=True,
    audio_input=True,
    audio_output=True,
    realtime=True,
    realtime_audio_input=True,
    realtime_audio_output=True,
    realtime_tools=True,
)
_VERTEX_LIVE = replace(_REALTIME, streaming=False, tools=False, vision=True, reasoning=True)
_GEMINI_LIVE = replace(_VERTEX_LIVE, realtime_browser_tokens=True)
_VIDEO = _capabilities(vision=True)


def _entry(
    provider: CatalogProviderId,
    model_id: str,
    *,
    aliases: Sequence[str] = (),
    recommended_for: Sequence[RecommendedUse] = (),
    api_surface: ModelApiSurface = "language",
    availability: ModelAvailability = "stable",
    regions: Sequence[str] = (),
    support_evidence: ModelSupportEvidence = "catalog-only",
    source_urls: Sequence[str],
    capabilities: ModelCapabilities,
    pricing: ModelPricing | None = None,
    replacement_model_id: str | None = None,
    max_tool_calls_per_turn: int | None = None,
    parallel_tool_calls: bool | None = None,
    structured_output: bool | None = None,
    context_window_tokens: int | None = None,
    max_input_tokens: int | None = None,
    max_output_tokens: int | None = None,
    verified_at: str = _VERIFIED_AT,
) -> ModelCatalogEntry:
    return ModelCatalogEntry(
        provider=provider,
        model_id=model_id,
        aliases=aliases,
        recommended_for=recommended_for,
        api_surface=api_surface,
        availability=availability,
        regions=regions,
        support_evidence=support_evidence,
        source_urls=source_urls,
        max_tool_calls_per_turn=max_tool_calls_per_turn,
        parallel_tool_calls=parallel_tool_calls,
        structured_output=structured_output,
        capabilities=capabilities,
        pricing=pricing,
        verified_at=verified_at,
        replacement_model_id=replacement_model_id,
        context_window_tokens=context_window_tokens,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
    )


def _usd(
    input_rate: float,
    output_rate: float,
    source_url: str,
    *,
    effective_from: str | None = None,
    effective_until: str | None = None,
) -> ModelPricing:
    return ModelPricing(
        currency="USD",
        source_url=source_url,
        input_per_1m_tokens=input_rate,
        output_per_1m_tokens=output_rate,
        effective_from=effective_from,
        effective_until=effective_until,
    )


def _flash_pricing(effective_from: str, billed_model: str) -> ModelPricing:
    source = f"{_GEMINI_PRICING}#{billed_model}"
    return ModelPricing(
        currency="USD", source_url=source, input_per_1m_tokens=0.75,
        output_per_1m_tokens=3.75, cached_input_per_1m_tokens=0.075,
        effective_from=effective_from, effective_until="2026-12-31",
        next_pricing=ModelPricing(
            currency="USD", source_url=source, input_per_1m_tokens=1.50,
            output_per_1m_tokens=7.50, cached_input_per_1m_tokens=0.15,
            effective_from="2027-01-01",
        ),
    )


def _gemini_december_media() -> Iterable[ModelCatalogEntry]:
    for model_id, live in (("gemini-transcribe-1", False), ("gemini-transcribe-live-1", True)):
        url = f"https://aistudio.google.com/docs/models/{model_id}"
        yield _entry(
            "gemini", model_id, api_surface="realtime" if live else "transcription",
            verified_at="2026-12-16", support_evidence="offline-contract", source_urls=(url,),
            recommended_for=("audio", "realtime") if live else ("audio",),
            capabilities=replace(_TRANSCRIPTION, realtime=live, realtime_audio_input=live, realtime_browser_tokens=live),
            max_input_tokens=32_768 if live else 1_048_576, max_output_tokens=8_192 if live else 262_144,
            pricing=_usd(2.50, 15, url, effective_from="2026-12-10") if live else
                    _usd(1.25, 7.50, url, effective_from="2026-12-10"),
        )
    yield _entry(
        "gemini", "lyria-4", api_surface="media", recommended_for=("audio",),
        verified_at="2026-12-16", support_evidence="offline-contract",
        capabilities=replace(_SPEECH, audio_input=True),
        source_urls=("https://aistudio.google.com/docs/models/lyria-4",),
    )
    for host in ("gemini", "vertex"):
        yield _entry(
            host, "gemini-nano-banana-3", api_surface="image", recommended_for=("vision",),
            verified_at="2026-12-16", support_evidence="offline-contract", capabilities=_IMAGE,
            max_input_tokens=131_072, max_output_tokens=65_536,
            source_urls=("https://aistudio.google.com/docs/models/gemini-nano-banana-3",)
            if host == "gemini" else ("https://docs.cloud.google.com/gemini/platform/models/model-versions",),
        )
        yield _entry(
            host, "gemini-omni-1.2-flash", api_surface="interactions", recommended_for=("vision",),
            verified_at="2026-12-16", support_evidence="offline-contract", capabilities=_VIDEO,
            max_input_tokens=131_072, max_output_tokens=65_536,
            source_urls=("https://aistudio.google.com/docs/models/gemini-omni-flash",)
            if host == "gemini" else ("https://docs.cloud.google.com/gemini/platform/models/model-versions",),
        )


def _december_model_refresh() -> Iterable[ModelCatalogEntry]:
    verified = "2026-12-08"
    input_rate: float
    output_rate: float
    for provider, model_id, input_rate, output_rate, cached_rate, effective_from in (
        ("openai", "gpt-6.1-terra", 1, 5, 0.05, "2026-10-26"),
        ("openai", "gpt-6.3-astra", 8, 40, 0.4, "2026-12-11"),
        ("openai", "gpt-6.2-astra", 8, 40, 0.4, "2026-11-17"),
        ("openai", "gpt-6.2-sol", 2, 10, 0.1, "2026-11-17"),
        ("openrouter", "openai/gpt-6.2-sol", 2, 10, 0.1, "2026-12-03"),
    ):
        routed = provider == "openrouter"
        astra63 = model_id == "gpt-6.3-astra"
        source = (
            f"https://openrouter.ai/api/v1/models/{model_id}/endpoints"
            if routed
            else f"https://developers.openai.com/api/docs/models/{model_id}"
        )
        capabilities = (
            replace(
                _OPENAI_LANGUAGE,
                parallel_tool_calls=False,
                files=False,
                web_search=True,
            )
            if routed
            else replace(_OPENAI_LANGUAGE, web_search=True, audio_input=astra63)
        )
        yield _entry(
            provider,
            model_id,
            source_urls=(source,),
            verified_at="2026-12-16" if model_id == "gpt-6.1-terra" else "2026-12-12" if astra63 else verified,
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=capabilities,
            support_evidence="offline-contract",
            context_window_tokens=1_050_000,
            max_output_tokens=128_000,
            max_input_tokens=None if routed else 922_000,
            pricing=ModelPricing(
                currency="USD",
                source_url=source
                if routed
                else "https://developers.openai.com/api/docs/pricing",
                input_per_1m_tokens=input_rate,
                output_per_1m_tokens=output_rate,
                cached_input_per_1m_tokens=cached_rate,
                cache_write_per_1m_tokens=input_rate * 1.25,
                long_context_threshold_tokens=272_000,
                long_context_input_per_1m_tokens=input_rate * 2,
                long_context_output_per_1m_tokens=output_rate * 1.5,
                effective_from=effective_from,
            ),
        )
    for model_id in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"):
        yield _entry(
            "azure-openai", model_id, source_urls=_AZURE_MODELS,
            verified_at="2026-12-16", support_evidence="offline-contract",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=replace(_OPENAI_LANGUAGE, files=False),
            context_window_tokens=1_050_000, max_input_tokens=922_000, max_output_tokens=128_000,
        )
    for model_id in ("claude-fable-5-2", "claude-mythos-5-2"):
        yield _entry(
            "anthropic", model_id, source_urls=(*_ANTHROPIC_MODELS, _ANTHROPIC_PRICING),
            verified_at="2026-12-16", support_evidence="offline-contract",
            availability="limited" if model_id == "claude-mythos-5-2" else "stable",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=_ANTHROPIC_LANGUAGE, context_window_tokens=1_000_000, max_output_tokens=128_000,
            pricing=ModelPricing(currency="USD", source_url=_ANTHROPIC_PRICING,
                                 input_per_1m_tokens=8, output_per_1m_tokens=40, effective_from="2026-11-09"),
        )
    yield _entry(
        "openai", "gpt-live-1.1", api_surface="live", recommended_for=("audio", "realtime"),
        capabilities=_REALTIME, source_urls=("https://developers.openai.com/api/docs/guides/live",),
        verified_at="2026-12-16", support_evidence="offline-contract",
    )
    for model_id in ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare"):
        yield _entry(
            "openai", model_id, api_surface="image", recommended_for=("vision",),
            capabilities=_IMAGE, source_urls=("https://developers.openai.com/api/docs/guides/image-generation",),
            verified_at="2026-12-16", support_evidence="offline-contract",
        )
    for model_id, input_rate, output_rate, cached_rate, effective in (
        ("gemini-4-carbon", 4, 20, 0.2, "2026-12-01"),
        ("gemini-4-argon", 4, 20, 0.2, "2026-12-01"),
        ("gemini-4-hydrogen", 1.5, 7.5, 0.075, "2026-11-12"),
        ("gemini-4-neon", 3, 15, 0.15, "2026-11-18"),
    ):
        capabilities = replace(
            _GEMINI_LANGUAGE,
            embeddings=False,
            parallel_tool_calls=model_id == "gemini-4-neon",
        )
        deprecated = model_id == "gemini-4-argon"
        context_window = None if deprecated else 1_048_576
        max_output = {
            "gemini-4-carbon": 1_048_576,
            "gemini-4-hydrogen": 1_048_576,
            "gemini-4-neon": 1_048_576,
        }.get(model_id)
        sources: tuple[str, ...] = (
            f"https://aistudio.google.com/docs/models/{model_id}"
            if model_id in {"gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen"}
            else "https://aistudio.google.com/docs/thinking",
        )
        if deprecated:
            sources += (
                "https://aistudio.google.com/docs/deprecations#gemini-4-models",
            )
        yield _entry(
            "gemini",
            model_id,
            capabilities=capabilities,
            verified_at="2026-12-16" if model_id in ("gemini-4-carbon", "gemini-4-argon") else verified,
            recommended_for=("chat", "reasoning", "tools", "vision"),
            support_evidence="offline-contract",
            source_urls=sources,
            context_window_tokens=context_window,
            max_output_tokens=max_output,
            availability="deprecated" if deprecated else "stable",
            replacement_model_id="gemini-4-carbon" if deprecated else None,
            pricing=ModelPricing(
                currency="USD",
                source_url=f"https://aistudio.google.com/docs/pricing#{model_id}",
                input_per_1m_tokens=input_rate,
                output_per_1m_tokens=output_rate,
                cached_input_per_1m_tokens=cached_rate,
                effective_from=effective,
            ),
        )
        yield _entry(
            "vertex",
            model_id,
            capabilities=capabilities,
            verified_at="2026-12-16" if model_id == "gemini-4-carbon" else verified,
            recommended_for=("chat", "reasoning", "tools", "vision"),
            regions=("global", "us", "eu"),
            support_evidence="offline-contract",
            context_window_tokens=context_window,
            max_output_tokens=max_output,
            source_urls=_VERTEX_MODELS
            if model_id == "gemini-4-argon"
            else (
                f"https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/{model_id}",
            ),
        )
    for model_id in ("gemini-4-live", "gemini-4-live-translate", "gemini-live-1", "gemini-live-duplex-1"):
        duplex = model_id == "gemini-live-duplex-1"
        translate = model_id.endswith("-translate")
        yield _entry(
            "gemini",
            model_id,
            api_surface="realtime",
            verified_at=verified if model_id.startswith("gemini-4-") else "2026-12-16",
            recommended_for=("audio", "realtime", "translation")
            if translate
            else ("audio", "realtime"),
            capabilities=replace(
                _REALTIME,
                streaming=False,
                tools=not translate,
                realtime_tools=not translate,
                web_search=not translate,
                reasoning=not translate,
                vision=not translate,
                realtime_browser_tokens=not duplex,
            ),
            source_urls=("https://aistudio.google.com/docs/live-api/duplex",) if duplex else ("https://aistudio.google.com/docs/live-api", *_GEMINI_MODELS),
            support_evidence="offline-contract",
        )
    yield from _gemini_december_media()
    for model_id in ("qwen4-max", "qwen4-max-preview"):
        retired = model_id == "qwen4-max-preview"
        yield _entry(
            "qwen",
            model_id,
            verified_at=verified,
            support_evidence="offline-contract",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=replace(
                _QWEN_LANGUAGE, parallel_tool_calls=True, files=True, web_search=True
            ),
            max_output_tokens=393_216 if retired else 262_144,
            availability="retired" if retired else "stable",
            replacement_model_id="qwen4-max" if retired else None,
            source_urls=(
                "https://docs.qwencloud.com/developer-guides/getting-started/latest-model",
                "https://docs.qwencloud.com/api-reference/chat/openai-chat",
            ),
        )


_JANUARY_VERIFIED_AT = "2027-01-01"
_OPENAI_PRICING = "https://developers.openai.com/api/docs/pricing"
_QWEN_LIFECYCLE = "https://www.alibabacloud.com/help/en/model-studio/model-depreciation"
_META_PRICING = "https://dev.meta.ai/docs/pricing-rate-limits"


def _january_model_refresh() -> Iterable[ModelCatalogEntry]:
    general: tuple[RecommendedUse, ...] = ("chat", "reasoning", "tools", "vision")

    def entry(provider: str, model_id: str, **options: Any) -> ModelCatalogEntry:
        options.setdefault("support_evidence", "offline-contract")
        return _entry(provider, model_id, verified_at=_JANUARY_VERIFIED_AT, **options)

    gpt6_limits = {"context_window_tokens": 1_050_000, "max_input_tokens": 922_000, "max_output_tokens": 128_000}
    yield entry(
        "openai", "gpt-6.2-cyber", availability="limited",
        recommended_for=("reasoning",),
        source_urls=("https://developers.openai.com/api/docs/models/gpt-6.2-cyber",),
        capabilities=_capabilities(streaming=True, structured_output=True, json_mode=True, reasoning=True),
        pricing=ModelPricing(
            "USD", _OPENAI_PRICING, 40, 200, 2, effective_from="2026-12-21",
            long_context_threshold_tokens=272_000, long_context_input_per_1m_tokens=80,
            long_context_output_per_1m_tokens=300, cache_write_per_1m_tokens=50,
        ),
        **gpt6_limits,
    )
    # These configurations publish only promotional rates, so pricing stays unset.
    for model_id, anchor in (
        ("gpt-6.3-astra-healthcare", "healthcare"), ("gpt-6.3-astra-law", "legal"), ("gpt-6.2-astra-law", "legal"),
    ):
        yield entry(
            "openai", model_id, availability="limited", recommended_for=general,
            source_urls=(f"{_OPENAI_PRICING}#{anchor}-model-configurations",),
            capabilities=replace(_OPENAI_LANGUAGE, web_search=True),
        )
    yield entry(
        "openai", "gpt-live-1.2", api_surface="live", recommended_for=("audio", "realtime"),
        capabilities=_REALTIME, source_urls=("https://developers.openai.com/api/docs/models/gpt-live-1.2",),
    )
    for model_id, rate in (("text-embedding-3-small", 0.02), ("text-embedding-3-large", 0.13)):
        source = f"https://developers.openai.com/api/docs/models/{model_id}"
        yield entry(
            "openai", model_id, api_surface="embedding", recommended_for=("embedding", "retrieval"),
            support_evidence="catalog-only", capabilities=_EMBEDDING, source_urls=(source,),
            pricing=ModelPricing("USD", source, rate),
        )
    yield entry(
        "azure-openai", "gpt-image-2.6-flare", api_surface="image", recommended_for=("vision",),
        capabilities=_IMAGE, source_urls=_AZURE_MODELS,
    )
    for page, input_rate, output_rate, cached, write in (
        ("opus-5-6", 4, 20, 0.20, 5), ("sonnet-5-6", 2, 10, 0.10, 2.5),
    ):
        yield entry(
            "anthropic", f"claude-{page}", recommended_for=general,
            source_urls=(f"https://platform.claude.com/docs/en/models/{page}/overview",),
            capabilities=_ANTHROPIC_LANGUAGE, context_window_tokens=1_000_000, max_output_tokens=128_000,
            pricing=ModelPricing(
                "USD", _ANTHROPIC_PRICING, input_rate, output_rate, cached,
                effective_from="2026-12-21", cache_write_per_1m_tokens=write,
            ),
        )
    helium = replace(_GEMINI_LANGUAGE, embeddings=False, parallel_tool_calls=True)
    yield entry(
        "gemini", "gemini-helium", recommended_for=general, capabilities=helium,
        source_urls=("https://aistudio.google.com/docs/models/gemini-helium",),
        context_window_tokens=1_048_576, max_output_tokens=1_048_576,
        pricing=ModelPricing("USD", f"{_GEMINI_PRICING}#gemini-helium", 1.5, 7.5, 0.075, effective_from="2026-12-18"),
    )
    yield entry(
        "vertex", "gemini-helium", recommended_for=general, capabilities=helium, regions=("global", "us"),
        source_urls=("https://docs.cloud.google.com/gemini/platform/models/guides/gemini-helium",),
        context_window_tokens=1_048_576, max_output_tokens=1_048_576,
    )
    yield entry(
        "vertex", "gemini-4-live-translate", api_surface="realtime", regions=("global",),
        recommended_for=("audio", "realtime", "translation"),
        capabilities=replace(_VERTEX_LIVE, realtime_tools=False, vision=False, reasoning=False),
        source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/4-live-translate",),
        max_input_tokens=16_384, max_output_tokens=32_768,
    )
    for model_id, anchor, rate, limit in (
        ("gemini-embedding-2", "gemini-embedding-2", 0.20, 8_192),
        ("gemini-embedding-001", "gemini-embedding", 0.15, 2_048),
    ):
        yield entry(
            "gemini", model_id, api_surface="embedding", recommended_for=("embedding", "retrieval"),
            support_evidence="catalog-only", capabilities=_EMBEDDING, max_input_tokens=limit,
            source_urls=("https://ai.google.dev/gemini-api/docs/embeddings",),
            replacement_model_id="gemini-embedding-2" if model_id == "gemini-embedding-001" else None,
            pricing=ModelPricing("USD", f"{_GEMINI_PRICING}#{anchor}", rate),
        )
    kimi_source = "https://platform.kimi.ai/docs/guide/kimi-k3-2-flash-quickstart"
    yield entry(
        "kimi", "kimi-k3.2-flash", recommended_for=("speed", "reasoning", "tools", "vision"),
        source_urls=(kimi_source,), context_window_tokens=1_048_576,
        capabilities=replace(_KIMI_LANGUAGE, parallel_tool_calls=True, files=True),
        pricing=ModelPricing("USD", kimi_source, 0.30, 1.20, 0.006),
    )
    yield entry(
        "qwen", "qwen4-35b-a3b", recommended_for=general,
        source_urls=("https://www.alibabacloud.com/help/en/model-studio/qwen4-35b-a3b",),
        capabilities=replace(_QWEN_LANGUAGE, parallel_tool_calls=True, files=True, web_search=True),
        context_window_tokens=1_000_000, max_output_tokens=262_144,
    )
    muse = replace(_META_LANGUAGE, audio_input=True, web_search=True)
    yield entry(
        "meta", "muse-wonder-1.0", availability="preview", recommended_for=general, capabilities=muse,
        source_urls=("https://dev.meta.ai/docs/muse-wonder",), context_window_tokens=1_048_576,
        pricing=ModelPricing("USD", _META_PRICING, 4, 20, 0.20),
    )
    for model_id, pricing in (
        ("muse-ember-1.1", ModelPricing("USD", _META_PRICING, 0.07, 0.35, 0.002)),
        ("muse-ember-1.0", ModelPricing(
            "USD", _META_PRICING, 0.10, 0.50, 0.004, long_context_threshold_tokens=200_000,
            long_context_input_per_1m_tokens=0.30, long_context_output_per_1m_tokens=1.50,
        )),
    ):
        yield entry(
            "meta", model_id, recommended_for=("speed", "tools", "vision"), capabilities=muse,
            source_urls=("https://dev.meta.ai/docs/muse-ember",), pricing=pricing,
            context_window_tokens=1_048_576, max_output_tokens=524_288,
        )


def _profiled_text_models() -> Iterable[ModelCatalogEntry]:
    common: dict[str, Any] = {
        "verified_at": _JANUARY_VERIFIED_AT, "support_evidence": "offline-contract",
        "recommended_for": ("chat", "reasoning", "tools", "vision"),
    }
    gpt6_limits: dict[str, Any] = {"context_window_tokens": 1_050_000, "max_input_tokens": 922_000, "max_output_tokens": 128_000}
    yield _entry(
        "openai", "gpt-6-cyber", availability="limited",
        source_urls=("https://developers.openai.com/api/docs/models/gpt-6-cyber",),
        capabilities=replace(_OPENAI_LANGUAGE, web_search=True),
        pricing=ModelPricing(
            "USD", _OPENAI_PRICING, 20, 100, 2, effective_from="2026-11-05",
            long_context_threshold_tokens=272_000, long_context_input_per_1m_tokens=40,
            long_context_output_per_1m_tokens=150, cache_write_per_1m_tokens=25,
        ),
        **common, **gpt6_limits,
    )
    for model_id in ("gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra"):
        yield _entry(
            "azure-openai", model_id, capabilities=replace(_OPENAI_LANGUAGE, files=False),
            source_urls=(*_AZURE_MODELS, "https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/reasoning"),
            **common, **gpt6_limits,
        )
    for page, regions in (
        ("4-argon", ("global", "us", "eu")), ("4-carbon", ("global", "us")),
        ("4-neon", ("global", "us", "eu")), ("helium", ("global", "us")),
    ):
        yield _entry(
            "vertex", f"gemini-{page}-cyber-permissive", availability="limited", regions=regions,
            capabilities=_GEMINI_LANGUAGE,
            source_urls=(f"https://docs.cloud.google.com/gemini/platform/models/gemini/{page}",),
            **common,
        )


# Retirement dates as published by each host, in the host's own calendar.
_RETIREMENT_DATES: dict[str, dict[str, tuple[str, ...]]] = {
    "openai": {
        "2026-10-23": ("gpt-image-1",),
        "2026-12-01": ("gpt-image-1.5",),
        "2027-01-14": ("gpt-4o-mini",),
        "2027-01-20": ("gpt-realtime",),
        "2027-02-10": ("gpt-image-2",),
        "2027-04-01": ("gpt-5.4-nano",),
        "2027-06-01": ("gpt-realtime-2", "gpt-live-1"),
    },
    "azure-openai": {
        "2027-01-20": ("gpt-realtime-2",),
        "2027-03-01": ("gpt-image-1.5", "gpt-image-2"),
        "2027-09-02": ("gpt-5.4",),
        "2027-09-21": ("gpt-5.4-mini", "gpt-5.4-nano"),
        "2027-10-26": ("gpt-5.5", "gpt-6.1-terra"),
        "2027-11-04": ("gpt-image-2.6-flare",),
        "2028-01-11": ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-astra"),
        "2028-02-09": ("text-embedding-3-large", "text-embedding-3-small"),
        "2028-03-11": ("gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"),
    },
    "gemini": {
        "2026-05-25": ("gemini-3.1-flash-lite-preview",),
        "2026-06-25": ("gemini-3.1-flash-image-preview", "gemini-3-pro-image-preview"),
        "2026-10-22": ("veo-3.1-generate-preview", "veo-3.1-fast-generate-preview", "gemini-omni-flash-preview"),
        "2026-12-01": ("gemini-2.5-pro", "gemini-2.5-flash"),
        "2026-12-10": ("gemini-omni-1.1-flash",),
        "2026-12-15": ("gemini-4-argon",),
        "2027-01-30": ("gemini-3.1-flash-tts-preview",),
        "2027-05-07": ("gemini-3.1-flash-lite",),
        "2028-05-14": ("gemini-embedding-001",),
    },
    "vertex": {
        "2026-10-20": ("gemini-2.5-pro", "gemini-2.5-flash"),
        "2027-01-28": ("gemini-3.6-flash", "gemini-3.7-flash"),
        "2027-03-15": ("gemini-2.5-flash-image",),
        "2027-03-31": ("gemini-live-2.5-flash-native-audio",),
    },
    "qwen": {
        "2026-08-05": ("qwen3.8-max-preview",),
        "2026-10-10": (
            "qwen3-coder-plus", "qwen3-tts-instruct-flash", "qwen3-tts-instruct-flash-2026-01-26",
            "qwen3-asr-flash-2026-02-10",
        ),
        "2026-11-25": ("qwen4-max-preview",),
        "2027-01-19": ("qwen3.5-plus", "qwen3.5-plus-2026-04-20"),
        "2027-03-01": (
            "qwen-plus", "qwen-flash", "qwen3-coder-flash", "qwen3-asr-flash",
            "qwen3-asr-flash-realtime", "qwen3-tts-flash",
        ),
    },
    "deepseek": {"2026-07-24": ("deepseek-chat", "deepseek-reasoner")},
    "meta": {"2026-12-16": ("muse-spark-1.2-contributor",)},
}

# Replacements the host recommends outside this catalog stay unset.
_JANUARY_LIFECYCLE: dict[tuple[str, str], tuple[ModelAvailability, str | None]] = {
    ("azure-openai", "gpt-image-1.5"): ("deprecated", "gpt-image-2.6-flare"),
    ("azure-openai", "gpt-image-2"): ("deprecated", "gpt-image-2.6-flare"),
    ("qwen", "qwen3-coder-plus"): ("retired", None),
    ("qwen", "qwen3-tts-instruct-flash"): ("retired", None),
    ("qwen", "qwen3-tts-instruct-flash-2026-01-26"): ("retired", None),
    ("qwen", "qwen3-asr-flash-2026-02-10"): ("retired", None),
    ("qwen", "qwen3.5-plus"): ("deprecated", "qwen3.8-flash"),
    ("qwen", "qwen3.5-plus-2026-04-20"): ("deprecated", "qwen3.8-flash"),
    ("qwen", "qwen-plus"): ("deprecated", "qwen3.7-plus"),
    ("qwen", "qwen-flash"): ("deprecated", "qwen3.8-flash"),
    ("qwen", "qwen3-coder-flash"): ("deprecated", "qwen3.8-flash"),
    ("qwen", "qwen3-asr-flash"): ("deprecated", "qwen-audio-3.1-asr-flash"),
    ("qwen", "qwen3-asr-flash-realtime"): ("deprecated", None),
    ("qwen", "qwen3-tts-flash"): ("deprecated", "qwen-audio-3.1-tts-flash"),
}


def _with_lifecycle(entries: Iterable[ModelCatalogEntry]) -> Iterable[ModelCatalogEntry]:
    dates = {
        (provider, model_id): day
        for provider, schedule in _RETIREMENT_DATES.items()
        for day, model_ids in schedule.items()
        for model_id in model_ids
    }
    for entry in entries:
        key = (entry.provider, entry.model_id)
        if key in _JANUARY_LIFECYCLE:
            availability, replacement = _JANUARY_LIFECYCLE[key]
            sources = tuple(entry.source_urls)
            if entry.provider == "qwen" and _QWEN_LIFECYCLE not in sources:
                sources += (_QWEN_LIFECYCLE,)
            entry = replace(
                entry, availability=availability, replacement_model_id=replacement,
                source_urls=sources, verified_at=_JANUARY_VERIFIED_AT,
            )
        yield replace(entry, retirement_date=dates[key]) if key in dates else entry


_GPT6_LIMITS = {"context_window_tokens": 1_050_000, "max_input_tokens": 922_000, "max_output_tokens": 128_000}
_KIMI_PRICING = "https://platform.kimi.ai/docs/pricing/chat"
_KIMI_CHANGELOG = "https://platform.kimi.ai/docs/platform-changelog"
_DEEPSEEK_PRICING = "https://api-docs.deepseek.com/quick_start/pricing"
_VERTEX_CARDS = "https://docs.cloud.google.com/gemini/platform/models/gemini"
_QWEN_CARDS = "https://www.alibabacloud.com/help/en/model-studio"


def _rates(
    source_url: str, input_rate: float | None = None, output_rate: float | None = None,
    cached: float | None = None, *, write: float | None = None,
    long: tuple[int, float, float] | None = None, **options: Any,
) -> ModelPricing:
    if long is not None:
        options.update(
            long_context_threshold_tokens=long[0],
            long_context_input_per_1m_tokens=long[1],
            long_context_output_per_1m_tokens=long[2],
        )
    return ModelPricing(
        "USD", source_url, input_rate, output_rate, cached, cache_write_per_1m_tokens=write, **options,
    )


def _openai_rates(
    input_rate: float, output_rate: float, cached: float, *, write: float | None = None,
    long: tuple[float, float] | None = None, **options: Any,
) -> ModelPricing:
    return _rates(
        _OPENAI_PRICING, input_rate, output_rate, cached, write=write,
        long=(272_000, *long) if long else None, **options,
    )


def _gemini_rates(anchor: str, *rates: float, **options: Any) -> ModelPricing:
    return _rates(f"{_GEMINI_PRICING}#{anchor}", *rates, **options)


def _openrouter_source(model_id: str) -> str:
    return f"https://openrouter.ai/api/v1/models/{model_id}/endpoints"


def _catalog_completion() -> Iterable[ModelCatalogEntry]:
    general: tuple[RecommendedUse, ...] = ("chat", "reasoning", "tools", "vision")

    def entry(provider: str, model_id: str, **options: Any) -> ModelCatalogEntry:
        # Generic adapter routes keep catalog-only evidence and documented capabilities.
        return _entry(provider, model_id, verified_at=_JANUARY_VERIFIED_AT, **options)

    def openai_card(model_id: str) -> tuple[str]:
        return (f"https://developers.openai.com/api/docs/models/{model_id}",)

    # These configurations publish only promotional rates, so pricing stays unset.
    for model_id in ("gpt-6.2-astra-healthcare", "gpt-6.2-sol-healthcare", "gpt-6.1-terra-healthcare"):
        yield entry(
            "openai", model_id, availability="limited", recommended_for=general, support_evidence="offline-contract",
            source_urls=(f"{_OPENAI_PRICING}#healthcare-model-configurations",),
            capabilities=replace(_OPENAI_LANGUAGE, web_search=True),
        )
    # OpenAI documents only reasoning and tool use for this model, at promotional rates.
    yield entry(
        "openai", "gpt-6-rosalind", availability="limited", recommended_for=("reasoning", "tools"),
        source_urls=(f"{_OPENAI_PRICING}#life-sciences-models", "https://developers.openai.com/api/docs/changelog"),
        capabilities=_capabilities(streaming=True, tools=True, reasoning=True),
    )
    yield entry(
        "openai", "chat-latest", recommended_for=("chat", "tools", "vision"),
        source_urls=openai_card("chat-latest"), capabilities=replace(_OPENAI_LANGUAGE, reasoning=False, web_search=True),
        context_window_tokens=400_000, max_input_tokens=272_000, max_output_tokens=128_000,
        pricing=_openai_rates(5, 30, 0.5),
    )
    yield entry(
        "openai", "gpt-live-transcribe", api_surface="transcription", recommended_for=("audio",),
        source_urls=openai_card("gpt-live-transcribe"), capabilities=_TRANSCRIPTION,
        pricing=_rates(_OPENAI_PRICING, per_minute=0.017),
    )
    banana = "gemini-nano-banana-2.1"
    yield entry(
        "gemini", banana, api_surface="image", recommended_for=("vision",), capabilities=_IMAGE,
        source_urls=(f"https://aistudio.google.com/docs/models/{banana}",),
        max_input_tokens=131_072, max_output_tokens=32_768,
        pricing=_gemini_rates(banana, 1.5, 30, effective_from="2026-10-06"),
    )
    yield entry(
        "vertex", banana, api_surface="image", recommended_for=("vision",), capabilities=_IMAGE,
        regions=("global",), source_urls=(f"{_VERTEX_CARDS}/nano-banana-2-1",),
        context_window_tokens=131_072, max_output_tokens=32_768,
    )
    # Model Studio documents only JSON mode for the hosted Kimi model.
    hosted = replace(_QWEN_LANGUAGE, web_search=True)
    for model_id, card, context, output, schema in (
        ("kimi-k3.1-pro", "kimi-k3-1-pro", 1_048_576, 1_048_576, False),
        ("deepseek-v4.1-flash-1214", "deepseek-v4-1-flash", 1_000_000, 393_216, True),
    ):
        yield entry(
            "qwen", model_id, recommended_for=general, capabilities=replace(hosted, structured_output=schema),
            regions=("cn", "intl", "us", "hk", "jp", "eu"),
            source_urls=(f"{_QWEN_CARDS}/{card}", f"{_QWEN_CARDS}/newly-released-models"),
            context_window_tokens=context, max_output_tokens=output,
        )
    routed = replace(_OPENAI_LANGUAGE, files=False, parallel_tool_calls=False)
    for model_id, context, limit, rates in (
        ("openai/gpt-6.3-astra", 1_050_000, 128_000, _rates(
            _openrouter_source("openai/gpt-6.3-astra"), 8, 40, 0.4, write=10, long=(272_000, 16, 60))),
        ("openai/gpt-6.2-astra", 1_050_000, 128_000, _rates(
            _openrouter_source("openai/gpt-6.2-astra"), 8, 40, 0.4, write=10, long=(272_000, 16, 60))),
        ("anthropic/claude-opus-5.6", 1_000_000, 128_000, _rates(
            _openrouter_source("anthropic/claude-opus-5.6"), 4, 20, 0.2, write=5)),
        ("anthropic/claude-sonnet-5.6", 1_000_000, 128_000, _rates(
            _openrouter_source("anthropic/claude-sonnet-5.6"), 2, 10, 0.1, write=2.5)),
        ("anthropic/claude-fable-5.2", 1_000_000, 128_000, _rates(
            _openrouter_source("anthropic/claude-fable-5.2"), 8, 40, 0.2, write=10)),
        ("google/gemini-helium", 1_048_576, 65_536, _rates(
            _openrouter_source("google/gemini-helium"), 1.5, 7.5, 0.075)),
        ("google/gemini-4-neon", 1_048_576, None, _rates(
            _openrouter_source("google/gemini-4-neon"), 3, 15, 0.15)),
        ("google/gemini-4-carbon", 1_048_576, None, _rates(
            _openrouter_source("google/gemini-4-carbon"), 4, 20, 0.2)),
        ("moonshotai/kimi-k3.2-flash", 1_048_576, None, _rates(
            _openrouter_source("moonshotai/kimi-k3.2-flash"), 0.3, 1.2, 0.006)),
        ("z-ai/glm-5.4", 1_048_576, None, _rates(_openrouter_source("z-ai/glm-5.4"), 1.4, 4.4, 0.26)),
        ("minimax/minimax-m4", 1_048_576, None, _rates(_openrouter_source("minimax/minimax-m4"), 0.8, 3.1, 0.05)),
        ("mistralai/mistral-5-flash", 1_048_576, 262_144, _rates(
            _openrouter_source("mistralai/mistral-5-flash"), 0.168, 0.48, 0.02)),
    ):
        yield entry(
            "openrouter", model_id, recommended_for=general, capabilities=routed,
            source_urls=(_openrouter_source(model_id),), pricing=rates,
            context_window_tokens=context, max_output_tokens=limit,
        )
    for model_id, vision, cloud_rates in (
        ("kimi-k3.2-flash", True, (0.3, 1.2, 0.006)),
        ("glm-5.4", True, (1.4, 4.4, 0.26)),
        ("ergo", False, (1.1, 3.3, 0.033)),
        ("muse-glimmer-1.5", True, None),
        ("mistral-5-flash", False, None),
        ("mistral-5-nano", False, None),
        ("inkling-2-mini", True, None),
    ):
        source = f"https://ollama.com/library/{model_id}"
        local = replace(_LOCAL_LANGUAGE, vision=vision)
        yield entry(
            "ollama", model_id,
            source_urls=(source, "https://docs.ollama.com/capabilities/structured-outputs") if cloud_rates else (source,),
            aliases=(f"{model_id}:cloud",) if cloud_rates else (),
            recommended_for=general if vision else general[:3],
            capabilities=replace(local, structured_output=False, json_mode=False) if cloud_rates else local,
            pricing=_rates(source, *cloud_rates) if cloud_rates else None,
        )
    yield entry(
        "ollama", "embeddinggemma-biomed", api_surface="embedding", recommended_for=("embedding", "retrieval"),
        capabilities=_EMBEDDING, source_urls=("https://ollama.com/library/embeddinggemma-biomed",),
    )


def _completed_fields() -> dict[tuple[str, str], dict[str, Any]]:
    """Prices, limits and lifecycle facts added to existing entries."""
    updates: dict[tuple[str, str], dict[str, Any]] = {}

    def add(provider: str, model_id: str, **changes: Any) -> None:
        updates.setdefault((provider, model_id), {}).update(changes)

    gpt_mid = {"context_window_tokens": 400_000, "max_input_tokens": 272_000, "max_output_tokens": 128_000}
    for model_id, pricing, limits in (
        ("gpt-6-astra", _openai_rates(10, 50, 1, write=12.5, long=(20, 75), effective_from="2026-09-03"), _GPT6_LIMITS),
        ("gpt-5.6-sol", _openai_rates(5, 30, 0.5, write=6.25, long=(10, 45)), _GPT6_LIMITS),
        ("gpt-5.6-terra", _openai_rates(2, 12, 0.2, write=2.5, long=(4, 18)), _GPT6_LIMITS),
        ("gpt-5.6-luna", _openai_rates(0.2, 1.2, 0.02, write=0.25, long=(0.4, 1.8)), _GPT6_LIMITS),
        ("gpt-5.6-cyber", _openai_rates(12.5, 75, 1.25, write=15.625), gpt_mid),
        ("gpt-5.4", _openai_rates(2.5, 15, 0.25, long=(5, 22.5)),
         {"context_window_tokens": 1_050_000, "max_output_tokens": 128_000}),
        ("gpt-5.4-mini", _openai_rates(0.75, 4.5, 0.075), gpt_mid),
        ("gpt-5.4-nano", _openai_rates(0.2, 1.25, 0.02), gpt_mid),
        ("gpt-4o-mini", _openai_rates(0.15, 0.6, 0.075),
         {"context_window_tokens": 128_000, "max_output_tokens": 16_384}),
    ):
        add("openai", model_id, pricing=pricing, **limits)
    for model_id, rate in (
        ("gpt-live-1.2", 0.05), ("gpt-live-1.1", 0.05), ("gpt-live-1", 0.05),
        ("gpt-realtime-translate", 0.034), ("gpt-realtime-whisper", 0.017), ("gpt-transcribe", 0.0045),
    ):
        add("openai", model_id, pricing=_rates(_OPENAI_PRICING, per_minute=rate))
    # Media routes record the rates of their primary modality.
    for model_id in ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare", "gpt-image-2.5-sunburst",
                     "gpt-image-2.5-flare", "gpt-image-2"):
        add("openai", model_id, pricing=_openai_rates(8, 30, 2))
    for model_id in ("gpt-realtime-2.1", "gpt-realtime-2", "gpt-realtime"):
        add("openai", model_id, pricing=_openai_rates(32, 64, 0.4))
    add("openai", "gpt-realtime-2.1-mini", pricing=_openai_rates(10, 20, 0.3))
    for model_id in ("gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.4"):
        add("azure-openai", model_id, **_GPT6_LIMITS)
    for model_id in ("gpt-5.4-mini", "gpt-5.4-nano"):
        add("azure-openai", model_id, **gpt_mid)

    for model_id, input_rate, output_rate, cached in (
        ("kimi-k3.2-flash", 0.3, 1.2, 0.006), ("kimi-k3.1-pro", 2, 10, 0.2),
        ("kimi-k3.1-pro-highspeed", 4, 20, 0.2), ("kimi-k3", 3, 15, 0.3),
    ):
        add("kimi", model_id, max_output_tokens=1_048_576,
            pricing=_rates(_KIMI_PRICING, input_rate, output_rate, cached, write=input_rate))
    add("kimi", "kimi-k2.6", context_window_tokens=262_144, pricing=_rates(_KIMI_PRICING, 0.95, 4, 0.16))
    for model_id in ("kimi-k2.5", "kimi-k2", "moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k"):
        add("kimi", model_id, availability="retired", source=_KIMI_CHANGELOG)

    # Peak rates are the ceiling; off-peak usage costs half.
    for model_id, rates in (
        ("deepseek-flash", (0.3, 1.2, 0.006)), ("deepseek-v4-flash", (0.3, 1.2, 0.006)),
        ("deepseek-v4-flash-vision-exp", (0.3, 1.2, 0.006)), ("deepseek-v4-pro", (1.32, 3.96, 0.044)),
    ):
        add("deepseek", model_id, pricing=_rates(_DEEPSEEK_PRICING, *rates),
            context_window_tokens=1_048_576, max_output_tokens=393_216,
            source="https://api-docs.deepseek.com/api/list-models")

    add("qwen", "qwen4-max", context_window_tokens=1_000_000, max_input_tokens=991_808,
        source=f"{_QWEN_CARDS}/qwen4-max")
    add("vertex", "gemini-embedding-2", regions=("global", "us", "eu"), max_input_tokens=8_192,
        source=f"{_VERTEX_CARDS}/embedding-2")
    add("vertex", "gemini-4-argon", context_window_tokens=1_048_576, source=f"{_VERTEX_CARDS}/4-argon")
    # The output limit stays unset: the adapter does not follow long decodes on these variants.
    for card in ("helium", "4-neon", "4-carbon", "4-argon"):
        add("vertex", f"gemini-{card}-cyber-permissive", context_window_tokens=1_048_576,
            source=f"{_VERTEX_CARDS}/{card}#cyber")

    add("gemini", "gemini-3.1-pro-preview", max_input_tokens=1_048_576, max_output_tokens=65_536,
        pricing=_gemini_rates("gemini-3.1-pro-preview", 2, 12, 0.2, long=(200_000, 4, 18)))
    for model_id in ("gemini-3.1-flash-image", "gemini-3.1-flash-image-preview"):
        add("gemini", model_id, replacement_model_id="gemini-nano-banana-3",
            source="https://ai.google.dev/gemini-api/docs/deprecations#nano-banana-models")
    add("gemini", "gemini-3.1-flash-image", availability="deprecated")
    for model_id, anchor, rate in (
        ("lyria-4", "lyria-4", 0.10), ("lyria-3.5", "lyria-3-5", 0.08),
        ("lyria-3-pro-preview", "lyria-3", 0.08), ("lyria-3-clip-preview", "lyria-3", 0.04),
    ):
        add("gemini", model_id, pricing=_gemini_rates(anchor, per_request=rate))
    add("gemini", "gemini-live-duplex-1", pricing=_gemini_rates(
        "gemini-live-duplex-1", 1.5, 7.5, 0.075, per_minute=0.09, effective_from="2026-12-16"))
    add("gemini", "gemini-live-1", pricing=_gemini_rates("gemini-live-1", 3, 12, 0.15, effective_from="2026-12-16"),
        max_input_tokens=131_072, max_output_tokens=65_536)
    add("gemini", "gemini-4-live", max_input_tokens=131_072, max_output_tokens=65_536)
    add("gemini", "gemini-4-live-translate", max_input_tokens=16_384, max_output_tokens=32_768)
    for model_id, anchor, input_rate, output_rate in (
        ("gemini-4-live", "gemini-4-live", 3, 12),
        ("gemini-3.8-live", "gemini-3.8-live", 3, 12),
        ("gemini-3.8-live-extended-thinking", "gemini-3.8-live", 3, 12),
        ("gemini-3.1-flash-live-preview", "gemini-3.8-live", 3, 12),
        ("gemini-4-live-translate", "gemini-4-live-translate", 3.5, 21),
        ("gemini-3.5-live-translate-preview", "gemini-3.5-live-translate-preview", 3.5, 21),
        ("gemini-3.5-transcribe", "gemini-3.5-transcribe", 2, 12),
        ("gemini-3.5-transcribe-live", "gemini-3.5-transcribe-live", 3.5, 21),
        ("gemini-nano-banana-3", "gemini-nano-banana-3", 1.5, 30),
        ("gemini-3.1-flash-image", "gemini-3.1-flash-image", 0.5, 60),
        ("gemini-3.1-flash-lite-image", "gemini-3.1-flash-lite-image", 0.25, 30),
        ("gemini-3-pro-image", "gemini-3-pro-image", 2, 120),
        ("gemini-omni-1.2-flash", "gemini-omni-1.2-flash", 1.5, 12),
        ("gemini-3.1-flash-tts-preview", "gemini-3.1-flash-tts-preview", 1, 20),
    ):
        add("gemini", model_id, pricing=_gemini_rates(anchor, input_rate, output_rate))
    for model_id, output_rate in (("gemini-3.8-flash-tts", 9), ("gemini-3.8-flash-lite-tts", 6)):
        add("gemini", model_id, pricing=_gemini_rates(
            model_id, 0.5, output_rate, effective_until="2026-12-31",
            next_pricing=_gemini_rates(model_id, 1, output_rate * 2, effective_from="2027-01-01"),
        ))

    for model_id, context, output, rates in (
        ("openai/gpt-5.4-mini", 400_000, 128_000, (0.75, 4.5, 0.075)),
        ("openai/gpt-4o-mini", 128_000, 16_384, (0.15, 0.6, 0.075)),
        ("meta/muse-spark-1.2", 1_048_576, None, (1.25, 4.25, 0.15)),
        ("meta/muse-glimmer-30b", 131_072, None, (0.3, 1.2, 0.04)),
    ):
        add("openrouter", model_id, pricing=_rates(_openrouter_source(model_id), *rates),
            context_window_tokens=context, max_output_tokens=output)
    for model_id, input_rate, media_rate in (
        ("google/gemini-nano-banana-3", 1.5, 30), ("google/gemini-3.8-flash-tts", 1, 18),
    ):
        add("openrouter", model_id, pricing=_rates(_openrouter_source(model_id), input_rate, media_rate))
    add("openrouter", "google/lyria-4", pricing=_rates(_openrouter_source("google/lyria-4"), per_request=0.1))

    # Meta bills video per second (0.08), transcription per hour (0.18) and SAM per 1,000 images (2.50).
    meta_units: tuple[tuple[str, dict[str, Any]], ...] = (
        ("muse-image-2.0", {"per_image": 0.01}), ("muse-image-1.0", {"per_image": 0.01}),
        ("sam-3.1", {"per_image": 0.0025}), ("muse-video-2.0", {"per_minute": 4.8}),
        ("muse-voice-transcribe-1.0", {"per_minute": 0.003}), ("muse-realtime-voice-1.0", {"per_minute": 0.02}),
    )
    for model_id, unit in meta_units:
        add("meta", model_id, pricing=_rates(_META_PRICING, **unit))
    return updates


_CLAUDE_CACHE_READ = {
    "claude-fable-5-2": 0.2, "claude-mythos-5-2": 0.2, "claude-fable-5-1": 0.25, "claude-mythos-5-1": 0.25,
    "claude-opus-5-6": 0.2, "claude-opus-5-5": 0.2, "claude-sonnet-5-6": 0.1, "claude-sonnet-5-5": 0.1,
}
_GEMINI_4_TEXT = {"gemini-helium", "gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon"}


def _with_completion(entries: Iterable[ModelCatalogEntry]) -> Iterable[ModelCatalogEntry]:
    updates = _completed_fields()
    for entry in entries:
        changes = dict(updates.get((entry.provider, entry.model_id), {}))
        pricing = entry.pricing
        if (entry.provider == "anthropic" and pricing is not None and pricing.input_per_1m_tokens is not None
                and pricing.cache_write_per_1m_tokens is None):
            base = pricing.input_per_1m_tokens
            legacy = entry.model_id.startswith("claude-haiku-4-5")
            changes.update(
                context_window_tokens=200_000 if legacy else 1_000_000,
                max_output_tokens=64_000 if legacy else 128_000,
                pricing=replace(
                    pricing,
                    cached_input_per_1m_tokens=_CLAUDE_CACHE_READ.get(entry.model_id, round(base * 0.1, 6)),
                    cache_write_per_1m_tokens=round(base * 1.25, 6),
                ),
            )
        if (entry.provider == "gemini" and entry.model_id in _GEMINI_4_TEXT
                and pricing is not None and pricing.input_per_1m_tokens is not None):
            changes["pricing"] = replace(pricing, effective_until="2027-01-11", next_pricing=replace(
                pricing, effective_from="2027-01-12",
                source_url="https://aistudio.google.com/docs/caching#gemini-4-caching-pricing-changes",
                cache_write_per_1m_tokens=round(pricing.input_per_1m_tokens * 1.25, 6),
            ))
        source = changes.pop("source", None)
        if source is not None and source not in entry.source_urls:
            changes["source_urls"] = (*entry.source_urls, source)
        yield replace(entry, verified_at=_JANUARY_VERIFIED_AT, **changes) if changes else entry


default_model_catalog = create_model_catalog(
    _with_completion(_with_lifecycle([
        *_catalog_completion(),
        *platform_entries(_entry, ModelPricing),
        *_january_model_refresh(),
        *_profiled_text_models(),
        *_december_model_refresh(),
        *(
            _entry(
                "openai", model_id,
                recommended_for=("chat", "reasoning", "tools", "vision"),
                capabilities=_OPENAI_LANGUAGE,
                source_urls=(f"https://developers.openai.com/api/docs/models/{model_id}",),
                support_evidence="offline-contract",
                context_window_tokens=1_050_000, max_output_tokens=128_000,
                pricing=ModelPricing(
                    currency="USD", source_url="https://developers.openai.com/api/docs/pricing",
                    input_per_1m_tokens=input_rate, output_per_1m_tokens=output_rate,
                    cached_input_per_1m_tokens=cached_rate, effective_from=launched,
                    cache_write_per_1m_tokens=input_rate * 1.25,
                    long_context_threshold_tokens=272_000,
                    long_context_input_per_1m_tokens=input_rate * 2,
                    long_context_output_per_1m_tokens=output_rate * 1.5,
                ),
            )
            for model_id, input_rate, output_rate, cached_rate, launched in (
                ("gpt-6-sol", 2, 10, 0.20, "2026-09-22"),
                ("gpt-6-luna", 0.10, 0.50, 0.01, "2026-09-22"),
                ("gpt-6.1-sol", 2, 10, 0.10, "2026-09-29"),
            )
        ),
        *(
            _entry(
                "anthropic", model_id,
                recommended_for=("chat", "reasoning", "tools", "vision"),
                capabilities=_ANTHROPIC_LANGUAGE,
                source_urls=(f"https://platform.claude.com/docs/en/models/{page}/overview",),
                support_evidence="offline-contract",
                pricing=ModelPricing(
                    currency="USD", source_url=_ANTHROPIC_PRICING,
                    input_per_1m_tokens=input_rate, output_per_1m_tokens=output_rate,
                    cached_input_per_1m_tokens=input_rate * 0.05, effective_from=launched,
                ),
            )
            for model_id, page, input_rate, output_rate, launched in (
                ("claude-opus-5-5", "opus-5-5", 4, 20, "2026-09-22"),
                ("claude-sonnet-5-5", "sonnet-5-5", 2, 10, "2026-09-28"),
            )
        ),
        _entry(
            "anthropic",
            "claude-haiku-5-5",
            recommended_for=("chat", "reasoning", "speed", "tools", "vision"),
            capabilities=_ANTHROPIC_LANGUAGE,
            source_urls=("https://platform.claude.com/docs/en/models/haiku-5-5/overview",),
            support_evidence="offline-contract",
            pricing=ModelPricing(
                currency="USD",
                source_url="https://platform.claude.com/docs/en/models/haiku-5-5/overview",
                input_per_1m_tokens=0.10,
                output_per_1m_tokens=0.50,
                cached_input_per_1m_tokens=0.01,
                effective_from="2026-10-07",
                long_context_threshold_tokens=100_000,
                long_context_input_per_1m_tokens=0.50,
                long_context_output_per_1m_tokens=2.50,
            ),
        ),
        *(
            _entry(
                "gemini", model_id, api_surface="speech",
                recommended_for=("audio",), capabilities=_SPEECH,
                source_urls=("https://ai.google.dev/gemini-api/docs/generate-content/speech-generation", _GEMINI_PRICING),
                support_evidence="offline-contract",
            )
            for model_id in ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts")
        ),
        _entry(
            "qwen", "qwen3.7-text-rerank", api_surface="rerank",
            recommended_for=("retrieval",), capabilities=_capabilities(), regions=("cn",),
            source_urls=("https://help.aliyun.com/en/model-studio/text-rerank-api",),
            support_evidence="offline-contract",
        ),
        *(
            _entry(
                "vertex", model_id, aliases=(model_id.split("/", 1)[1],),
                availability="retired", regions=("global",),
                capabilities=_capabilities(streaming=True),
                source_urls=("https://docs.cloud.google.com/gemini/platform/models/deprecations/open-models",),
                support_evidence="offline-contract",
            )
            for model_id in (
                "deepseek-ai/deepseek-v3.2-maas", "zai-org/glm-5-maas",
                "moonshotai/kimi-k2-thinking-maas", "minimaxai/minimax-m2-maas",
                "qwen/qwen3-next-80b-a3b-instruct-maas",
            )
        ),
        _entry(
            "vertex", "openai/gpt-oss-120b-maas", aliases=("gpt-oss-120b-maas",),
            availability="stable", regions=("global",),
            recommended_for=("chat", "tools"),
            capabilities=_capabilities(streaming=True, tools=True, structured_output=True, json_mode=True, tool_choice=True),
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/maas/openai/gpt-oss-120b",),
            support_evidence="offline-contract",
        ),
        _entry(
            "vertex", "zai-org/glm-5.2-maas", aliases=("glm-5.2-maas",),
            availability="preview", regions=("global",),
            recommended_for=("chat", "tools"), capabilities=_capabilities(streaming=True, tools=True, structured_output=True, json_mode=True, tool_choice=True),
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/maas/zaiorg/glm-52",),
            support_evidence="offline-contract",
        ),
        _entry(
            "vertex", "veo-3.1-generate-001", api_surface="video",
            availability="stable", regions=("us-central1",),
            recommended_for=("vision",), capabilities=_VIDEO,
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/veo/3-1-generate",),
        ),
        _entry(
            "vertex", "veo-3.1-fast-generate-001", api_surface="video",
            availability="stable", regions=("us-central1",),
            recommended_for=("vision",), capabilities=_VIDEO,
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/veo/3-1-generate",),
        ),
        _entry(
            "vertex", "veo-3.1-lite-generate-001", api_surface="video",
            availability="preview", regions=("us-central1",),
            recommended_for=("vision",), capabilities=_VIDEO,
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/veo/3-1-generate",),
        ),
        _entry(
            "vertex", "gemini-3.1-flash-lite-image", api_surface="image",
            availability="stable", regions=("global",),
            recommended_for=("vision",), capabilities=_IMAGE,
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions",),
        ),
        _entry(
            "vertex", "gemini-2.5-flash-image", api_surface="image",
            availability="deprecated", regions=("global",),
            recommended_for=("vision",), capabilities=_IMAGE,
            source_urls=_VERTEX_LIFECYCLE,
            replacement_model_id="gemini-3.1-flash-lite-image",
        ),
        _entry(
            "vertex", "gemini-2.5-flash-tts", api_surface="speech",
            availability="stable", regions=("global",),
            recommended_for=("audio",), capabilities=_SPEECH,
            source_urls=("https://docs.cloud.google.com/text-to-speech/docs/gemini-tts",),
        ),
        _entry(
            "vertex", "gemini-2.5-pro-tts", api_surface="speech",
            availability="stable", regions=("global",),
            recommended_for=("audio",), capabilities=_SPEECH,
            source_urls=("https://docs.cloud.google.com/text-to-speech/docs/gemini-tts",),
        ),
        _entry(
            "vertex", "gemini-2.5-flash-lite-preview-tts", api_surface="speech",
            availability="preview", regions=("global",),
            recommended_for=("audio",), capabilities=_SPEECH,
            source_urls=("https://docs.cloud.google.com/text-to-speech/docs/gemini-tts",),
        ),
        _entry(
            "vertex", "gemini-3.8-live", api_surface="realtime",
            recommended_for=("audio", "realtime"), capabilities=_VERTEX_LIVE,
            regions=("us", "eu", "us-central1", "asia-south1"),
            source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/3-8-live",),
        ),
        _entry(
            "vertex", "gemini-live-2.5-flash-native-audio",
            api_surface="realtime", recommended_for=("audio", "realtime"),
            capabilities=_VERTEX_LIVE,
            regions=("us-central1", "us-east1", "us-east4", "us-east5", "us-south1",
                     "us-west1", "us-west4", "europe-central2", "europe-north1",
                     "europe-southwest1", "europe-west1", "europe-west4", "europe-west8"),
            source_urls=_VERTEX_LIFECYCLE,
            support_evidence="offline-contract",
            availability="deprecated",
            replacement_model_id="gemini-3.8-live",
        ),
        _entry(
            "vertex", "gemini-embedding-2", api_surface="embedding",
            recommended_for=("embedding", "retrieval"), capabilities=_EMBEDDING,
            regions=("us",),
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/embeddings/get-multimodal-embeddings",),
            support_evidence="offline-contract",
        ),
        _entry(
            "vertex", "google/gemma-4-26b-a4b-it-maas",
            aliases=("gemma-4-26b-a4b-it-maas",),
            availability="preview", regions=("global",),
            recommended_for=("chat", "vision", "tools"),
            capabilities=_capabilities(streaming=True, tools=True, structured_output=True,
                json_mode=True, tool_choice=True, vision=True),
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/maas/google/gemma-4-26b-a4b-it",),
            support_evidence="offline-contract",
        ),
        _entry(
            "openai", "gpt-live-1", api_surface="live",
            recommended_for=("audio", "realtime"), capabilities=_REALTIME,
            source_urls=_OPENAI_DEPRECATIONS,
            support_evidence="offline-contract",
            availability="deprecated",
            replacement_model_id="gpt-live-1.1",
        ),
        _entry(
            "meta", "muse-spark-1.3", api_surface="language",
            recommended_for=("chat", "reasoning", "tools", "vision"), capabilities=replace(_META_LANGUAGE, audio_input=True, web_search=True),
            source_urls=_META_MODELS,
            support_evidence="offline-contract",
            context_window_tokens=1_048_576,
            pricing=ModelPricing("USD", "https://dev.meta.ai/docs/pricing-rate-limits", 1.25, 4.25, 0.15),
        ),
        _entry(
            "openai", "gpt-image-2.5-sunburst", api_surface="image",
            recommended_for=("vision",), capabilities=_IMAGE,
            source_urls=("https://developers.openai.com/api/docs/guides/image-generation",),
            support_evidence="offline-contract",
        ),
        _entry(
            "openai", "gpt-image-2.5-flare", api_surface="image",
            recommended_for=("vision",), capabilities=_IMAGE,
            source_urls=("https://developers.openai.com/api/docs/guides/image-generation",),
            support_evidence="offline-contract",
        ),
        _entry(
            "gemini", "gemini-3.8-live", api_surface="realtime",
            recommended_for=("audio", "realtime"), capabilities=_GEMINI_LIVE,
            source_urls=("https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live",),
            support_evidence="offline-contract",
        ),
        _entry(
            "gemini", "gemini-3.8-live-extended-thinking", api_surface="realtime",
            recommended_for=("audio", "realtime"), capabilities=_GEMINI_LIVE,
            source_urls=("https://ai.google.dev/gemini-api/docs/changelog",),
            support_evidence="offline-contract",
        ),
        _entry(
            "gemini", "lyria-3.5", api_surface="media",
            recommended_for=("audio",), capabilities=_SPEECH,
            source_urls=("https://ai.google.dev/gemini-api/docs/models/lyria-3.5",),
            support_evidence="offline-contract",
        ),

        _entry(
            "deepseek", "deepseek-flash",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=("https://api-docs.deepseek.com/quick_start/pricing/", "https://api-docs.deepseek.com/guides/web_tools/"),
            capabilities=replace(_DEEPSEEK_LANGUAGE, vision=True, files=True, web_search=True, parallel_tool_calls=True),
            verified_at="2026-12-16", support_evidence="offline-contract",
        ),
        _entry(
            "deepseek", "deepseek-v4-flash-vision-exp",
            recommended_for=("reasoning", "tools", "vision"),
            availability="deprecated", replacement_model_id="deepseek-flash",
            source_urls=("https://api-docs.deepseek.com/",),
            capabilities=replace(_DEEPSEEK_LANGUAGE, vision=True, parallel_tool_calls=True),
            support_evidence="offline-contract",
        ),
        _entry(
            "openai",
            "gpt-6-astra",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=_OPENAI_LANGUAGE,
            availability="stable",
            source_urls=("https://developers.openai.com/api/docs/models/gpt-6-astra",),
            context_window_tokens=1_050_000,
            max_output_tokens=128_000,
        ),
        _entry(
            "azure-openai",
            "gpt-6-astra",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=_OPENAI_LANGUAGE,
            availability="stable",
            source_urls=("https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses",),
        ),
        _entry(
            "anthropic",
            "claude-fable-5-1",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=_ANTHROPIC_LANGUAGE,
            availability="stable",
            source_urls=("https://platform.claude.com/docs/en/models/fable-5-1/overview",),
            pricing=_usd(10, 50, "https://platform.claude.com/docs/en/models/fable-5-1/overview"),
        ),
        _entry(
            "anthropic",
            "claude-mythos-5-1",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=_ANTHROPIC_LANGUAGE,
            availability="limited",
            source_urls=("https://platform.claude.com/docs/en/release-notes/overview",),
            pricing=_usd(10, 50, "https://platform.claude.com/docs/en/release-notes/overview"),
        ),
        _entry(
            "gemini",
            "gemini-3.8-flash",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=_GEMINI_LANGUAGE,
            availability="stable",
            source_urls=("https://aistudio.google.com/docs/models/gemini-3.8-flash",),
            verified_at="2026-12-16",
            pricing=_flash_pricing("2026-09-02", "gemini-3.8-flash"),
            max_output_tokens=65_536,
            aliases=("gemini-flash-latest",),
            max_input_tokens=1_048_576,
        ),
        _entry(
            "vertex",
            "gemini-3.8-flash",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=_GEMINI_LANGUAGE,
            availability="stable",
            source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/3-8-flash",),
            max_output_tokens=65_536,
            aliases=("gemini-flash-latest",),
            regions=("global", "us", "eu"),
            context_window_tokens=1_048_576,
        ),
        _entry(
            "vertex", "gemini-3.8-flash-cyber",
            recommended_for=("chat", "reasoning", "vision"),
            capabilities=_capabilities(streaming=True, structured_output=True, json_mode=True, vision=True, files=True, audio_input=True, reasoning=True),
            availability="limited", regions=("global", "us"),
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-8-flash-cyber",),
            support_evidence="offline-contract",
        ),
        ModelCatalogEntry(
            provider="vertex", model_id="gemini-robotics-er-2-preview", verified_at=_VERIFIED_AT,
            availability="preview", regions=("global",),
            capabilities=_capabilities(vision=True, files=True, reasoning=True),
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/gemini-robotics-er", "https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/gemini-robotics-er/spatial"),
            support_evidence="catalog-only",
        ),
        _entry(
            "qwen",
            "qwen3.8-max-0902",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            capabilities=_QWEN_LANGUAGE,
            availability="stable",
            source_urls=("https://www.alibabacloud.com/help/en/model-studio/newly-released-models",),
            aliases=("qwen3.8-max-2026-09-02",),
            regions=("intl",),
        ),
        # OpenAI: aliases are limited to provider-declared moving aliases.
        _entry(
            "openai",
            "gpt-5.6-sol",
            aliases=("gpt-5.6",),
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_OPENAI_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "openai",
            "gpt-5.6-terra",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_OPENAI_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "openai",
            "gpt-5.6-luna",
            recommended_for=("chat", "speed", "tools", "vision"),
            source_urls=_OPENAI_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "openai",
            "gpt-5.6-cyber",
            recommended_for=("reasoning", "tools"),
            availability="limited",
            source_urls=(
                "https://developers.openai.com/api/docs/models/gpt-5.6-cyber",
            ),
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "openai",
            "gpt-5.5",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=("https://developers.openai.com/api/docs/models/gpt-5.5",),
            capabilities=_OPENAI_LANGUAGE,
            pricing=ModelPricing(
                currency="USD", source_url="https://developers.openai.com/api/docs/pricing",
                input_per_1m_tokens=5, output_per_1m_tokens=30, cached_input_per_1m_tokens=0.50,
                long_context_threshold_tokens=272_000, long_context_input_per_1m_tokens=10,
                long_context_output_per_1m_tokens=45,
            ),
            context_window_tokens=1_050_000,
            max_output_tokens=128_000,
        ),
        _entry(
            "openai",
            "gpt-5.4",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_OPENAI_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "openai",
            "gpt-5.4-mini",
            recommended_for=("chat", "tools", "speed"),
            source_urls=_OPENAI_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "openai",
            "gpt-5.4-nano",
            recommended_for=("speed", "tools"),
            source_urls=_OPENAI_DEPRECATIONS,
            capabilities=_OPENAI_LANGUAGE,
            availability="deprecated",
            replacement_model_id="gpt-6-luna",
        ),
        _entry(
            "openai",
            "gpt-4o-mini",
            recommended_for=("chat", "speed", "tools"),
            source_urls=_OPENAI_DEPRECATIONS,
            capabilities=_OPENAI_LANGUAGE,
            availability="deprecated",
            replacement_model_id="gpt-6-luna",
        ),
        _entry(
            "openai",
            "gpt-image-2",
            recommended_for=("vision",),
            api_surface="image",
            source_urls=_OPENAI_DEPRECATIONS,
            capabilities=_IMAGE,
            availability="deprecated",
            replacement_model_id="gpt-image-2.6-sunburst",
        ),
        _entry(
            "openai",
            "gpt-image-1.5",
            recommended_for=("vision",),
            api_surface="image",
            availability="retired",
            source_urls=_OPENAI_DEPRECATIONS,
            capabilities=_IMAGE,
            replacement_model_id="gpt-image-2.6-sunburst",
        ),
        _entry(
            "openai",
            "gpt-image-1",
            recommended_for=("vision",),
            api_surface="image",
            availability="retired",
            source_urls=_OPENAI_DEPRECATIONS,
            capabilities=_IMAGE,
            replacement_model_id="gpt-image-2.5-sunburst",
        ),
        _entry(
            "openai",
            "gpt-realtime-2.1",
            recommended_for=("speed", "audio", "realtime"),
            api_surface="realtime",
            source_urls=_OPENAI_MODELS,
            capabilities=_REALTIME,
        ),
        _entry(
            "openai",
            "gpt-realtime-2.1-mini",
            recommended_for=("speed", "audio", "realtime"),
            api_surface="realtime",
            source_urls=_OPENAI_MODELS,
            capabilities=_REALTIME,
        ),
        _entry(
            "openai",
            "gpt-realtime-2",
            recommended_for=("audio", "realtime"),
            api_surface="realtime",
            source_urls=_OPENAI_DEPRECATIONS,
            capabilities=_REALTIME,
            availability="deprecated",
            replacement_model_id="gpt-realtime-2.1",
        ),
        _entry(
            "openai",
            "gpt-realtime",
            recommended_for=("audio", "realtime"),
            api_surface="realtime",
            source_urls=_OPENAI_DEPRECATIONS,
            capabilities=_REALTIME,
            availability="deprecated",
            replacement_model_id="gpt-realtime-2.1",
        ),
        _entry(
            "openai",
            "gpt-realtime-translate",
            recommended_for=("audio", "translation", "realtime"),
            api_surface="realtime",
            source_urls=_OPENAI_MODELS,
            capabilities=_REALTIME,
        ),
        _entry(
            "openai",
            "gpt-realtime-whisper",
            recommended_for=("audio",),
            api_surface="transcription",
            source_urls=_OPENAI_MODELS,
            capabilities=_TRANSCRIPTION,
        ),
        # Azure deployments are catalog references; regional prices stay application-owned.
        _entry(
            "azure-openai",
            "gpt-5.6-sol",
            aliases=("gpt-5.6",),
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_AZURE_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-5.6-terra",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_AZURE_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-5.6-luna",
            recommended_for=("chat", "speed", "tools", "vision"),
            source_urls=_AZURE_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-chat-latest",
            aliases=("chat-latest",),
            recommended_for=("chat", "tools"),
            availability="preview",
            source_urls=_AZURE_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-5.5",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_AZURE_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-5.4",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_AZURE_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-5.4-mini",
            recommended_for=("chat", "tools", "speed"),
            source_urls=_AZURE_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-5.4-nano",
            recommended_for=("speed", "tools"),
            source_urls=_AZURE_MODELS,
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-image-2",
            recommended_for=("vision",),
            api_surface="image",
            source_urls=_AZURE_MODELS,
            capabilities=_IMAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-image-1.5",
            recommended_for=("vision",),
            api_surface="image",
            source_urls=_AZURE_MODELS,
            capabilities=_IMAGE,
        ),
        _entry(
            "azure-openai",
            "gpt-realtime-2.1",
            recommended_for=("speed", "audio", "realtime"),
            api_surface="realtime",
            source_urls=_AZURE_MODELS,
            capabilities=_REALTIME,
        ),
        _entry(
            "azure-openai",
            "gpt-realtime-2",
            recommended_for=("audio", "realtime"),
            api_surface="realtime",
            source_urls=_AZURE_MODELS,
            capabilities=_REALTIME,
            availability="deprecated",
            replacement_model_id="gpt-realtime-2.1",
        ),
        _entry(
            "azure-openai",
            "text-embedding-3-large",
            recommended_for=("embedding", "retrieval"),
            api_surface="embedding",
            source_urls=_AZURE_MODELS,
            capabilities=_EMBEDDING,
        ),
        _entry(
            "azure-openai",
            "text-embedding-3-small",
            recommended_for=("embedding", "retrieval"),
            api_surface="embedding",
            source_urls=_AZURE_MODELS,
            capabilities=_EMBEDDING,
        ),
        # Anthropic versions remain distinct models; prices retain input/output semantics.
        _entry(
            "anthropic",
            "claude-fable-5",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(10, 50, _ANTHROPIC_PRICING),
        ),
        _entry(
            "anthropic",
            "claude-mythos-5",
            recommended_for=("reasoning", "tools", "vision"),
            availability="limited",
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(10, 50, _ANTHROPIC_PRICING),
        ),
        _entry(
            "anthropic",
            "claude-opus-5",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(5, 25, _ANTHROPIC_PRICING),
        ),
        _entry(
            "anthropic",
            "claude-opus-4-8",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(5, 25, _ANTHROPIC_PRICING),
        ),
        _entry(
            "anthropic",
            "claude-opus-4-7",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(5, 25, _ANTHROPIC_PRICING),
        ),
        _entry(
            "anthropic",
            "claude-opus-4-6",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(5, 25, _ANTHROPIC_PRICING),
        ),
        _entry(
            "anthropic",
            "claude-sonnet-5",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(
                2,
                10,
                "https://platform.claude.com/docs/en/models/sonnet-5/overview",
                effective_from="2026-09-05",
            ),
        ),
        _entry(
            "anthropic",
            "claude-sonnet-4-6",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(3, 15, _ANTHROPIC_PRICING),
        ),
        _entry(
            "anthropic",
            "claude-haiku-4-5-20251001",
            aliases=("claude-haiku-4-5",),
            recommended_for=("speed", "tools", "vision"),
            source_urls=_ANTHROPIC_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            pricing=_usd(1, 5, _ANTHROPIC_PRICING),
            replacement_model_id="claude-haiku-5-5",
        ),
        # Gemini Developer API: retired preview IDs are lifecycle records, never aliases.
        _entry(
            "gemini",
            "gemini-3.7-flash",
            verified_at="2026-12-16",
            availability="deprecated", replacement_model_id="gemini-3.8-flash",
            recommended_for=("chat", "reasoning", "speed", "tools", "vision"),
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            pricing=_flash_pricing("2026-08-13", "gemini-3.8-flash"),
            max_output_tokens=65_536,
            max_input_tokens=1_048_576,
        ),
        _entry(
            "gemini",
            "gemini-3.6-flash",
            recommended_for=("chat", "reasoning", "speed", "tools", "vision"),
            support_evidence="offline-contract",
            source_urls=("https://aistudio.google.com/docs/models/gemini-3.6-flash",),
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            max_input_tokens=1_048_576,
            pricing=_flash_pricing("2026-07-21", "gemini-3.6-flash"),
        ),
        _entry(
            "gemini",
            "gemini-3.5-flash",
            verified_at="2026-12-16",
            availability="deprecated", replacement_model_id="gemini-3.6-flash",
            recommended_for=("chat", "speed", "tools", "vision"),
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            max_input_tokens=1_048_576,
            pricing=_flash_pricing("2026-10-08", "gemini-3.6-flash"),
        ),
        _entry(
            "gemini",
            "gemini-3.5-flash-lite",
            recommended_for=("chat", "reasoning", "speed", "tools", "vision"),
            support_evidence="offline-contract",
            source_urls=("https://aistudio.google.com/docs/models/gemini-3.5-flash-lite",),
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            max_input_tokens=1_048_576,
            pricing=ModelPricing(
                "USD", f"{_GEMINI_PRICING}#gemini-3.5-flash-lite", 0.30, 2.50, 0.03,
                effective_from="2026-07-21",
            ),
        ),
        _entry(
            "gemini",
            "gemini-3.1-pro-preview",
            aliases=("gemini-pro-latest",),
            recommended_for=("reasoning", "tools", "vision"),
            availability="preview",
            source_urls=_GEMINI_MODELS,
            capabilities=_GEMINI_LANGUAGE,
        ),
        _entry(
            "gemini",
            "gemini-3.1-flash-lite",
            recommended_for=("speed", "tools", "vision"),
            source_urls=("https://aistudio.google.com/docs/models/gemini-3.1-flash-lite",),
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            max_input_tokens=1_048_576,
            pricing=ModelPricing(
                "USD", f"{_GEMINI_PRICING}#gemini-3.1-flash-lite", 0.25, 1.50, 0.025,
                effective_from="2026-05-07",
            ),
        ),
        _entry(
            "gemini",
            "gemini-3.1-flash-lite-preview",
            recommended_for=("speed", "tools", "vision"),
            availability="retired",
            verified_at="2026-08-29",
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            replacement_model_id="gemini-3.1-flash-lite",
        ),
        _entry(
            "gemini",
            "gemini-omni-1.1-flash",
            verified_at="2026-12-16",
            availability="deprecated", replacement_model_id="gemini-omni-1.2-flash",
            recommended_for=("chat", "speed", "tools", "vision", "audio"),
            api_surface="interactions",
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
        ),
        _entry(
            "gemini",
            "gemini-omni-flash-preview",
            recommended_for=("chat", "speed", "tools", "vision", "audio"),
            api_surface="interactions",
            availability="retired",
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            replacement_model_id="gemini-omni-1.2-flash",
        ),
        _entry(
            "gemini",
            "gemini-3.5-transcribe",
            recommended_for=("audio",),
            api_surface="transcription",
            source_urls=_GEMINI_MODELS,
            capabilities=_TRANSCRIPTION,
        ),
        _entry(
            "gemini",
            "gemini-3.5-transcribe-live",
            recommended_for=("audio", "realtime"),
            api_surface="transcription",
            source_urls=_GEMINI_MODELS,
            capabilities=_TRANSCRIPTION,
        ),
        _entry(
            "gemini",
            "gemini-3.5-live-translate-preview",
            recommended_for=("audio", "translation", "realtime"),
            api_surface="realtime",
            availability="preview",
            source_urls=_GEMINI_MODELS,
            capabilities=_REALTIME,
        ),
        _entry(
            "gemini",
            "gemini-3.1-flash-live-preview",
            recommended_for=("speed", "audio", "vision", "realtime"),
            api_surface="realtime",
            availability="preview",
            source_urls=_GEMINI_MODELS,
            capabilities=_REALTIME,
        ),
        _entry(
            "gemini",
            "gemini-3.1-flash-tts-preview",
            verified_at="2026-12-16",
            availability="deprecated", replacement_model_id="gemini-3.8-flash-tts",
            recommended_for=("audio",),
            api_surface="speech",
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_SPEECH,
        ),
        _entry(
            "gemini",
            "gemini-3.1-flash-image",
            recommended_for=("vision",),
            api_surface="image",
            source_urls=_GEMINI_MODELS,
            capabilities=_IMAGE,
        ),
        _entry(
            "gemini",
            "gemini-3.1-flash-image-preview",
            recommended_for=("vision",),
            api_surface="image",
            availability="retired",
            verified_at="2026-08-29",
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_IMAGE,
            replacement_model_id="gemini-3.1-flash-image",
        ),
        _entry(
            "gemini",
            "gemini-3.1-flash-lite-image",
            recommended_for=("speed", "vision"),
            api_surface="image",
            source_urls=_GEMINI_MODELS,
            capabilities=_IMAGE,
        ),
        _entry(
            "gemini",
            "gemini-3-pro-image",
            recommended_for=("reasoning", "vision"),
            api_surface="image",
            source_urls=_GEMINI_MODELS,
            capabilities=_IMAGE,
        ),
        _entry(
            "gemini",
            "gemini-3-pro-image-preview",
            recommended_for=("reasoning", "vision"),
            api_surface="image",
            availability="retired",
            verified_at="2026-08-29",
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_IMAGE,
            replacement_model_id="gemini-3-pro-image",
        ),
        _entry(
            "gemini",
            "veo-3.1-generate-preview",
            recommended_for=("vision",),
            api_surface="video",
            availability="retired",
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_VIDEO,
            replacement_model_id="gemini-omni-1.2-flash",
        ),
        _entry(
            "gemini",
            "veo-3.1-fast-generate-preview",
            recommended_for=("speed", "vision"),
            api_surface="video",
            availability="retired",
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_VIDEO,
            replacement_model_id="gemini-omni-1.2-flash",
        ),
        _entry(
            "gemini",
            "lyria-3-pro-preview",
            recommended_for=("audio",),
            api_surface="media",
            availability="preview",
            source_urls=_GEMINI_MODELS,
            capabilities=_SPEECH,
        ),
        _entry(
            "gemini",
            "lyria-3-clip-preview",
            recommended_for=("audio",),
            api_surface="media",
            availability="preview",
            source_urls=_GEMINI_MODELS,
            capabilities=_SPEECH,
        ),
        _entry(
            "gemini",
            "gemini-2.5-flash",
            recommended_for=("speed", "tools", "vision"),
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            availability="deprecated",
            replacement_model_id="gemini-3.5-flash-lite",
            pricing=ModelPricing(
                "USD", f"{_GEMINI_PRICING}#gemini-3.5-flash-lite", 0.30, 2.50, 0.03,
                effective_from="2026-12-01",
            ),
        ),
        _entry(
            "gemini",
            "gemini-2.5-pro",
            verified_at="2026-12-16",
            availability="deprecated", replacement_model_id="gemini-3.8-flash",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            pricing=_flash_pricing("2026-12-01", "gemini-3.8-flash"),
        ),
        # Vertex entries use host-specific IDs and evidence, independently of Gemini.
        _entry(
            "vertex", "gemini-3.5-live-translate-preview",
            api_surface="realtime", availability="preview",
            recommended_for=("audio",), regions=("global",),
            support_evidence="offline-contract",
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-live-translate",),
            capabilities=_capabilities(audio_input=True, audio_output=True, realtime=True, realtime_audio_input=True, realtime_audio_output=True),
        ),
        _entry(
            "vertex", "gemini-omni-1.1-flash-preview",
            api_surface="interactions", availability="deprecated",
            recommended_for=("vision",), regions=("global",),
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/omni-1-1-flash",),
            capabilities=_capabilities(vision=True, files=True, reasoning=True),
            replacement_model_id="gemini-omni-1.2-flash",
        ),
        *(
            _entry(
                "vertex", model_id, api_surface="realtime" if live else "transcription",
                recommended_for=("audio",), regions=("global", "us", "eu"),
                support_evidence="offline-contract",
                source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/3-5-transcribe",),
                capabilities=_capabilities(audio_input=True, realtime=True, realtime_audio_input=True)
                if live else _TRANSCRIPTION,
            )
            for model_id, live in (("gemini-3.5-transcribe", False), ("gemini-3.5-transcribe-live", True))
        ),
        _entry(
            "vertex", "gemini-3.5-transcribe-live-preview",
            api_surface="realtime", availability="preview",
            recommended_for=("audio",), regions=("global",),
            support_evidence="offline-contract",
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-transcribe",),
            capabilities=_capabilities(audio_input=True, realtime=True, realtime_audio_input=True),
            replacement_model_id="gemini-3.5-transcribe-live",
        ),
        _entry(
            "vertex", "gemini-3.5-transcribe-preview",
            api_surface="transcription", availability="preview",
            recommended_for=("audio",), regions=("global",),
            support_evidence="offline-contract",
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-transcribe",),
            capabilities=_TRANSCRIPTION,
            replacement_model_id="gemini-3.5-transcribe",
        ),
        _entry(
            "vertex",
            "gemini-3.7-flash",
            recommended_for=("chat", "reasoning", "speed", "tools", "vision"),
            regions=("global", "us", "eu"),
            source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/3-7-flash",),
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            context_window_tokens=1_048_576,
            availability="deprecated",
            replacement_model_id="gemini-4-hydrogen",
        ),
        _entry(
            "vertex",
            "gemini-3.6-flash",
            recommended_for=("chat", "reasoning", "speed", "tools", "vision"),
            regions=("global", "us", "eu"),
            support_evidence="offline-contract",
            source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/3-6-flash",),
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            context_window_tokens=1_048_576,
            availability="deprecated",
            replacement_model_id="gemini-4-hydrogen",
        ),
        _entry(
            "vertex",
            "gemini-3.5-flash",
            recommended_for=("chat", "speed", "tools", "vision"),
            regions=("global", "us", "eu"),
            source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/3-5-flash",),
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            context_window_tokens=1_048_576,
        ),
        _entry(
            "vertex",
            "gemini-3.5-flash-lite",
            recommended_for=("chat", "reasoning", "speed", "tools", "vision"),
            regions=("global", "us", "eu"),
            support_evidence="offline-contract",
            source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/3-5-flash-lite",),
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            context_window_tokens=1_048_576,
        ),
        _entry(
            "vertex",
            "gemini-3.1-pro-preview-customtools",
            recommended_for=("reasoning", "tools", "vision"),
            availability="preview",
            regions=("global",),
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-1-pro",),
            capabilities=_GEMINI_LANGUAGE,
        ),
        _entry(
            "vertex", "mistralai/mistral-medium-3", aliases=("mistral-medium-3",),
            regions=("us-central1", "europe-west4"), recommended_for=("chat", "tools", "vision"),
            capabilities=_capabilities(streaming=True, tools=True, tool_choice=True, vision=True), support_evidence="offline-contract",
            source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/mistral/mistral-medium-3",),
        ),
        *(
            _entry(
                "vertex", f"mistralai/{model}", aliases=(model,),
                regions=("us-central1", "europe-west4"), recommended_for=("chat",),
                capabilities=_capabilities(streaming=True, vision=model == "mistral-small-2503"),
                support_evidence="offline-contract",
                source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/mistral",),
            )
            for model in ("mistral-small-2503", "codestral-2")
        ),
        _entry(
            "vertex",
            "gemini-3.1-pro-preview",
            aliases=("gemini-pro-latest",),
            recommended_for=("reasoning", "tools", "vision"),
            availability="preview",
            regions=("global",),
            source_urls=_VERTEX_MODELS,
            capabilities=_GEMINI_LANGUAGE,
        ),
        _entry(
            "vertex",
            "gemini-3.1-flash-lite",
            recommended_for=("speed", "tools", "vision"),
            regions=("global", "us", "eu"),
            source_urls=("https://docs.cloud.google.com/gemini/platform/models/gemini/3-1-flash-lite",),
            capabilities=_GEMINI_LANGUAGE,
            max_output_tokens=65_536,
            context_window_tokens=1_048_576,
        ),
        _entry(
            "vertex",
            "gemini-3.1-flash-lite-preview",
            recommended_for=("speed", "tools", "vision"),
            availability="retired",
            verified_at="2026-08-29",
            regions=("global",),
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            replacement_model_id="gemini-3.1-flash-lite",
        ),
        _entry(
            "vertex",
            "gemini-3.1-flash-live-preview",
            recommended_for=("speed", "audio", "vision", "realtime"),
            api_surface="realtime",
            availability="deprecated",
            source_urls=("https://docs.cloud.google.com/gemini/platform/models/live-api",),
            capabilities=_VERTEX_LIVE,
            replacement_model_id="gemini-3.8-live",
        ),
        _entry(
            "vertex",
            "gemini-3.1-flash-tts-preview",
            recommended_for=("audio",),
            api_surface="speech",
            availability="preview",
            regions=("global",),
            source_urls=("https://docs.cloud.google.com/text-to-speech/docs/gemini-tts",),
            capabilities=_SPEECH,
        ),
        _entry(
            "vertex",
            "gemini-3.1-flash-image",
            recommended_for=("vision",),
            api_surface="image",
            regions=("global",),
            source_urls=_VERTEX_MODELS,
            capabilities=_IMAGE,
        ),
        _entry(
            "vertex",
            "gemini-3.1-flash-image-preview",
            recommended_for=("vision",),
            api_surface="image",
            availability="retired",
            verified_at="2026-08-29",
            regions=("global",),
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_IMAGE,
            replacement_model_id="gemini-3.1-flash-image",
        ),
        _entry(
            "vertex",
            "gemini-3-pro-image",
            recommended_for=("reasoning", "vision"),
            api_surface="image",
            regions=("global",),
            source_urls=_VERTEX_MODELS,
            capabilities=_IMAGE,
        ),
        _entry(
            "vertex",
            "gemini-3-pro-image-preview",
            recommended_for=("reasoning", "vision"),
            api_surface="image",
            availability="retired",
            verified_at="2026-08-29",
            regions=("global",),
            source_urls=_GEMINI_LIFECYCLE,
            capabilities=_IMAGE,
            replacement_model_id="gemini-3-pro-image",
        ),
        _entry(
            "vertex",
            "veo-3.1-generate-preview",
            recommended_for=("vision",),
            api_surface="video",
            availability="retired",
            regions=("global",),
            source_urls=_VERTEX_RELEASES,
            capabilities=_VIDEO,
            replacement_model_id="veo-3.1-generate-001",
        ),
        _entry(
            "vertex",
            "veo-3.1-fast-generate-preview",
            recommended_for=("speed", "vision"),
            api_surface="video",
            availability="retired",
            regions=("global",),
            source_urls=_VERTEX_RELEASES,
            capabilities=_VIDEO,
            replacement_model_id="veo-3.1-fast-generate-001",
        ),
        _entry(
            "vertex",
            "lyria-3-pro-preview",
            recommended_for=("audio",),
            api_surface="media",
            availability="preview",
            regions=("global",),
            source_urls=_VERTEX_RELEASES,
            capabilities=_SPEECH,
        ),
        _entry(
            "vertex",
            "lyria-3-clip-preview",
            recommended_for=("audio",),
            api_surface="media",
            availability="preview",
            regions=("global",),
            source_urls=_VERTEX_RELEASES,
            capabilities=_SPEECH,
        ),
        _entry(
            "vertex",
            "gemini-2.5-flash",
            recommended_for=("speed", "tools", "vision"),
            regions=("global",),
            source_urls=_VERTEX_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            availability="retired",
            replacement_model_id="gemini-3.8-flash",
        ),
        _entry(
            "vertex",
            "gemini-2.5-pro",
            recommended_for=("reasoning", "tools", "vision"),
            regions=("global",),
            source_urls=_VERTEX_LIFECYCLE,
            capabilities=_GEMINI_LANGUAGE,
            availability="retired",
            replacement_model_id="gemini-3.8-flash",
        ),
        # Qwen pricing is regional and tiered, so the default catalog never invents one scalar.
        _entry(
            "qwen", "qwen3.8-omni-flash",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            regions=("cn", "intl", "us", "hk", "jp", "eu"),
            support_evidence="offline-contract",
            source_urls=("https://help.aliyun.com/en/model-studio/qwen3-8-omni-flash",),
            capabilities=replace(_QWEN_LANGUAGE, files=True, audio_input=True,
                                 web_search=True, structured_output=False, json_mode=False),
        ),
        _entry(
            "qwen", "qwen3.8-livetranslate-flash-realtime",
            recommended_for=("translation", "audio", "realtime"),
            api_surface="realtime", regions=("cn", "intl"),
            support_evidence="offline-contract",
            source_urls=("https://help.aliyun.com/en/model-studio/qwen3-5-livetranslate-flash-realtime",),
            capabilities=_capabilities(streaming=True, vision=True, audio_input=True, audio_output=True,
                                       realtime=True, realtime_audio_input=True, realtime_audio_output=True),
        ),
        _entry(
            "qwen",
            "qwen3.8-max",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            regions=("cn", "intl", "us"),
            support_evidence="offline-contract",
            source_urls=_QWEN_MODELS,
            capabilities=replace(_QWEN_LANGUAGE, files=True, web_search=True),
        ),
        _entry(
            "qwen",
            "qwen3.8-flash",
            recommended_for=("chat", "speed", "tools", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=("https://help.aliyun.com/en/model-studio/qwen3-8-flash",),
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.8-max-preview",
            recommended_for=("reasoning", "tools", "vision"),
            availability="deprecated",
            regions=("cn", "intl", "us"),
            source_urls=("https://www.alibabacloud.com/en/notice/alibaba_cloud_model_studio_model_upgrade_notice_81a",),
            capabilities=_QWEN_LANGUAGE,
            replacement_model_id="qwen3.8-max",
        ),
        _entry(
            "qwen",
            "qwen3.7-max",
            recommended_for=("reasoning", "tools"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.7-max-preview",
            recommended_for=("reasoning", "tools"),
            availability="preview",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.7-max-2026-05-20",
            recommended_for=("reasoning", "tools"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.7-max-2026-06-08",
            recommended_for=("reasoning", "tools", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.7-plus",
            recommended_for=("chat", "tools", "reasoning", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.7-plus-2026-05-26",
            recommended_for=("chat", "tools", "reasoning", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.6-plus",
            recommended_for=("chat", "tools", "reasoning", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.6-plus-2026-04-02",
            recommended_for=("chat", "tools", "reasoning", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.6-flash",
            recommended_for=("speed", "tools", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.5-plus",
            recommended_for=("chat", "tools", "reasoning", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.5-plus-2026-04-20",
            recommended_for=("chat", "tools", "reasoning", "vision"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen-plus",
            recommended_for=("chat", "tools", "reasoning"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen-flash",
            recommended_for=("speed", "tools"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3-coder-plus",
            recommended_for=("tools", "reasoning"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3-coder-flash",
            recommended_for=("speed", "tools"),
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_QWEN_LANGUAGE,
        ),
        _entry(
            "qwen",
            "qwen3.7-text-embedding",
            recommended_for=("embedding", "retrieval"),
            api_surface="embedding",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_EMBEDDINGS,
            capabilities=_EMBEDDING,
        ),
        _entry(
            "qwen",
            "qwen3.7-text-embedding-flash",
            recommended_for=("embedding", "retrieval", "speed"),
            api_surface="embedding",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_EMBEDDINGS,
            capabilities=_EMBEDDING,
        ),
        _entry(
            "qwen",
            "text-embedding-v4",
            recommended_for=("embedding", "retrieval"),
            api_surface="embedding",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_EMBEDDINGS,
            capabilities=_EMBEDDING,
        ),
        _entry(
            "qwen",
            "text-embedding-v3",
            recommended_for=("embedding", "retrieval"),
            api_surface="embedding",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_EMBEDDINGS,
            capabilities=_EMBEDDING,
        ),
        _entry(
            "qwen",
            "tongyi-embedding-vision-plus",
            recommended_for=("embedding", "retrieval", "vision"),
            api_surface="embedding",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_EMBEDDINGS,
            capabilities=_EMBEDDING,
        ),
        _entry(
            "qwen",
            "tongyi-embedding-vision-flash",
            recommended_for=("embedding", "retrieval", "vision", "speed"),
            api_surface="embedding",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_EMBEDDINGS,
            capabilities=_EMBEDDING,
        ),
        _entry(
            "qwen",
            "qwen3-rerank",
            recommended_for=("retrieval",),
            api_surface="rerank",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_RERANK,
            capabilities=_EMBEDDING,
        ),
        _entry(
            "qwen",
            "qwen3-asr-flash",
            recommended_for=("speed", "audio"),
            api_surface="transcription",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_TRANSCRIPTION,
        ),
        _entry(
            "qwen",
            "qwen3-asr-flash-2026-02-10",
            recommended_for=("speed", "audio"),
            api_surface="transcription",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_TRANSCRIPTION,
        ),
        _entry(
            "qwen",
            "qwen3-asr-flash-realtime",
            recommended_for=("speed", "audio", "realtime"),
            api_surface="transcription",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_TRANSCRIPTION,
        ),
        _entry(
            "qwen",
            "qwen3-tts-flash",
            recommended_for=("speed", "audio"),
            api_surface="speech",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_SPEECH,
        ),
        _entry(
            "qwen",
            "qwen3-tts-instruct-flash",
            recommended_for=("audio",),
            api_surface="speech",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_SPEECH,
        ),
        _entry(
            "qwen",
            "qwen3-tts-instruct-flash-2026-01-26",
            recommended_for=("audio",),
            api_surface="speech",
            regions=("cn", "intl", "us"),
            source_urls=_QWEN_MODELS,
            capabilities=_SPEECH,
        ),
        *(
            _entry(
                "kimi", model_id, recommended_for=("reasoning", "tools", "vision"),
                source_urls=("https://platform.kimi.ai/docs/api/models-overview",),
                capabilities=replace(_KIMI_LANGUAGE, parallel_tool_calls=True, files=True), context_window_tokens=1_048_576,
                verified_at="2026-12-16", support_evidence="offline-contract",
            )
            for model_id in ("kimi-k3.1-pro", "kimi-k3.1-pro-highspeed")
        ),
        # Kimi and DeepSeek lifecycle entries preserve exact IDs without unsafe remapping.
        _entry(
            "kimi",
            "kimi-k3",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=("https://platform.kimi.ai/docs/api/models-overview",),
            capabilities=_KIMI_LANGUAGE,
            context_window_tokens=1_048_576,
        ),
        _entry(
            "kimi",
            "kimi-k2.6",
            verified_at="2026-12-16",
            availability="deprecated", replacement_model_id="kimi-k3.1-pro",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=("https://platform.kimi.ai/docs/pricing/chat",),
            capabilities=_KIMI_LANGUAGE,
        ),
        _entry(
            "kimi",
            "kimi-k2.5",
            verified_at="2026-12-16",
            availability="deprecated", replacement_model_id="kimi-k3.1-pro",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=("https://platform.kimi.ai/docs/pricing/chat",),
            capabilities=_KIMI_LANGUAGE,
        ),
        _entry(
            "kimi",
            "kimi-k2",
            verified_at="2026-12-16",
            availability="deprecated", replacement_model_id="kimi-k3.1-pro",
            recommended_for=("reasoning", "tools"),
            source_urls=("https://platform.kimi.ai/docs/pricing/chat",),
            capabilities=_KIMI_LANGUAGE,
        ),
        _entry(
            "kimi",
            "moonshot-v1-8k",
            recommended_for=("chat",),
            availability="deprecated",
            source_urls=_KIMI_MODELS,
            capabilities=_KIMI_LANGUAGE,
            replacement_model_id="kimi-k3.1-pro",
            context_window_tokens=8_192,
        ),
        _entry(
            "kimi",
            "moonshot-v1-32k",
            recommended_for=("chat",),
            availability="deprecated",
            source_urls=_KIMI_MODELS,
            capabilities=_KIMI_LANGUAGE,
            replacement_model_id="kimi-k3.1-pro",
            context_window_tokens=32_768,
        ),
        _entry(
            "kimi",
            "moonshot-v1-128k",
            recommended_for=("chat",),
            availability="deprecated",
            source_urls=_KIMI_MODELS,
            capabilities=_KIMI_LANGUAGE,
            replacement_model_id="kimi-k3.1-pro",
            context_window_tokens=131_072,
        ),
        _entry(
            "deepseek",
            "deepseek-v4-pro",
            recommended_for=("chat", "reasoning", "tools"),
            source_urls=_DEEPSEEK_MODELS,
            capabilities=_DEEPSEEK_LANGUAGE,
        ),
        _entry(
            "deepseek",
            "deepseek-v4-flash",
            recommended_for=("chat", "speed", "reasoning", "tools"),
            source_urls=_DEEPSEEK_MODELS,
            capabilities=replace(_DEEPSEEK_LANGUAGE, vision=True),
            availability="deprecated", replacement_model_id="deepseek-flash",
        ),
        _entry(
            "deepseek",
            "deepseek-chat",
            recommended_for=("chat",),
            availability="retired",
            verified_at="2026-08-29",
            source_urls=_DEEPSEEK_MODELS,
            capabilities=_DEEPSEEK_LANGUAGE,
            replacement_model_id="deepseek-flash",
        ),
        _entry(
            "deepseek",
            "deepseek-reasoner",
            recommended_for=("reasoning",),
            availability="retired",
            verified_at="2026-08-29",
            source_urls=_DEEPSEEK_MODELS,
            capabilities=_DEEPSEEK_LANGUAGE,
            replacement_model_id="deepseek-v4-pro",
        ),
        # Model author, API host and support evidence remain separate dimensions.
        _entry(
            "meta",
            "muse-spark-1.2",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            support_evidence="offline-contract",
            source_urls=_META_MODELS,
            capabilities=replace(_META_LANGUAGE, audio_input=True, web_search=True),
            parallel_tool_calls=True,
            structured_output=True,
            context_window_tokens=1_048_576,
            pricing=ModelPricing("USD", "https://dev.meta.ai/docs/pricing-rate-limits", 1.25, 4.25, 0.15),
        ),
        _entry(
            "meta",
            "muse-spark-1.2-contributor",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            availability="retired",
            source_urls=(
                "https://dev.meta.ai/docs/models",
                "https://dev.meta.ai/docs/pricing-rate-limits",
            ),
            capabilities=_META_LANGUAGE,
            parallel_tool_calls=True,
            structured_output=True,
            replacement_model_id="muse-spark-1.2",
        ),
        _entry(
            "meta",
            "muse-spark-1.1",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            availability="preview",
            source_urls=_META_MODELS,
            capabilities=_META_LANGUAGE,
            parallel_tool_calls=True,
            structured_output=True,
            context_window_tokens=1_048_576,
            pricing=ModelPricing("USD", "https://dev.meta.ai/docs/pricing-rate-limits", 1.25, 4.25, 0.15),
        ),
        _entry(
            "openrouter",
            "openai/gpt-5.4-mini",
            recommended_for=("chat", "tools", "speed"),
            source_urls=("https://openrouter.ai/openai/gpt-5.4-mini",),
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "openrouter",
            "openai/gpt-4o-mini",
            recommended_for=("chat", "tools", "speed"),
            source_urls=("https://openrouter.ai/openai/gpt-4o-mini",),
            capabilities=_OPENAI_LANGUAGE,
        ),
        _entry(
            "openrouter",
            "meta/muse-spark-1.2",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            availability="preview",
            source_urls=(
                "https://developer.meta.com/ai/resources/blog/build-with-muse-code/",
                "https://openrouter.ai/meta/muse-spark-1.2",
            ),
            capabilities=_META_LANGUAGE,
        ),
        _entry(
            "openrouter",
            "meta/muse-glimmer-30b",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=(
                "https://developer.meta.com/ai/models/muse-glimmer/",
                "https://openrouter.ai/meta/muse-glimmer-30b",
            ),
            capabilities=_LOCAL_LANGUAGE,
            max_tool_calls_per_turn=1,
            parallel_tool_calls=False,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-fable-5",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-mythos-5",
            recommended_for=("reasoning", "tools", "vision"),
            availability="limited",
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-opus-5",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-opus-4-8",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-opus-4-7",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-sonnet-5",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-sonnet-4-6",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-haiku-5-5",
            recommended_for=("chat", "reasoning", "speed", "tools", "vision"),
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "anthropic.claude-haiku-4-5-20251001-v1:0",
            recommended_for=("speed", "tools", "vision"),
            source_urls=_BEDROCK_MODELS,
            capabilities=_ANTHROPIC_LANGUAGE,
            replacement_model_id="anthropic.claude-haiku-5-5",
        ),
        _entry(
            "bedrock",
            "amazon.nova-premier-v1:0",
            recommended_for=("reasoning", "tools", "vision"),
            source_urls=(
                "https://docs.aws.amazon.com/nova/latest/userguide/additional-resources.html",
            ),
            capabilities=_LOCAL_LANGUAGE,
        ),
        _entry(
            "bedrock",
            "amazon.nova-pro-v1:0",
            recommended_for=("chat", "tools", "vision"),
            source_urls=(
                "https://docs.aws.amazon.com/nova/latest/userguide/additional-resources.html",
            ),
            capabilities=_LOCAL_LANGUAGE,
        ),
        # Self-hosted routes omit token prices because local compute is not free or portable.
        _entry(
            "ollama",
            "llama3.2",
            recommended_for=("chat", "speed"),
            source_urls=("https://ollama.com/library/llama3.2",),
            capabilities=_LOCAL_LANGUAGE,
        ),
        _entry(
            "ollama",
            "muse-glimmer:30b",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=("https://ollama.com/library/muse-glimmer",),
            capabilities=_LOCAL_LANGUAGE,
            max_tool_calls_per_turn=1,
            parallel_tool_calls=False,
        ),
        _entry(
            "ollama",
            "muse-glimmer:30b-mlx",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=("https://ollama.com/library/muse-glimmer",),
            capabilities=_LOCAL_LANGUAGE,
            max_tool_calls_per_turn=1,
            parallel_tool_calls=False,
        ),
        _entry(
            "vllm",
            "meta-models/Muse-Glimmer-30B",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=(
                "https://dev.meta.ai/docs/muse-glimmer/get-the-model",
                "https://dev.meta.ai/docs/muse-glimmer/vllm",
            ),
            capabilities=_LOCAL_LANGUAGE,
            max_tool_calls_per_turn=1,
            parallel_tool_calls=False,
        ),
        _entry(
            "vllm",
            "meta-llama/Llama-4-Scout-17B-16E-Instruct",
            recommended_for=("chat", "tools", "vision"),
            source_urls=(
                "https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md",
            ),
            capabilities=_LOCAL_LANGUAGE,
        ),
        _entry(
            "vllm",
            "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
            recommended_for=("chat", "reasoning", "tools", "vision"),
            source_urls=(
                "https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md",
            ),
            capabilities=_LOCAL_LANGUAGE,
        ),
        *media_catalog_entries(),
    ]))
)
