"""Catalog entries for models served by the media clients."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .catalog import ModelCatalogEntry

_VERIFIED_AT = "2027-01-01"


def media_catalog_entries() -> Iterable[ModelCatalogEntry]:
    from .catalog import _TRANSCRIPTION, ModelCatalogEntry

    def entry(provider: str, model_id: str, source: str, **options: Any) -> ModelCatalogEntry:
        return ModelCatalogEntry(
            provider, model_id, source_urls=(source,), verified_at=_VERIFIED_AT,
            support_evidence="offline-contract", **options,
        )

    # Billed per minute, which ModelPricing cannot express.
    yield entry(
        "openai", "gpt-transcribe", "https://developers.openai.com/api/docs/models/gpt-transcribe",
        api_surface="transcription", recommended_for=("audio",), capabilities=_TRANSCRIPTION,
    )
