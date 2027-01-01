"""Catalog entries for models served by the media clients."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .catalog import ModelCatalogEntry

_VERIFIED_AT = "2027-01-01"
_QWEN = "https://docs.qwencloud.com/api-reference/"
_QWEN_ASR = "speech-recognition/qwen-audio-asr"
# (api_surface, documentation path, model IDs)
_QWEN_MODELS = (
    ("speech", "speech-synthesis/qwen-audio-tts/http-api", (
        "qwen-audio-4-tts", "qwen-audio-3.1-tts-plus", "qwen-audio-3.1-tts-flash",
        "qwen-audio-3.0-tts-plus", "qwen-audio-3.0-tts-flash",
    )),
    ("speech", "audio-generation", ("qwen-audio-3.1-tts-next",)),
    ("transcription", f"{_QWEN_ASR}/http-api", (
        "qwen-audio-4-asr", "qwen-audio-3.1-asr-flash", "qwen-audio-3.0-asr-flash",
    )),
    ("transcription", f"{_QWEN_ASR}-filetrans/http-api", (
        "qwen-audio-3.1-asr-flash-filetrans", "qwen-audio-3.0-asr-flash-filetrans",
    )),
    ("transcription", f"{_QWEN_ASR}-streaming/websocket-api", (
        "qwen-audio-4-asr-streaming", "qwen-audio-3.1-asr-flash-streaming", "qwen-audio-3.0-asr-flash-streaming",
    )),
    ("transcription", "speech-recognition/qwen-asr-message/websocket-api", ("qwen-audio-3.1-asr-flash-message",)),
    ("transcription", "audio-understanding/http-api", ("qwen-audio-3.1-understanding",)),
    ("realtime", "qwen-audio-realtime/websocket-access", (
        "qwen-audio-3.1-realtime-plus", "qwen-audio-3.1-realtime-flash",
        "qwen-audio-3.0-realtime-plus", "qwen-audio-3.0-realtime-flash",
    )),
    ("live", "qwen-audio-live/websocket-access", ("qwen-audio-4-live", "qwen-audio-3.1-live")),
    ("image", "image-generation/qwen-text-to-image", (
        "qwen-image-3.5", "qwen-image-3.0", "qwen-image-3.0-pro", "qwen-image-2.1-pro", "qwen-image-2.1-turbo",
    )),
    ("video", "video-generation/happywan-video/create-task", ("happywan", "happywan-prime", "happywan-prime-us")),
    ("video", "video-generation/wan30-video/create-task", ("wan3.0-video", "wan3.0-video-prime")),
)


def media_catalog_entries() -> Iterable[ModelCatalogEntry]:
    from .catalog import _IMAGE, _REALTIME, _SPEECH, _TRANSCRIPTION, _VIDEO, ModelCatalogEntry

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

    voice = replace(_REALTIME, streaming=False)
    profiles: dict[str, tuple[tuple[str, ...], Any]] = {
        "speech": (("audio",), _SPEECH),
        "transcription": (("audio",), _TRANSCRIPTION),
        "realtime": (("audio", "realtime", "tools"), voice),
        "live": (("audio", "realtime", "tools"), voice),
        "image": (("vision",), _IMAGE),
        "video": (("vision",), _VIDEO),
        "media": (("vision",), _IMAGE),
    }

    def group(provider: str, surface: str, source: str, *model_ids: str, **options: Any) -> Iterable[ModelCatalogEntry]:
        uses, capabilities = profiles[surface]
        for model_id in model_ids:
            yield entry(provider, model_id, source, api_surface=surface, recommended_for=uses,
                        capabilities=capabilities, **options)

    for surface, path, model_ids in _QWEN_MODELS:
        for model_id in model_ids:
            regions = ("us",) if model_id == "happywan-prime-us" else ()
            yield from group("qwen", surface, _QWEN + path, model_id, regions=regions)

    meta = "https://dev.meta.ai/docs/"
    yield from group("meta", "image", meta + "muse-image", "muse-image-2.0", "muse-image-1.0")
    yield from group("meta", "video", meta + "muse-video", "muse-video-2.0")
    yield from group("meta", "transcription", meta + "speech-to-text", "muse-voice-transcribe-1.0")
    yield from group("meta", "realtime", meta + "muse-realtime-voice", "muse-realtime-voice-1.0")
    yield from group("meta", "media", meta + "sam/overview", "sam-3.1")

    router = "https://openrouter.ai/"
    for surface, model_id in (
        ("image", "google/gemini-nano-banana-3"), ("video", "google/gemini-omni-1.2-flash"),
        ("speech", "google/gemini-3.8-flash-tts"), ("transcription", "openai/gpt-transcribe"),
    ):
        yield from group("openrouter", surface, router + model_id, model_id)
    yield entry("openrouter", "google/lyria-4", router + "google/lyria-4", api_surface="media",
                recommended_for=("audio",), capabilities=_SPEECH)
    yield from group("ollama", "speech", "https://docs.ollama.com/capabilities/speech", "phonon")
    yield from group("azure-openai", "image",
                     "https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule",
                     "gpt-image-2.6-sunburst", retirement_date="2027-11-04")
