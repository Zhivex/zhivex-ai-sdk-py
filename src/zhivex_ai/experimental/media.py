"""Beta provider-native media clients; no Stable core promotion implied."""

from __future__ import annotations

from ..providers._deepseek_tools import (
    DeepSeekOCRPage, DeepSeekOCRResult, DeepSeekPage, DeepSeekSearchResult, DeepSeekToolsClient,
)
from ..providers._gemini_media import GeminiLiveSession
from ..providers._media import resolve_client
from ..providers._meta_media import MetaSegment, MetaSegmentation, MetaSegmentationClient
from ..providers._meta_realtime import MetaTranscriptionSession, MetaVoiceSession
from ..providers._openai_live_realtime import OpenAILiveRealtimeSession
from ..providers._openai_speech import OpenAIVoicesClient
from ..providers._qwen_audio_realtime import (
    QwenAudioLiveSession, QwenAudioRealtimeSession, QwenStreamingASRSession,
)
from ..providers._qwen_media import QwenTask, QwenTasksClient
from ..providers.base import ProviderAdapter, ProviderBundle


def openai_voices(provider: ProviderAdapter | ProviderBundle) -> OpenAIVoicesClient:
    """Return the custom voices client of a `create_openai()` provider."""
    return resolve_client(provider, "openai.voices", OpenAIVoicesClient)


def qwen_tasks(provider: ProviderAdapter | ProviderBundle) -> QwenTasksClient:
    """Return the asynchronous media task client of a `create_qwen()` provider."""
    return resolve_client(provider, "qwen.tasks", QwenTasksClient)


def meta_segmentation(provider: ProviderAdapter | ProviderBundle) -> MetaSegmentationClient:
    """Return the Segment Anything client of a `create_meta()` provider."""
    return resolve_client(provider, "meta.segmentation", MetaSegmentationClient)


def deepseek_tools(provider: ProviderAdapter | ProviderBundle) -> DeepSeekToolsClient:
    """Return the standalone tools client of a `create_deepseek()` provider."""
    return resolve_client(provider, "deepseek.tools", DeepSeekToolsClient)


__all__ = [
    "DeepSeekOCRPage", "DeepSeekOCRResult", "DeepSeekPage", "DeepSeekSearchResult", "DeepSeekToolsClient",
    "GeminiLiveSession", "MetaSegment", "MetaSegmentation", "MetaSegmentationClient", "MetaTranscriptionSession", "MetaVoiceSession",
    "deepseek_tools", "meta_segmentation",
    "OpenAILiveRealtimeSession", "OpenAIVoicesClient", "QwenAudioLiveSession", "QwenAudioRealtimeSession",
    "QwenStreamingASRSession", "QwenTask", "QwenTasksClient", "openai_voices", "qwen_tasks",
]
