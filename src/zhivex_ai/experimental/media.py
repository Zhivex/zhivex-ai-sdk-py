"""Beta provider-native media clients; no Stable core promotion implied."""

from __future__ import annotations

from ..providers._media import resolve_client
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


__all__ = [
    "OpenAILiveRealtimeSession", "OpenAIVoicesClient", "QwenAudioLiveSession", "QwenAudioRealtimeSession",
    "QwenStreamingASRSession", "QwenTask", "QwenTasksClient", "openai_voices", "qwen_tasks",
]
