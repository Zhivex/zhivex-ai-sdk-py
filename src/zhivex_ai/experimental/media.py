"""Beta provider-native media clients; no Stable core promotion implied."""

from __future__ import annotations

from ..providers._media import resolve_client
from ..providers._openai_live_realtime import OpenAILiveRealtimeSession
from ..providers._openai_speech import OpenAIVoicesClient
from ..providers.base import ProviderAdapter, ProviderBundle


def openai_voices(provider: ProviderAdapter | ProviderBundle) -> OpenAIVoicesClient:
    """Return the custom voices client of a `create_openai()` provider."""
    return resolve_client(provider, "openai.voices", OpenAIVoicesClient)


__all__ = ["OpenAILiveRealtimeSession", "OpenAIVoicesClient", "openai_voices"]
