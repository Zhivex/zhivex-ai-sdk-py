"""Route OpenAI media model IDs to the API that serves them."""

from __future__ import annotations

from .._http import Fetcher
from ..realtime import RealtimeConnectionFactory
from ..types import RealtimeModel, SpeechModel, TranscriptionModel
from ._media import MediaHTTP, register_client
from ._native_sessions import OpenAILiveClient
from ._openai_live_realtime import OpenAILiveRealtimeModel, is_gpt_live_model
from ._openai_speech import (
    OpenAIRealtimeSpeechModel, OpenAITranscribeModel, OpenAIVoicesClient, is_gpt_transcribe,
    is_realtime_speech_model,
)
from .base import ProviderAdapter


def install_openai_media(
    native: ProviderAdapter, *, api_key: str, base_url: str, fetch: Fetcher,
    realtime_url: str | None, connection_factory: RealtimeConnectionFactory | None,
) -> None:
    headers = {"authorization": f"Bearer {api_key}"}
    http = MediaHTTP("openai", base_url, headers, fetch)
    speech, transcription, realtime = (
        native.speech_model_factory, native.transcription_model_factory, native.realtime_model_factory,
    )
    assert speech is not None and transcription is not None and realtime is not None

    def speech_model(model_id: str) -> SpeechModel:
        if is_realtime_speech_model(model_id):
            return OpenAIRealtimeSpeechModel("openai", model_id, base_url, headers, realtime_url, connection_factory)
        return speech(model_id)

    def transcription_model(model_id: str) -> TranscriptionModel:
        if is_gpt_transcribe(model_id):
            return OpenAITranscribeModel("openai", model_id, http)
        return transcription(model_id)

    def live_client() -> OpenAILiveClient:
        return OpenAILiveClient(
            provider="openai", base_url=base_url, fetch=fetch, headers=dict(headers),
            connection_factory=connection_factory,
        )

    def realtime_model(model_id: str) -> RealtimeModel:
        if is_gpt_live_model(model_id):
            return OpenAILiveRealtimeModel("openai", model_id, live_client)
        return realtime(model_id)

    native.speech_model_factory = speech_model
    native.transcription_model_factory = transcription_model
    native.realtime_model_factory = realtime_model
    register_client(native, "openai.voices", lambda: OpenAIVoicesClient(http))
