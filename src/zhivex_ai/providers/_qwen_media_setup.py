"""Route Qwen Audio, image and video requests to the DashScope media APIs."""

from __future__ import annotations

from collections.abc import Callable

from .._http import Fetcher
from ..errors import ConfigurationError, UnsupportedFeatureError
from ..realtime import RealtimeConnectionFactory
from ..types import RealtimeModel, SpeechModel, TranscriptionModel
from ._media import MediaHTTP, register_client
from ._qwen_audio_realtime import QwenAudioRealtimeModel, QwenStreamingTranscriptionModel, qwen_socket_url
from ._qwen_media import (
    QwenAudioSpeechModel, QwenAudioTranscriptionModel, QwenImagesClient, QwenTasksClient, QwenVideosClient,
    qwen_audio_family, qwen_media_origin,
)
from .base import ProviderAdapter

_SHARED_HOSTS = {f"https://dashscope{suffix}.aliyuncs.com" for suffix in ("", "-intl", "-us")}
_ROUTES = {"realtime": "realtime", "live": "live", "streaming": "inference"}


def install_qwen_media(
    native: ProviderAdapter, *, api_key: str, base_url: str, region: str, workspace_id: str | None,
    fetch: Fetcher, realtime_url: str | None, connection_factory: RealtimeConnectionFactory | None,
    secure_url: Callable[[str], str],
) -> None:
    headers = {"authorization": f"Bearer {api_key}"}
    speech, transcription, realtime = (
        native.speech_model_factory, native.transcription_model_factory, native.realtime_model_factory,
    )
    assert speech is not None and transcription is not None and realtime is not None

    def origin() -> str:
        return qwen_media_origin(base_url, region, workspace_id)

    def tasks() -> QwenTasksClient:
        return QwenTasksClient(MediaHTTP("qwen", origin() + "/api/v1", headers, fetch), secure_url)

    def socket(family: str, model_id: str) -> str:
        host = "" if realtime_url else origin()
        if family == "live" and host in _SHARED_HOSTS:
            raise ConfigurationError(f"{model_id} needs a workspace endpoint. Set workspace_id or realtime_url.")
        return qwen_socket_url(
            host, realtime_url, _ROUTES[family],
            None if family == "streaming" else model_id,
        )

    def speech_model(model_id: str) -> SpeechModel:
        family = qwen_audio_family(model_id)
        if family is None:
            return speech(model_id)
        if family not in {"tts", "audio-generation"}:
            raise UnsupportedFeatureError(f"{model_id} is not a speech synthesis model.")
        return QwenAudioSpeechModel("qwen", model_id, tasks())

    def transcription_model(model_id: str) -> TranscriptionModel:
        family = qwen_audio_family(model_id)
        if family is None:
            return transcription(model_id)
        if family == "streaming":
            return QwenStreamingTranscriptionModel(
                "qwen", model_id, socket(family, model_id), headers, connection_factory,
            )
        if family not in {"asr", "filetrans", "understanding"}:
            raise UnsupportedFeatureError(f"{model_id} is not a transcription model.")
        return QwenAudioTranscriptionModel("qwen", model_id, tasks())

    def realtime_model(model_id: str) -> RealtimeModel:
        family = qwen_audio_family(model_id)
        if family not in _ROUTES:
            return realtime(model_id)
        return QwenAudioRealtimeModel(model_id, socket(family, model_id), headers, connection_factory)

    native.speech_model_factory = speech_model
    native.transcription_model_factory = transcription_model
    native.realtime_model_factory = realtime_model
    native.images_client_factory = lambda: QwenImagesClient(tasks())
    native.videos_client_factory = lambda: QwenVideosClient(tasks())
    register_client(native, "qwen.tasks", tasks)
