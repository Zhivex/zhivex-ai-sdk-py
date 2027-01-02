"""Beta namespace for speech and transcription APIs.

All objects are compatibility re-exports of the same objects available from
:mod:`zhivex_ai`.
"""

from __future__ import annotations

from ..audio import (
    generate_speech,
    transcribe_audio,
)
from ..types import (
    AudioInput,
    PortableSpeechConfig,
    PortableTranscriptionConfig,
    SpeechModel,
    SpeechOutput,
    TranscriptionModel,
    TranscriptionOutput,
)

__all__ = [
    "AudioInput",
    "PortableSpeechConfig",
    "PortableTranscriptionConfig",
    "SpeechModel",
    "SpeechOutput",
    "TranscriptionModel",
    "TranscriptionOutput",
    "generate_speech",
    "transcribe_audio",
]
