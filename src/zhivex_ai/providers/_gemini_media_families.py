"""Family fallbacks for Google media model IDs released after this SDK version."""

from __future__ import annotations

import re
from typing import Any

from . import _gemini_4 as g4

_VERSION = r"(\d{1,2})(?:\.(\d{1,2}))?"
# Variants such as `-lite` or `-preview` keep the contract of their generation.
_SUFFIX = r"(?:-[a-z0-9.-]+)?"
# `gemini-live-2.5-flash*` is an older model, so this family takes no tier names.
_RELEASE = r"(?:-(?:preview|latest|\d[\d-]*))*"
# (pattern, profiled ID, oldest version that inherits it)
_FAMILIES = tuple(
    (re.compile(pattern + (_RELEASE if profile == "gemini-live-1" else _SUFFIX)), profile, minimum)
    for pattern, profile, minimum in (
        (rf"gemini-live-{_VERSION}", "gemini-live-1", (1, 0)),
        (rf"gemini-{_VERSION}-live-translate", g4.LIVE_TRANSLATE, (4, 0)),
        (rf"gemini-live-translate-{_VERSION}", g4.LIVE_TRANSLATE, (1, 0)),
        (rf"gemini-{_VERSION}-live", g4.LIVE, (4, 0)),
        (rf"gemini-live-duplex-{_VERSION}", g4.DUPLEX, (1, 0)),
        (rf"gemini-transcribe-live-{_VERSION}", g4.LIVE_TRANSCRIBE, (1, 0)),
        (rf"gemini-transcribe-{_VERSION}", g4.TRANSCRIBE, (1, 0)),
        (rf"gemini-nano-banana-{_VERSION}", "gemini-nano-banana-3", (3, 0)),
        (rf"gemini-embedding-{_VERSION}", "gemini-embedding-2", (2, 0)),
        (rf"lyria-{_VERSION}", "lyria-4", (4, 0)),
    )
)
_KNOWN = frozenset((*g4.REALTIME_ONLY, g4.TRANSCRIBE))
_TTS = re.compile(rf"gemini-{_VERSION}-.*tts.*")
_NAMED_TTS = re.compile(rf"gemini-tts-{_VERSION}{_SUFFIX}")


def _version(match: re.Match[str]) -> tuple[int, int]:
    return int(match[1]), int(match[2] or 0)


def media_profile(model_id: Any, provider: str = "gemini") -> Any:
    """Return the profiled ID whose wire contract `model_id` uses.

    Requests keep sending the original ID. Vertex inherits only the image and
    embedding contracts, which it shares with the Developer API.
    """
    if not isinstance(model_id, str) or model_id in _KNOWN:
        return model_id
    for pattern, profile, minimum in _FAMILIES:
        match = pattern.fullmatch(model_id)
        if match and _version(match) >= minimum:
            if provider != "gemini" and profile not in ("gemini-nano-banana-3", "gemini-embedding-2"):
                return model_id
            return profile
    return model_id


def is_omni(model_id: str) -> bool:
    return model_id.removeprefix("models/").startswith("gemini-omni-")


def uses_unified_voice(model_id: str) -> bool:
    """Gemini 3.8 TTS and later take `voiceConfig.voice`."""
    name = model_id.removeprefix("models/")
    match = _TTS.fullmatch(name)
    return (match is not None and _version(match) >= (3, 8)) or _NAMED_TTS.fullmatch(name) is not None
