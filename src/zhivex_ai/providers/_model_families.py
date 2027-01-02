"""Family-based fallbacks for model IDs released after this SDK version.

Exact profiles in each adapter take precedence. These helpers only decide which
wire contract an unprofiled ID inherits, so a new release keeps working until
the SDK ships a dedicated profile.
"""

from __future__ import annotations

import re
from typing import Literal

_GPT_VERSION = re.compile(r"gpt-(\d+)(?:\.(\d+))?((?:-.+)?)")
_GPT_SNAPSHOT = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|preview|latest)$")
_KIMI_VERSION = re.compile(r"kimi-k(\d+)(?:\.\d+)?(?:-|$)")
# A minor version has at most two digits, which keeps dated snapshots apart.
_CLAUDE_VERSION = re.compile(r"claude-([a-z]+)-(\d+)(?:-(\d{1,2}))?(?:[-@]|$)")
_GEMINI_VERSION = re.compile(r"gemini-(\d+)(?:\.\d+)?(?:-|$)")
_GEMINI_LEGACY = re.compile(r"gemini-(?:pro|pro-vision|exp(?:-.*)?|ultra.*)")
_GEMINI_SPECIALIZED = frozenset({
    "embedding", "live", "tts", "transcribe", "translate", "image", "omni", "decision",
    "audio", "banana", "cyber", "robotics", "computer", "research", "duplex",
})

_DEEPSEEK_VERSION = re.compile(r"deepseek-v(\d+)(?:\.(\d+))?(?:-|$)")
_DEEPSEEK_SPECIALIZED = frozenset({"ocr", "asr", "tts", "embedding", "reranker", "search", "fetch"})
_QWEN_VERSION = re.compile(r"qwen(\d+)(?:\.\d+)?-(.+)")
_QWEN_SPECIALIZED = frozenset({
    "omni", "audio", "asr", "tts", "realtime", "live", "livetranslate", "mt", "image", "video",
    "embedding", "rerank", "reranker", "ocr", "character", "deep", "research", "gui",
})

GPT6_CYBER = "gpt-6.2-cyber"
Gpt6Kind = Literal["general", "domain", "restricted"]
_GPT6_BASES = ("gpt-6.1-terra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra")
_GPT6_DOMAINS = ("healthcare", "law")
_GPT6_SPECIALIZED = frozenset({
    *_GPT6_DOMAINS, "cyber", "rosalind", "daybreak", "audio", "realtime", "live", "image",
    "transcribe", "tts", "translate", "search", "research", "embedding", "safeguard", "oss",
})


def _normalize(model_id: str) -> str:
    return model_id.strip().lower()


def _gpt6_name(model_id: str) -> str:
    return _GPT_SNAPSHOT.sub("", _normalize(model_id))


def gpt6_base(model_id: str) -> str | None:
    """Return the profiled general GPT-6 model behind an ID, snapshot, or domain variant."""
    name = _gpt6_name(model_id)
    for domain in _GPT6_DOMAINS:
        name = name.removesuffix(f"-{domain}")
    return name if name in _GPT6_BASES else None


def gpt6_kind(model_id: str) -> Gpt6Kind | None:
    """Classify an OpenAI ID that uses the GPT-6.2-and-later Responses contract.

    ``domain`` covers the healthcare and law configurations of a profiled model.
    ``restricted`` covers GPT-6.2 Cyber and any other specialized variant.
    """
    name = _gpt6_name(model_id)
    base = gpt6_base(name)
    if base is not None:
        return "general" if name == base else "domain"
    match = _GPT_VERSION.fullmatch(name)
    if match is None:
        return None
    version = (int(match[1]), int(match[2] or 0))
    if version < (6, 2) and not any(name.startswith(known + "-") for known in _GPT6_BASES):
        return None
    suffix = [token for token in match[3].split("-") if token]
    if len(suffix) > 1 or _GPT6_SPECIALIZED.intersection(suffix):
        return "restricted"
    return "general"


def is_gpt6_family(model_id: str) -> bool:
    """Whether an OpenAI ID uses the GPT-6.2-and-later Responses contract."""
    return gpt6_kind(model_id) is not None


def is_kimi_k3_family(model_id: str) -> bool:
    """Kimi K3 and later configure reasoning with top-level reasoning_effort."""
    match = _KIMI_VERSION.match(_normalize(model_id))
    return match is not None and int(match[1]) >= 3


def is_later_claude(model_id: str) -> bool:
    """Whether a Claude ID is newer than the 5.5 and Fable/Mythos 5.2 generation."""
    match = _CLAUDE_VERSION.match(_normalize(model_id))
    if match is None:
        return False
    version = (int(match[2]), int(match[3] or 0))
    return version > ((5, 2) if match[1] in ("fable", "mythos") else (5, 5))


def is_later_gemini(model_id: str) -> bool:
    """Whether a general Gemini ID belongs to generation 4+ or the unversioned naming."""
    normalized = _normalize(model_id).rsplit("/", 1)[-1]
    if _GEMINI_SPECIALIZED.intersection(normalized.split("-")):
        return False
    match = _GEMINI_VERSION.match(normalized)
    if match is not None:
        return int(match[1]) >= 4
    return re.match(r"gemini-[a-z]", normalized) is not None and _GEMINI_LEGACY.fullmatch(normalized) is None


def is_later_deepseek(model_id: str) -> bool:
    """Whether an unprofiled DeepSeek ID follows the V4.1 Flash contract.

    Covers V4.1 and later IDs and unversioned aliases such as ``deepseek-pro``.
    """
    normalized = _normalize(model_id)
    if _DEEPSEEK_SPECIALIZED.intersection(normalized.split("-")):
        return False
    match = _DEEPSEEK_VERSION.match(normalized)
    if match is not None:
        return (int(match[1]), int(match[2] or 0)) >= (4, 1)
    return re.fullmatch(r"deepseek-(?!chat$|reasoner$|coder|r\d)[a-z]+(?:-[a-z0-9.]+)*", normalized) is not None


def is_qwen4_family(model_id: str) -> bool:
    """Whether a general Qwen ID belongs to generation 4 or later."""
    match = _QWEN_VERSION.fullmatch(_normalize(model_id))
    if match is None or int(match[1]) < 4:
        return False
    return not _QWEN_SPECIALIZED.intersection(match[2].split("-"))
