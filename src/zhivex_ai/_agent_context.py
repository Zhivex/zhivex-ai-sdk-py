"""Shared message context formatting, without runtime dependencies."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from .types import ModelMessage, TextPart

if TYPE_CHECKING:
    from ._agent_contracts import SummaryConfig


def _text_from_message(message: ModelMessage) -> str:
    return "".join(part.text for part in message.parts if isinstance(part, TextPart))


def _message_text(messages: Iterable[ModelMessage]) -> str:
    chunks: list[str] = []
    for message in messages:
        text = _text_from_message(message).strip()
        if text:
            chunks.append(f"{message.role}: {text}")
    return "\n".join(chunks)


def _exceeds_summary_threshold(messages: list[ModelMessage], config: SummaryConfig) -> bool:
    if len(messages) > config.max_messages:
        return True
    if config.preserve_recent_messages <= 0 and messages:
        # Nothing is replayed verbatim, so the summary is the only carrier.
        return True
    text_length = sum(len(_text_from_message(message)) for message in messages)
    return text_length > config.max_summary_chars * 2


def _recent_window_start(messages: list[ModelMessage], preserve: int) -> int:
    """Index where the recent window begins, never between a tool call and its results."""
    if preserve <= 0:
        return len(messages)
    start = max(0, len(messages) - preserve)
    while start > 0 and messages[start].role == "tool":
        start -= 1
    return start
