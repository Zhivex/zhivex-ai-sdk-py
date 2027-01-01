"""OpenRouter reasoning_details on Chat Completions."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

_FIELDS = {"reasoning.text": "text", "reasoning.summary": "summary"}


def chat_reasoning_details(message: dict[str, Any], provider: str) -> dict[str, Any] | None:
    if provider != "openrouter":
        return None
    details = message.get("reasoning_details")
    if isinstance(details, list) and details:
        return {"reasoning_details": deepcopy(details)}
    if isinstance(message.get("reasoning"), str) and message["reasoning"]:
        return {"reasoning": message["reasoning"]}
    return None


def merge_reasoning_details(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Join streamed chunks of the same text or summary block; encrypted blocks stay separate."""
    if len(chunks) == 1:
        return deepcopy(chunks[0])
    merged: list[dict[str, Any]] = []
    text = ""
    for chunk in chunks:
        text += chunk.get("reasoning") or ""
        for detail in chunk.get("reasoning_details") or []:
            if not isinstance(detail, dict):
                continue
            field = _FIELDS.get(str(detail.get("type")))
            last = merged[-1] if merged else None
            if (
                field and last is not None and last.get("type") == detail.get("type")
                and last.get("index") == detail.get("index") and not last.get("signature")
            ):
                last[field] = (last.get(field) or "") + (detail.get(field) or "")
                last.update({key: deepcopy(value) for key, value in detail.items() if key != field and value is not None})
            else:
                merged.append(deepcopy(detail))
    if merged:
        return {"reasoning_details": merged}
    return {"reasoning": text} if text else {}
