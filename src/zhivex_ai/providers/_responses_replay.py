"""Replay Responses reasoning items and assistant phases in their original order."""

from __future__ import annotations

import re
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from ..types import ModelMessage, ProviderDataPart, StreamProviderDataEvent, TextPart, ToolCallPart

LAYOUT_TYPE = "responses_layout"
ENCRYPTED_REASONING = "reasoning.encrypted_content"

_REPLAY_PROVIDERS = frozenset({"openai", "azure-openai", "openrouter", "meta", "qwen", "vllm", "ollama"})
_PHASE_PROVIDERS = frozenset({"openai", "azure-openai", "openrouter", "meta"})
_PHASES = ("commentary", "final_answer")
_CONTENT_PARTS = ("text", "image", "file")
_GPT_VERSION = re.compile(r"gpt-(\d+)(?:\.(\d+))?(?:-|$)")


def supports_replay(provider: str) -> bool:
    return provider in _REPLAY_PROVIDERS


def _texts(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    texts = [entry.get("text") if isinstance(entry, dict) else entry for entry in value]
    return [text for text in texts if isinstance(text, str) and text]


def _summary(value: Any) -> list[dict[str, str]]:
    return [{"type": "summary_text", "text": text} for text in _texts(value)]


def reasoning_input(item: Any, provider: str, *, verbatim: bool = False) -> dict[str, Any] | None:
    """Return the input form of a reasoning output item, or None when it cannot be replayed."""
    if not isinstance(item, dict) or item.get("type") != "reasoning" or provider not in _REPLAY_PROVIDERS:
        return None
    if verbatim:
        return deepcopy(item)
    item_id = item.get("id") if isinstance(item.get("id"), str) and item.get("id") else None
    encrypted = item.get("encrypted_content")
    encrypted = encrypted if isinstance(encrypted, str) and encrypted else None
    identity = {"id": item_id} if item_id else {}
    if provider in ("openai", "azure-openai"):
        return deepcopy(item) if encrypted else None
    if provider == "meta":
        if not encrypted:
            return None
        return {"type": "reasoning", **identity, "summary": _summary(item.get("summary")), "encrypted_content": encrypted}
    if provider == "openrouter":
        if not (encrypted or item.get("signature") or _texts(item.get("content")) or _texts(item.get("summary"))):
            return None
        replay = {key: deepcopy(value) for key, value in item.items() if value is not None}
        replay.setdefault("summary", [])
        return replay
    content, summary = _texts(item.get("content")), _texts(item.get("summary"))
    if provider == "qwen":
        if not item_id or not (summary or content or encrypted):
            return None
        replay = {"type": "reasoning", "id": item_id, "summary": _summary(summary or content)}
        if encrypted:
            replay["encrypted_content"] = encrypted
        return replay
    text = "\n".join(content or summary)
    if not text:
        return None
    if provider == "vllm":
        # vLLM rejects encrypted content and reads only the first content entry.
        return {"type": "reasoning", **identity, "summary": [], "content": [{"type": "reasoning_text", "text": text}]}
    return {"type": "reasoning", **identity, "summary": [{"type": "summary_text", "text": text}]}


def message_phase(item: dict[str, Any], provider: str) -> str | None:
    phase = item.get("phase")
    return phase if provider in _PHASE_PROVIDERS and phase in _PHASES else None


def _data(part: Any, provider: str) -> dict[str, Any]:
    if isinstance(part, ProviderDataPart) and part.provider == provider and isinstance(part.data, dict):
        return part.data
    return {}


def _call_key(item: dict[str, Any]) -> str:
    return str(item.get("call_id") or item.get("id") or "")


def _message_text(item: dict[str, Any]) -> str:
    return "".join(
        str(entry["text"]) for entry in item.get("content") or []
        if isinstance(entry, dict) and entry.get("type") in ("output_text", "text") and entry.get("text")
    )


class StreamReplay:
    """Collect completed reasoning items and the output order of one Responses stream."""

    def __init__(self, provider: str, *, verbatim: bool = False) -> None:
        self.provider = provider
        self.verbatim = verbatim
        self.enabled = supports_replay(provider)
        self._items: dict[Any, dict[str, Any]] = {}
        self._done: set[Any] = set()
        self._order: dict[Any, int] = {}
        self._streamed = 0
        self._flushed = False

    def observe(self, event: dict[str, Any]) -> None:
        if not self.enabled:
            return
        kind = event.get("type")
        if kind == "response.output_text.delta":
            self._streamed += len(str(event.get("delta") or ""))
        elif kind in ("response.output_item.added", "response.output_item.done"):
            item = event.get("item")
            if isinstance(item, dict):
                self._record(item, event.get("output_index"), done=kind == "response.output_item.done")

    def _record(self, item: dict[str, Any], index: Any, *, done: bool) -> None:
        key = item.get("id") or item.get("call_id") or index
        if key is None:
            key = len(self._items)
        self._order.setdefault(key, index if isinstance(index, int) else len(self._order))
        if key in self._done and not done:
            return
        previous = self._items.get(key, {})
        merged = {**previous, **item}
        if previous.get("encrypted_content") and not item.get("encrypted_content"):
            merged["encrypted_content"] = previous["encrypted_content"]
        if previous.get("phase") and not item.get("phase"):
            merged["phase"] = previous["phase"]
        self._items[key] = merged
        if done:
            self._done.add(key)

    def finish(self, response: dict[str, Any] | None = None, *, emit_reasoning: bool = True) -> list[StreamProviderDataEvent]:
        """Return the events that complete the replayable history of this stream."""
        if not self.enabled or self._flushed:
            return []
        self._flushed = True
        response = response or {}
        if response.get("status") == "failed":
            return []
        output = response.get("output")
        if isinstance(output, list) and output:
            for index, item in enumerate(output):
                if isinstance(item, dict):
                    self._record(item, index, done=True)
                    key = item.get("id") or item.get("call_id") or index
                    self._order[key] = index
        keys = sorted(self._items, key=lambda key: self._order[key])
        events: list[StreamProviderDataEvent] = []
        layout: list[dict[str, Any]] = []
        useful = False
        total = 0
        for key in keys:
            item = self._items[key]
            kind = item.get("type")
            if kind == "reasoning":
                if key not in self._done:
                    continue
                replayable = reasoning_input(item, self.provider, verbatim=self.verbatim) is not None
                if emit_reasoning and (replayable or self.provider == "meta"):
                    events.append(StreamProviderDataEvent(provider=self.provider, data=deepcopy(item)))
                if replayable:
                    useful = True
                    layout.append({"type": "reasoning", "id": str(item.get("id") or "")})
            elif kind == "message":
                length = len(_message_text(item))
                if not length:
                    continue
                total += length
                entry: dict[str, Any] = {"type": "message", "chars": length}
                phase = message_phase(item, self.provider)
                if phase:
                    useful = True
                    entry["phase"] = phase
                layout.append(entry)
            elif kind in ("program", "program_output"):
                layout.append({"type": "item", "id": str(item.get("id") or kind)})
            elif isinstance(kind, str) and kind.endswith("_call"):
                layout.append({"type": "call", "id": _call_key(item) or kind})
        if useful and total != self._streamed:
            # The terminal output does not describe the streamed text; keep one message block.
            position = next((i for i, entry in enumerate(layout) if entry["type"] == "message"), None)
            if position is None:
                position = next((i for i, entry in enumerate(layout) if entry["type"] != "reasoning"), len(layout))
            layout = [entry for entry in layout if entry["type"] != "message"]
            if self._streamed:
                layout.insert(min(position, len(layout)), {"type": "message", "chars": self._streamed})
        if useful:
            events.append(StreamProviderDataEvent(provider=self.provider, data={"type": LAYOUT_TYPE, "items": layout}))
        return events


def _layout_key(part: Any, provider: str) -> tuple[str, str] | None:
    if isinstance(part, ToolCallPart):
        return "call", str(part.tool_call.id)
    data = _data(part, provider)
    if data.get("type") == "reasoning":
        return "reasoning", str(data.get("id") or "")
    if data.get("type") in ("program", "program_output"):
        return "item", str(data.get("id") or data["type"])
    return None


def restore_layout(parts: list[Any]) -> list[Any]:
    """Put streamed parts back in output order and drop the layout marker."""
    marker = next((
        part for part in parts
        if isinstance(part, ProviderDataPart) and isinstance(part.data, dict) and part.data.get("type") == LAYOUT_TYPE
    ), None)
    if marker is None:
        return parts
    provider = marker.provider
    rest = [part for part in parts if part is not marker]
    entries = [entry for entry in marker.data.get("items") or [] if isinstance(entry, dict)]
    text = "".join(part.text for part in rest if isinstance(part, TextPart))
    lengths: list[Any] = [entry.get("chars") for entry in entries if entry.get("type") == "message"]
    if not all(isinstance(length, int) and length >= 0 for length in lengths) or sum(lengths) != len(text):
        return rest

    pending: list[tuple[tuple[str, str], Any]] = []
    others: list[Any] = []
    for part in rest:
        if isinstance(part, TextPart):
            continue
        key = _layout_key(part, provider)
        if key is None:
            others.append(part)
        else:
            pending.append((key, part))

    ordered: list[Any] = []
    offset = 0
    for entry in entries:
        if entry.get("type") == "message":
            chunk = text[offset:offset + entry["chars"]]
            offset += entry["chars"]
            phase = message_phase(entry, provider)
            ordered.append(TextPart(text=chunk, provider_metadata={"phase": phase} if phase else {}))
            continue
        key = (str(entry.get("type")), str(entry.get("id") or ""))
        match = next((index for index, (candidate, _) in enumerate(pending) if candidate == key), None)
        if match is not None:
            ordered.append(pending.pop(match)[1])
    return [*others, *ordered, *(part for _, part in pending)]


def needs_ordered_replay(message: ModelMessage, provider: str, *, verbatim: bool = False) -> bool:
    if message.role != "assistant" or not supports_replay(provider):
        return False
    needed = False
    for part in message.parts:
        metadata = part.tool_call.provider_metadata if isinstance(part, ToolCallPart) else getattr(part, "provider_metadata", {})
        data = _data(part, provider)
        if metadata.get("openai_multi_agent_item") or data.get("type") == "openai_multi_agent_item":
            return False
        if (
            data.get("type") == LAYOUT_TYPE
            or reasoning_input(data, provider, verbatim=verbatim) is not None
            or (isinstance(part, TextPart) and message_phase(metadata, provider))
        ):
            needed = True
    return needed


def ordered_items(
    message: ModelMessage,
    provider: str,
    *,
    content: Callable[[list[Any]], Any],
    call: Callable[[ToolCallPart], dict[str, Any] | None],
    other: Callable[[Any], list[dict[str, Any]]] = lambda part: [],
    message_item: Callable[[Any], dict[str, Any]] = lambda body: {"type": "message", "role": "assistant", "content": body},
    verbatim: bool = False,
) -> list[dict[str, Any]]:
    """Serialize one assistant turn, keeping reasoning, messages and calls in output order."""
    items: list[dict[str, Any]] = []
    group: list[Any] = []
    phase: str | None = None

    def flush() -> None:
        nonlocal group, phase
        body = content(group) if group else None
        if body:
            item = message_item(body)
            if phase:
                item["phase"] = phase
            items.append(item)
        group, phase = [], None

    for part in restore_layout(list(message.parts)):
        if getattr(part, "type", None) in _CONTENT_PARTS:
            current = message_phase(part.provider_metadata, provider) if isinstance(part, TextPart) else None
            if group and current != phase:
                flush()
            group.append(part)
            phase = current
            continue
        if isinstance(part, ToolCallPart):
            mapped = call(part)
            produced = [mapped] if mapped is not None else []
        else:
            data = _data(part, provider)
            if data.get("type") == "reasoning":
                mapped = reasoning_input(data, provider, verbatim=verbatim)
                produced = [mapped] if mapped is not None else []
            else:
                produced = other(part)
        if produced:
            flush()
            items.extend(produced)
    flush()
    if verbatim:
        return items
    # A reasoning item must be followed by the message or call it produced.
    while items and items[-1].get("type") == "reasoning":
        items.pop()
    return items


def uses_developer_instructions(provider: str, model_id: str, options: dict[str, Any]) -> bool:
    """GPT-6.2 and later append top-level instructions after the input, outside the prompt cache."""
    if provider not in ("openai", "azure-openai"):
        return False
    # Stored conversations would accumulate a copy per request; explicit overrides keep their meaning.
    if any(options.get(key) is not None for key in ("previous_response_id", "conversation", "instructions", "input")):
        return False
    match = _GPT_VERSION.match(model_id.strip().lower())
    return match is not None and (int(match[1]), int(match[2] or 0)) >= (6, 2)


def with_developer_instructions(
    messages: list[ModelMessage], serialize: Callable[[list[ModelMessage]], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Serialize history with system messages as developer messages in their original position."""
    items: list[dict[str, Any]] = []
    pending: list[ModelMessage] = []
    instructions: list[str] = []

    def flush() -> None:
        text = "\n".join(instructions)
        if text:
            items.append({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]})
        instructions.clear()

    for message in messages:
        if message.role == "system":
            if pending:
                items.extend(serialize(pending))
                pending = []
            instructions.extend(part.text for part in message.parts if isinstance(part, TextPart) and part.text)
        else:
            flush()
            pending.append(message)
    flush()
    items.extend(serialize(pending))
    return items
