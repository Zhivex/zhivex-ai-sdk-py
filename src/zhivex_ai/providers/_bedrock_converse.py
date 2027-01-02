"""Model-aware Converse layer over the base Bedrock adapter."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import AsyncIterable, AsyncIterator
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, cast

from ..errors import ConfigurationError, UnsupportedFeatureError, ValidationError
from ..messages import serialize_json_value, validate_message_parts
from ..schema import create_schema_adapter
from ..types import (
    GenerateResult,
    ImagePart,
    ModelCapabilities,
    ModelGenerateInput,
    ModelMessage,
    ProviderDataPart,
    StreamEvent,
    StreamFinishEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    TextPart,
    ToolCallPart,
    ToolChoiceName,
)
from . import bedrock as _bedrock
from ._bedrock_profiles import BedrockProfile, converse_reasoning
from ._chat_completions import _image_url
from ._payload import drop_none
from .anthropic import _anthropic_finish_reason, _anthropic_schema, _gate_later_claude_stream
from .openai_compat import _normalize_openai_strict_tool_schema

_ROUTE = "bedrock:converse"
_HIDDEN = "anthropic_raw_block"


def is_native(input: ModelGenerateInput) -> bool:
    return input.structured_output is not None and input.structured_output.mode == "native"


def cache_marker(part: Any) -> Any:
    return (getattr(part, "provider_metadata", None) or {}).get("cache_control")


async def buffered_events(result: GenerateResult) -> AsyncIterator[StreamEvent]:
    """Replay a completed result as stream events."""
    for message in result.messages or []:
        for part in message.parts:
            if isinstance(part, TextPart):
                yield StreamTextDeltaEvent(text_delta=part.text, provider_metadata=part.provider_metadata)
            elif isinstance(part, ToolCallPart):
                yield StreamToolCallEvent(tool_call=part.tool_call)
            elif isinstance(part, ProviderDataPart):
                yield StreamProviderDataEvent(provider=part.provider, data=part.data)
    yield StreamFinishEvent(finish_reason=result.finish_reason, provider_finish_reason=result.provider_finish_reason,
                            usage=result.usage)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _reasoning_data(profile: BedrockProfile, text: str = "", signature: str | None = None,
                    redacted: bytes | str | None = None) -> dict[str, Any] | None:
    data: dict[str, Any] = {"type": "reasoning", "route_id": _ROUTE, "model_id": profile.model}
    if redacted:
        encoded = redacted if isinstance(redacted, str) else base64.b64encode(bytes(redacted)).decode("ascii")
        return {**data, "encrypted_content": encoded}
    if not text and not signature:
        return None
    data["reasoning_content"] = text
    if signature:
        data.update(signature=signature, digest_id=_digest(text))
    return data


def _parse_reasoning(profile: BedrockProfile, block: Any) -> dict[str, Any] | None:
    if not isinstance(block, dict):
        return None
    inner = block.get("reasoningText") or {}
    return _reasoning_data(profile, str(inner.get("text") or ""), inner.get("signature"), block.get("redactedContent"))


def _replay(profile: BedrockProfile, part: ProviderDataPart) -> list[dict[str, Any]]:
    data = part.data
    if (part.provider != "bedrock" or not isinstance(data, dict) or data.get("route_id") != _ROUTE
            or data.get("model_id") != profile.model or not profile.replays_reasoning):
        return []
    if data.get("encrypted_content"):
        return [{"reasoningContent": {"redactedContent": base64.b64decode(data["encrypted_content"])}}]
    text, signature = data.get("reasoning_content") or "", data.get("signature")
    # Converse rejects a signed block whose text changed, for example after redaction.
    if not signature or data.get("digest_id") != _digest(text):
        return []
    return [{"reasoningContent": {"reasoningText": {"text": text, "signature": signature}}}]


def _cache_point(marker: Any, profile: BedrockProfile) -> dict[str, Any]:
    ttl = marker.get("ttl") if isinstance(marker, dict) else None
    return {"cachePoint": {"type": "default", **({"ttl": "1h"} if ttl == "1h" and profile.family == "claude" else {})}}


def _caches(profile: BedrockProfile, section: str) -> bool:
    return profile.family in ("claude", "nova") or (profile.family == "ergo" and section == "system")


def _blocks(profile: BedrockProfile, message: ModelMessage, replay: bool) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    previous_text = False
    for part in message.parts:
        merged_hidden = isinstance(part, TextPart) and not part.text
        mapped: list[dict[str, Any]]
        if isinstance(part, ProviderDataPart):
            mapped = _replay(profile, part) if replay and message.role == "assistant" else []
        elif isinstance(part, TextPart) and not part.text and isinstance(hidden := part.provider_metadata.get(_HIDDEN), dict):
            mapped = [{"text": hidden["text"]}] if hidden.get("text") else []
        else:
            if isinstance(part, ImagePart) and not part.image.startswith(("data:", "http://", "https://")):
                part = replace(part, image=_image_url(part))
            mapped = _bedrock._map_message_part(part)
            for block in mapped:
                content = (block.get("toolResult") or {}).get("content")
                if content and profile.family not in ("claude", "nova") and block["toolResult"].pop("status", None):
                    # Only Claude and Nova accept toolResult.status.
                    if "text" in content[0]:
                        content[0] = {"text": f"Error: {content[0]['text']}"}
                if content and "json" in content[0]:
                    value = serialize_json_value(content[0]["json"])
                    # Converse accepts only JSON objects in toolResult.json.
                    content[0] = {"json": value} if isinstance(value, dict) else {
                        "text": value if isinstance(value, str) and value else json.dumps(value, ensure_ascii=False)}
        if not mapped:
            continue
        is_text = "text" in mapped[0] and message.role == "assistant"
        if is_text and previous_text and not merged_hidden:
            # Streamed deltas are stored separately; replay them as one block.
            blocks[-1] = {"text": blocks[-1]["text"] + mapped[0]["text"]}
        else:
            blocks.extend(mapped)
        previous_text = is_text and not merged_hidden
        marker = cache_marker(part)
        if marker and _caches(profile, "messages"):
            blocks.append(_cache_point(marker, profile))
            previous_text = False
    return blocks


def _system(profile: BedrockProfile, messages: list[ModelMessage]) -> list[dict[str, Any]] | None:
    parts = [part for m in messages if m.role == "system" for part in m.parts if isinstance(part, TextPart)]
    if not _caches(profile, "system") or not any(cache_marker(part) for part in parts):
        return _bedrock._system_blocks(messages)
    blocks: list[dict[str, Any]] = []
    for part in parts:
        if part.text:
            blocks.append({"text": part.text})
            if cache_marker(part):
                blocks.append(_cache_point(cache_marker(part), profile))
    return blocks or None


def _schema(profile: BedrockProfile, schema: Any) -> dict[str, Any]:
    if profile.family == "gpt":
        return _normalize_openai_strict_tool_schema(create_schema_adapter(schema).json_schema())
    return _anthropic_schema(schema)


def _section(options: dict[str, Any], key: str) -> dict[str, Any]:
    value = options.get(key) or {}
    if not isinstance(value, dict):
        raise ValidationError(f'provider_options["{key}"] must be an object.')
    return deepcopy(value)


def _merge(target: dict[str, Any], fields: dict[str, Any]) -> None:
    for key, value in fields.items():
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            if key == "thinking" and current.get("type") not in (None, value.get("type")):
                raise ValidationError('reasoning conflicts with additionalModelRequestFields["thinking"].')
            target[key] = {**current, **value}
        else:
            target[key] = value


def _tool_config(profile: BedrockProfile, input: ModelGenerateInput, thinking: Any) -> dict[str, Any] | None:
    config = _bedrock._map_tool_config(input)
    if config is None:
        return None
    forced = input.tool_choice == "required" or isinstance(input.tool_choice, ToolChoiceName)
    if forced and profile.auto_tool_choice_only:
        raise UnsupportedFeatureError(f'{profile.label} supports tool_choice "auto" or "none" only.')
    if forced and isinstance(thinking, dict) and thinking.get("type") == "enabled":
        raise UnsupportedFeatureError("Claude manual extended thinking does not support forced tool choice.")
    tools: list[dict[str, Any]] = []
    for definition, tool in zip((input.tools or {}).values(), config["tools"], strict=False):
        spec = tool["toolSpec"]
        if getattr(definition, "strict", None) and profile.structured:
            spec["strict"] = True
            spec["inputSchema"] = {"json": _schema(profile, cast(Any, definition).schema)}
        tools.append(tool)
        marker = getattr(definition, "cache_control", None)
        if marker and profile.family in ("claude", "ergo"):
            tools.append(_cache_point(marker, profile))
    return {**config, "tools": tools}


def converse_payload(model_id: str, profile: BedrockProfile, input: ModelGenerateInput) -> dict[str, Any]:
    options = dict(input.provider_options or {})
    extra = _section(options, "additionalModelRequestFields")
    output = _section(options, "outputConfig")
    if profile.fixed_sampling and input.temperature not in (None, 1, 1.0):
        raise UnsupportedFeatureError(f"{profile.label} accepts temperature 1.0 only; leave it unset.")
    if input.reasoning is not None:
        if profile.family == "ergo":
            raise UnsupportedFeatureError(f'{profile.label} accepts reasoning on api_mode="responses" or "chat-completions".')
        _merge(extra, converse_reasoning(profile, input.reasoning, max_tokens=input.max_tokens,
                                         temperature=input.temperature))
    thinking = extra.get("thinking")
    kind = thinking.get("type") if isinstance(thinking, dict) else None
    effort = (extra.get("output_config") or {}).get("effort") if isinstance(extra.get("output_config"), dict) else None
    if profile.off_capped and kind in ("disabled", "between_tools") and (effort or output.get("effort")) in ("xhigh", "max"):
        raise UnsupportedFeatureError(f'{profile.label} can disable thinking only at effort "high" or below.')
    config = input.structured_output
    if config is not None and config.mode == "native":
        if not profile.structured:
            raise UnsupportedFeatureError(f"{profile.label} does not support native structured output.")
        output["textFormat"] = {"type": "json_schema", "structure": {"jsonSchema": drop_none({
            "schema": json.dumps(_schema(profile, config.schema)),
            "name": re.sub(r"[^a-zA-Z0-9_-]", "_", config.name or "response")[:64],
            "description": config.description,
        })}}
        if profile.family == "gpt":
            _merge(extra, {"text": {"format": {"strict": True}}})
    as_text = input.tool_choice == "none" and not options.get("toolConfig")
    # Rewriting tool blocks changes the prefix that thinking is bound to.
    replay = not as_text and kind != "disabled"
    messages = []
    for message in input.messages:
        if message.role == "system":
            continue
        content = _blocks(profile, message, replay)
        if as_text:
            content = [_bedrock._tool_block_as_text(block) for block in content]
        if content or not any(isinstance(part, ProviderDataPart) for part in message.parts):
            messages.append({"role": "assistant" if message.role == "assistant" else "user", "content": content})
    payload = drop_none({
        "modelId": model_id,
        "messages": messages,
        "system": _system(profile, input.messages),
        "inferenceConfig": drop_none({"temperature": input.temperature, "maxTokens": input.max_tokens}) or None,
        "toolConfig": None if "toolConfig" in options else _tool_config(profile, input, thinking),
        **options,
    })
    if extra:
        payload["additionalModelRequestFields"] = extra
    if output:
        payload["outputConfig"] = output
    return payload


class _Prepared:
    """Hands a prepared payload to the base adapter."""

    def __init__(self, client: Any, payload: dict[str, Any]) -> None:
        self.client, self.payload = client, payload
        self.pending: list[StreamEvent] = []
        self.profile = BedrockProfile("")
        self._buffers: dict[int, dict[str, Any]] = {}
        self.source: AsyncIterator[dict[str, Any]] | None = None
        self.text_index: int | None = None
        self.starts: list[StreamEvent] = []
        self.new_block = False

    async def converse(self, _: dict[str, Any]) -> dict[str, Any]:
        return await self.client.converse(self.payload)

    def _flush(self, index: int) -> None:
        buffer = self._buffers.pop(index, None)
        if buffer:
            data = _reasoning_data(self.profile, buffer["text"], buffer["signature"] or None, buffer["redacted"])
            if data:
                self.pending.append(StreamProviderDataEvent(provider="bedrock", data=data))

    async def converse_stream(self, _: dict[str, Any]) -> AsyncIterable[dict[str, Any]]:
        self.source = self._observe(await self.client.converse_stream(self.payload))
        return self.source

    async def _observe(self, source: AsyncIterable[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        try:
            async for event in source:
                delta_event = event.get("contentBlockDelta")
                if isinstance(delta_event, dict):
                    index = int(delta_event.get("contentBlockIndex") or 0)
                    delta = (delta_event.get("delta") or {}).get("reasoningContent")
                    if isinstance(delta, dict):
                        buffer = self._buffers.setdefault(index, {"text": "", "signature": "", "redacted": b""})
                        buffer["text"] += delta.get("text") or ""
                        buffer["signature"] += delta.get("signature") or ""
                        chunk = delta.get("redactedContent")
                        if chunk:
                            buffer["redacted"] += base64.b64decode(chunk) if isinstance(chunk, str) else bytes(chunk)
                        continue
                    for other in list(self._buffers):
                        self._flush(other)
                    if (delta_event.get("delta") or {}).get("text"):
                        self.new_block, self.text_index = index != self.text_index, index
                elif isinstance(event.get("contentBlockStop"), dict):
                    self.text_index = None
                    self._flush(int(event["contentBlockStop"].get("contentBlockIndex") or 0))
                elif "contentBlockStart" in event or "messageStop" in event:
                    for other in list(self._buffers):
                        self._flush(other)
                yield event
        finally:
            close = getattr(source, "aclose", None)
            if close is not None:
                await close()


def _drain(prepared: _Prepared) -> list[StreamEvent]:
    events, prepared.pending = prepared.pending, []
    return events


@dataclass
class BedrockConverseModel:
    model_id: str
    client: Any
    profile: BedrockProfile
    capabilities: ModelCapabilities
    provider: str = "bedrock"

    def _prepare(self, input: ModelGenerateInput) -> tuple[_Prepared, Any, ModelGenerateInput]:
        validate_message_parts(self, input.messages)
        prepared = _Prepared(self.client, converse_payload(self.model_id, self.profile, input))
        prepared.profile = self.profile
        delegate = _bedrock.BedrockLanguageModel(provider=self.provider, model_id=self.model_id, client=prepared)
        return prepared, delegate, replace(input, messages=[], tools=None, tool_choice=None, reasoning=None,
                                           provider_options=None)

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        _, delegate, inner = self._prepare(input)
        result = await delegate.generate(inner)
        content = ((result.raw_response.get("output") or {}).get("message") or {}).get("content") or []
        last_text = max((i for i, block in enumerate(content) if block.get("text")), default=-1)
        reason = result.provider_finish_reason
        later = self.profile.family == "claude" and self.profile.later
        hide = later and is_native(input)
        drop_calls = later and reason not in (None, "tool_use")
        parts: list[Any] = []
        for index, block in enumerate(content):
            if block.get("text"):
                parts.append(TextPart(text="", provider_metadata={_HIDDEN: {"type": "text", "text": block["text"]}})
                             if hide and (index != last_text or reason == "schema_enforcement_failed")
                             else TextPart(text=block["text"]))
            elif (data := _parse_reasoning(self.profile, block.get("reasoningContent"))) is not None:
                parts.append(ProviderDataPart(provider=self.provider, data=data))
            elif (call := _bedrock._parse_tool_use(block)) is not None and not drop_calls:
                parts.append(call)
        text = "".join(part.text for part in parts if isinstance(part, TextPart))
        return replace(result, text=text, messages=[ModelMessage(role="assistant", parts=parts)] if parts else [],
                       finish_reason=_anthropic_finish_reason(reason) if later else result.finish_reason)

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        if is_native(input) and not self.profile.streams_structured:
            # AWS documents JSON Schema output for non-streaming calls only on these models.
            return buffered_events(await self.generate(input))
        if getattr(self.client, "converse_stream", None) is None:
            raise ConfigurationError("Bedrock streaming requires a client with async converse_stream(payload).")
        prepared, delegate, inner = self._prepare(input)
        events = aiter(await delegate.stream(inner))
        later = self.profile.family == "claude" and self.profile.later

        async def merged() -> AsyncIterator[StreamEvent]:
            async for event in events:
                for ready in _drain(prepared):
                    yield ready
                if isinstance(event, StreamTextDeltaEvent) and prepared.new_block:
                    prepared.starts.append(event)
                elif later and isinstance(event, StreamFinishEvent):
                    event = replace(event, finish_reason=_anthropic_finish_reason(event.provider_finish_reason))
                yield event

        async def generator() -> AsyncIterator[StreamEvent]:
            try:
                source = (_gate_later_claude_stream(merged(), structured=is_native(input), block_starts=prepared.starts)
                          if later else merged())
                async for event in source:
                    yield event
            finally:
                close = getattr(prepared.source, "aclose", None)
                if close is not None:
                    await close()

        return generator()
