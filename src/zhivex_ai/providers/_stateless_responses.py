"""Stateless Responses adapter for hosts that serve third-party models.

History stays on the client. Encrypted reasoning is replayed in its original
position, together with the ``phase`` of assistant messages.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .._http import Fetcher, ResponseLike
from .._sse import decode_sse_json, mark_truncated, parse_sse
from ..errors import ProviderHTTPError, UnsupportedFeatureError, ValidationError, ZhivexAIError, _response_headers
from ..messages import is_callable_tool_definition, serialize_json_value, validate_message_parts
from ..runtime import with_retry
from ..schema import create_schema_adapter
from ..types import (
    FilePart,
    FinishReason,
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
    ToolCall,
    ToolCallPart,
    ToolChoiceName,
    ToolResultPart,
)
from ._chat_completions import _image_url
from ._openai_responses_normalization import _parse_response_finish_reason, _parse_responses_usage
from ._payload import drop_none
from .openai_compat import _normalize_openai_strict_tool_schema, _serialize_tool_output

_REPLAY = "responses_replay"
_PHASE = "responses_phase"
_OWNED = ("model", "input", "stream", "store", "previous_response_id", "conversation", "background")
# The terminal event repeats the whole output, including encrypted reasoning.
_MAX_EVENT_BYTES = 16 * 1024 * 1024
_ALL_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class ResponsesProfile:
    """Host- and model-specific limits applied by the shared adapter."""

    route: str
    label: str
    efforts: tuple[str, ...] = _ALL_EFFORTS
    auto_tool_choice_only: bool = False
    developer_role: bool = False
    commentary_phase: bool = True
    replay_reasoning: bool = True
    request_encrypted_reasoning: bool = True
    validate: Callable[[dict[str, Any]], None] | None = None
    cache_breakpoints: bool = False
    schema: Callable[[Any], dict[str, Any]] | None = None


def _replay_meta(part: Any, route: str) -> dict[str, Any]:
    if isinstance(part, ProviderDataPart):
        data = part.data if isinstance(part.data, dict) else {}
    elif isinstance(part, ToolCallPart):
        data = part.tool_call.provider_metadata.get(_REPLAY) or {}
    else:
        data = (getattr(part, "provider_metadata", None) or {}).get(_REPLAY) or {}
    return data if isinstance(data, dict) and data.get("route") == route else {}


def _file_input(part: FilePart, label: str) -> dict[str, Any]:
    if part.data is None:
        raise UnsupportedFeatureError(f"{label} accepts inline file data only.")
    data = part.data if part.data.startswith("data:") else f"data:{part.media_type or 'application/pdf'};base64,{part.data}"
    return {"type": "input_file", "file_data": data, "filename": part.filename or "document"}


def _cached(part: Any) -> bool:
    return isinstance(part, TextPart) and bool(part.text) and bool(part.provider_metadata.get("cache_control"))


def _content(parts: list[Any], label: str, cache: bool = False) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, TextPart):
            if part.text:
                block: dict[str, Any] = {"type": "input_text", "text": part.text}
                if cache and _cached(part):
                    block["prompt_cache_breakpoint"] = {"mode": "explicit"}
                content.append(block)
        elif isinstance(part, ImagePart):
            content.append({"type": "input_image", "image_url": _image_url(part)})
        elif isinstance(part, FilePart):
            content.append(_file_input(part, label))
    return content


def _text(parts: list[Any]) -> str:
    return "".join(part.text for part in parts if isinstance(part, TextPart))


def _tool_output(part: ToolResultPart) -> dict[str, Any]:
    return {
        "type": "function_call_output",
        "call_id": part.tool_result.tool_call_id,
        "output": _serialize_tool_output(part.tool_result),
    }


def _assistant_items(message: ModelMessage, provider: str, profile: ResponsesProfile) -> list[dict[str, Any]]:
    parts = [
        part for part in message.parts
        if not isinstance(part, ProviderDataPart) or (part.provider == provider and _replay_meta(part, profile.route))
    ]
    if parts and all(isinstance(_replay_meta(part, profile.route).get("index"), int) for part in parts):
        parts.sort(key=lambda part: _replay_meta(part, profile.route)["index"])
    phases = {
        part.data.get("index"): part.data.get("phase")
        for part in parts if isinstance(part, ProviderDataPart) and part.data.get("type") == _PHASE
    }
    items: list[dict[str, Any]] = []
    group: list[Any] = []

    def flush() -> None:
        text = _text(group)
        if text:
            meta = _replay_meta(group[0], profile.route)
            phase = meta.get("phase") or phases.get(meta.get("index"))
            items.append(drop_none({"type": "message", "role": "assistant", "content": text, "phase": phase}))
        group.clear()

    for part in parts:
        if isinstance(part, TextPart):
            if group and _replay_meta(group[0], profile.route).get("index") != _replay_meta(part, profile.route).get("index"):
                flush()
            group.append(part)
            continue
        flush()
        if isinstance(part, ProviderDataPart):
            item = part.data.get("item")
            if profile.replay_reasoning and isinstance(item, dict) and item.get("encrypted_content"):
                items.append(drop_none({
                    "type": "reasoning", "id": item.get("id"),
                    "summary": deepcopy(item.get("summary") or []),
                    "encrypted_content": item["encrypted_content"],
                }))
        elif isinstance(part, ToolCallPart):
            if part.tool_call.provider_metadata.get("provider_managed"):
                continue
            items.append({
                "type": "function_call", "call_id": part.tool_call.id, "name": part.tool_call.name,
                "arguments": json.dumps(serialize_json_value(part.tool_call.input)),
            })
        elif isinstance(part, (ImagePart, FilePart)):
            raise UnsupportedFeatureError(f"{profile.label} does not accept media in assistant history.")
    flush()
    # Hosts reject reasoning that no assistant output follows.
    while items and items[-1]["type"] == "reasoning":
        items.pop()
    if profile.commentary_phase:
        followed_by_call = False
        for item in reversed(items):
            if item["type"] == "function_call":
                followed_by_call = True
            elif item["type"] == "message" and followed_by_call:
                item.setdefault("phase", "commentary")
    return items


def responses_input(messages: list[ModelMessage], provider: str, profile: ResponsesProfile) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            if profile.cache_breakpoints and any(_cached(part) for part in message.parts):
                items.append({"type": "message", "role": "developer" if profile.developer_role else "system",
                              "content": _content(message.parts, profile.label, True)})
            elif profile.developer_role and _text(message.parts):
                items.append({"type": "message", "role": "developer", "content": _text(message.parts)})
        elif message.role == "assistant":
            items.extend(_assistant_items(message, provider, profile))
        else:
            items.extend(_tool_output(part) for part in message.parts if isinstance(part, ToolResultPart))
            content = _content(message.parts, profile.label, profile.cache_breakpoints)
            if content:
                items.append({"type": "message", "role": "user", "content": content})
    return items


def _tools(input: ModelGenerateInput, profile: ResponsesProfile) -> list[dict[str, Any]]:
    tools = []
    for definition in (input.tools or {}).values():
        if not is_callable_tool_definition(definition):
            raise UnsupportedFeatureError(f"{profile.label} accepts client function tools only.")
        parameters = create_schema_adapter(definition.schema).json_schema()
        strict = bool(definition.strict)
        tools.append(drop_none({
            "type": "function", "name": definition.name, "description": definition.description,
            "parameters": (profile.schema(definition.schema) if profile.schema else
                           _normalize_openai_strict_tool_schema(parameters)) if strict else parameters,
            "strict": strict,
        }))
    return tools


def _merge(options: dict[str, Any], key: str, value: dict[str, Any] | None) -> None:
    if value is None:
        return
    current = options.get(key) or {}
    if not isinstance(current, dict):
        raise ValidationError(f'provider_options["{key}"] must be an object.')
    options[key] = {**current, **value}


def responses_body(model: str, provider: str, profile: ResponsesProfile, input: ModelGenerateInput, *, stream: bool) -> dict[str, Any]:
    body = deepcopy(input.provider_options or {})
    if body.get("store") is False:
        body.pop("store")
    for key in _OWNED:
        if key in body:
            raise UnsupportedFeatureError(f'{profile.label} uses stateless Responses and does not accept "{key}".')
    native_tools = body.pop("tools", None) or []
    if not isinstance(native_tools, list):
        raise ValidationError('provider_options["tools"] must be a list.')
    tools = [*_tools(input, profile), *native_tools]
    choice: Any = input.tool_choice
    if isinstance(choice, ToolChoiceName):
        choice = {"type": "function", "name": choice.tool_name}
    if choice is not None:
        body["tool_choice"] = choice
    if profile.auto_tool_choice_only and body.get("tool_choice") not in (None, "auto"):
        raise UnsupportedFeatureError(f'{profile.label} supports tool_choice="auto" only.')
    if input.reasoning is not None:
        if input.reasoning.budget_tokens is not None:
            raise UnsupportedFeatureError(f"{profile.label} uses reasoning.effort instead of token budgets.")
        if input.reasoning.effort is not None:
            _merge(body, "reasoning", {"effort": input.reasoning.effort})
    reasoning = body.get("reasoning") or {}
    if not isinstance(reasoning, dict):
        raise ValidationError('provider_options["reasoning"] must be an object.')
    effort = reasoning.get("effort")
    if effort is not None and effort not in profile.efforts:
        allowed = ", ".join(profile.efforts) or "no effort levels"
        raise UnsupportedFeatureError(f"{profile.label} does not support reasoning effort {effort!r} (supported: {allowed}).")
    config = input.structured_output
    if config is not None and config.mode == "native":
        _merge(body, "text", {"format": drop_none({
            "type": "json_schema", "name": config.name or "response", "description": config.description,
            "strict": True, "schema": profile.schema(config.schema) if profile.schema else
            _normalize_openai_strict_tool_schema(create_schema_adapter(config.schema).json_schema()),
        })})
    include = body.get("include") or []
    if not isinstance(include, list) or not all(isinstance(item, str) for item in include):
        raise ValidationError('provider_options["include"] must be a list of strings.')
    if profile.request_encrypted_reasoning:
        include = list(dict.fromkeys([*include, "reasoning.encrypted_content"]))
    instructions = None if profile.developer_role else "\n".join(
        _text(message.parts) for message in input.messages if message.role == "system" and _text(message.parts)
        and not (profile.cache_breakpoints and any(_cached(part) for part in message.parts))
    )
    body.update(drop_none({
        "instructions": instructions or None,
        "tools": tools or None,
        "include": include or None,
        "temperature": input.temperature,
        "max_output_tokens": input.max_tokens,
        "stream": True if stream else None,
    }))
    body.update({"model": model, "input": responses_input(input.messages, provider, profile), "store": False})
    if profile.validate is not None:
        profile.validate(body)
    return body


def _tool_call(item: dict[str, Any], provider: str, meta: dict[str, Any]) -> ToolCall:
    call_id, name = item.get("call_id") or item.get("id"), item.get("name")
    if not all(isinstance(value, str) and value.strip() for value in (call_id, name)):
        raise ValidationError(f"{provider} returned an incomplete function call.")
    arguments = item.get("arguments") or "{}"
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError as error:
        raise ValidationError(f"{provider} returned invalid function arguments.") from error
    if not isinstance(parsed, dict):
        raise ValidationError(f"{provider} function arguments must be a JSON object.")
    return ToolCall(id=str(call_id), name=str(name), input=parsed, provider_metadata={"provider": provider, _REPLAY: meta})


def _parse(payload: Any, provider: str, profile: ResponsesProfile) -> tuple[list[Any], FinishReason | None, str | None]:
    if not isinstance(payload, dict):
        raise ValidationError(f"{provider} returned an invalid Responses payload.")
    status = payload.get("status")
    if status in ("failed", "cancelled") or payload.get("error"):
        error = payload.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        raise ZhivexAIError(f"{provider} Responses generation failed" + (f" ({code})." if code else "."))
    if status not in ("completed", "incomplete"):
        raise ValidationError(f"{provider} returned a non-terminal Responses status {status!r}.")
    finish, raw_finish = _parse_response_finish_reason(payload)
    parts: list[Any] = []
    calls: set[str] = set()
    refused = False
    for index, item in enumerate(payload.get("output") or []):
        if not isinstance(item, dict):
            continue
        meta = {"route": profile.route, "index": index}
        kind = item.get("type")
        if kind == "message":
            for content in item.get("content") or []:
                if not isinstance(content, dict):
                    continue
                if content.get("type") == "refusal":
                    refused = True
                elif content.get("type") in ("output_text", "text") and content.get("text"):
                    parts.append(TextPart(text=str(content["text"]), provider_metadata={
                        _REPLAY: drop_none({**meta, "phase": item.get("phase")}),
                    }))
        elif kind == "function_call":
            if status != "completed" or item.get("status") not in (None, "completed"):
                raise ValidationError(f"{provider} returned an incomplete tool call.")
            call = _tool_call(item, provider, meta)
            if call.id in calls:
                raise ValidationError(f"{provider} returned duplicate tool call IDs.")
            calls.add(call.id)
            parts.append(ToolCallPart(tool_call=call))
        elif kind == "reasoning":
            parts.append(ProviderDataPart(provider=provider, data={"type": "reasoning", **meta, "item": deepcopy(item)}))
    if refused:
        return [part for part in parts if not isinstance(part, TextPart)], "refusal", "refusal"
    if calls:
        finish = "tool-calls"
    return parts, finish, raw_finish


@dataclass
class StatelessResponsesModel:
    provider: str
    model_id: str
    wire_model: str
    url: str
    fetch: Fetcher
    capabilities: ModelCapabilities
    profile: ResponsesProfile
    headers: dict[str, str] = field(default_factory=dict, repr=False)

    async def _send(self, input: ModelGenerateInput, stream: bool) -> ResponseLike:
        validate_message_parts(self, input.messages)
        if input.tools and not self.capabilities.tools:
            raise UnsupportedFeatureError(f"{self.profile.label} does not support tools.")
        body = responses_body(self.wire_model, self.provider, self.profile, input, stream=stream)

        async def request() -> ResponseLike:
            response = await self.fetch(
                self.url, headers={"content-type": "application/json", **self.headers},
                json_body=body, timeout_ms=input.timeout_ms, stream=stream,
            )
            if response.status_code >= 400:
                raise ProviderHTTPError(
                    f"{self.profile.label} request failed with status {response.status_code}.",
                    response.status_code, response_body=await response.text(),
                    response_headers=_response_headers(response),
                )
            return response

        return await with_retry(
            request, max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms if input.retry_backoff_ms is not None else 250,
        )

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        payload = await (await self._send(input, False)).json()
        parts, finish, raw_finish = _parse(payload, self.provider, self.profile)
        return GenerateResult(
            messages=[ModelMessage(role="assistant", parts=parts)], text=_text(parts),
            finish_reason=finish, provider_finish_reason=raw_finish,
            usage=_parse_responses_usage(payload), raw_response=payload,
        )

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        return self._events(await self._send(input, True))

    async def _events(self, response: ResponseLike) -> AsyncIterable[StreamEvent]:
        streamed: dict[int, str] = {}
        phases: dict[int, str] = {}
        done: dict[int, dict[str, Any]] = {}
        lines = response.iter_lines()
        try:
            async for event in parse_sse(lines, max_event_bytes=_MAX_EVENT_BYTES):
                if event.data == "[DONE]":
                    break
                payload = decode_sse_json(event.data)
                kind = payload.get("type") or event.event
                index = payload.get("output_index") or 0
                item = payload.get("item") or {}
                if kind == "error":
                    raise ZhivexAIError(f"{self.provider} Responses stream reported an error.")
                if kind == "response.output_item.added" and item.get("phase"):
                    phases[index] = item["phase"]
                elif kind == "response.output_item.done" and isinstance(item, dict):
                    done[index] = item
                elif kind == "response.output_text.delta" and payload.get("delta"):
                    streamed[index] = streamed.get(index, "") + payload["delta"]
                    yield StreamTextDeltaEvent(text_delta=payload["delta"], provider_metadata={
                        _REPLAY: drop_none({"route": self.profile.route, "index": index, "phase": phases.get(index)}),
                    })
                elif kind in ("response.completed", "response.incomplete", "response.failed"):
                    final = {"status": kind.removeprefix("response."), **(payload.get("response") or {})}
                    if not final.get("output") and done:
                        final["output"] = [done.get(i, {}) for i in range(max(done) + 1)]
                    for out in self._terminal(final, streamed, phases):
                        yield out
                    return
        finally:
            close = getattr(lines, "aclose", None)
            if close is not None:
                await close()
        raise mark_truncated(ZhivexAIError(f"{self.provider} Responses stream ended without a terminal event."))

    def _terminal(self, final: dict[str, Any], streamed: dict[int, str], phases: dict[int, str]) -> list[StreamEvent]:
        parts, finish, raw_finish = _parse(final, self.provider, self.profile)
        events: list[StreamEvent] = []
        texts: dict[int, tuple[str, Any]] = {}
        for part in parts:
            if isinstance(part, TextPart):
                meta = part.provider_metadata[_REPLAY]
                texts[meta["index"]] = (texts.get(meta["index"], ("", None))[0] + part.text, meta.get("phase"))
            elif isinstance(part, ToolCallPart):
                events.append(StreamToolCallEvent(tool_call=part.tool_call))
            else:
                events.append(StreamProviderDataEvent(provider=part.provider, data=part.data))
        for index, (text, phase) in texts.items():
            meta = {"route": self.profile.route, "index": index}
            if index not in streamed:
                events.append(StreamTextDeltaEvent(text_delta=text, provider_metadata={_REPLAY: drop_none({**meta, "phase": phase})}))
            elif phase and phases.get(index) != phase:
                events.append(StreamProviderDataEvent(provider=self.provider, data={"type": _PHASE, **meta, "phase": phase}))
        events.append(StreamFinishEvent(finish_reason=finish, provider_finish_reason=raw_finish, usage=_parse_responses_usage(final)))
        return events
