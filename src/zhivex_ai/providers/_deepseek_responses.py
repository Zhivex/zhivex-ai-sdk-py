"""Opt-in DeepSeek Responses route with native JSON Schema output."""

from __future__ import annotations

import json
from collections.abc import AsyncIterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, cast

from .._sse import decode_sse_json, parse_sse, truncated_stream_error
from .._usage import with_openai_usage_details
from ..errors import ProviderHTTPError, UnsupportedFeatureError, ValidationError
from ..messages import is_hosted_tool_definition, validate_message_parts
from ..runtime import with_retry
from ..schema import create_schema_adapter
from ..types import (
    GenerateResult, ModelCapabilities, ModelGenerateInput, ModelMessage, ProviderDataPart, StreamEvent, StreamFinishEvent,
    StreamProviderDataEvent, StreamTextDeltaEvent, StreamToolCallEvent, TextPart, TokenUsage, ToolCallPart,
)
from ._media import items, json_object, obj, options_dict
from ._openai_responses_normalization import _parse_response_finish_reason
from .openai_compat import OpenAICompatibleResponsesClient

# DeepSeek silently ignores these, which would hide a lost feature.
_IGNORED = ("previous_response_id", "conversation", "background", "metadata", "include", "prompt", "truncation",
            "context_management", "prompt_cache_key", "prompt_cache_retention", "safety_identifier", "service_tier")
_CHAT_ONLY = ("stop", "frequency_penalty", "presence_penalty", "response_format", "logprobs", "stream_options")
_OWNED = ("input", "max_output_tokens")


def _check_supported(body: dict[str, Any]) -> None:
    ignored = [key for key in _IGNORED if body.get(key) not in (None, False, [], {})]
    if body.get("store"):
        ignored.append("store")
    if ignored:
        raise UnsupportedFeatureError(f"DeepSeek Responses does not support: {', '.join(ignored)}.")


class DeepSeekResponsesClient(OpenAICompatibleResponsesClient):
    __slots__ = ()

    async def create(self, body: dict[str, Any], options: Any = None) -> dict[str, Any]:
        _check_supported(body)
        if body.get("stream"):
            raise UnsupportedFeatureError("responses().create() returns a complete response; use stream_text().")
        return await OpenAICompatibleResponsesClient.create(self, body, options)

    async def _stateless(self, *args: Any, **kwargs: Any) -> Any:
        raise UnsupportedFeatureError("DeepSeek Responses is stateless and only supports create().")

    create_background = retrieve = wait = delete = list_input_items = _stateless  # type: ignore[assignment]
    count_input_tokens = cancel = compact = _stateless  # type: ignore[assignment]


def _content(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    parts = []
    for block in map(obj, content):
        if block.get("type") == "text":
            parts.append({"type": "input_text", "text": block.get("text", "")})
        elif block.get("type") == "image_url":
            image = obj(block.get("image_url"))
            parts.append({"type": "input_image", "image_url": image.get("url"),
                          **({"detail": image["detail"]} if image.get("detail") else {})})
        elif block.get("type") == "file" and block.get("file_data"):
            # input_file only takes a file_id here, and inline data is always an image.
            parts.append({"type": "input_image", "image_url": block["file_data"]})
        elif block.get("file_id"):
            parts.append({"type": "input_file", "file_id": block["file_id"]})
        else:
            raise UnsupportedFeatureError(f'DeepSeek Responses cannot send "{block.get("type")}" content.')
    return parts


def _input_items(message: ModelMessage) -> list[dict[str, Any]]:
    from .deepseek import _to_chat_messages

    result: list[dict[str, Any]] = []
    searches = [deepcopy(obj(part.data)["web_search_call"]) for part in message.parts
                if isinstance(part, ProviderDataPart) and part.provider == "deepseek"
                and "web_search_call" in obj(part.data)]
    mapped = _to_chat_messages([message])
    if not mapped:
        return searches
    for chat in mapped:
        if chat.get("prefix"):
            raise UnsupportedFeatureError("DeepSeek prefix completion requires Chat Completions.")
        if chat["role"] == "tool":
            result.append({"type": "function_call_output", "call_id": chat["tool_call_id"], "output": chat["content"]})
            continue
        if chat.get("reasoning_content"):
            result.append({"type": "reasoning",
                           "content": [{"type": "reasoning_text", "text": chat["reasoning_content"]}]})
        result.extend(searches)
        if chat.get("content") or not chat.get("tool_calls"):
            result.append({"type": "message", "role": chat["role"], "content": _content(chat.get("content", ""))})
        result.extend({"type": "function_call", "call_id": call["id"], "name": call["function"]["name"],
                       "arguments": call["function"]["arguments"]} for call in chat.get("tool_calls", ()))
    return result


def _body(model_id: str, base_url: str, input: ModelGenerateInput, *, stream: bool) -> dict[str, Any]:
    from .deepseek import _chat_body, _request_base_url

    options = options_dict(input.provider_options)
    _check_supported(options)
    for key in _OWNED:
        if key in options:
            raise ValidationError(f"DeepSeek provider_options cannot override SDK-owned field: {key}.")
    for key in _CHAT_ONLY:
        if key in options:
            raise UnsupportedFeatureError(f'DeepSeek Responses does not support "{key}".')
    native: dict[str, Any] = {key: options.pop(key) for key in ("reasoning", "text", "instructions") if key in options}
    options.pop("store", None)
    if "user_id" in options:
        options["user"] = options.pop("user_id")

    if any(getattr(tool, "strict", False) is True for tool in (input.tools or {}).values()):
        raise UnsupportedFeatureError("DeepSeek strict tool mode requires Chat Completions.")
    tools = dict(input.tools or {})
    searches = [key for key, tool in tools.items() if is_hosted_tool_definition(tool) and tool.type == "web_search"]
    for key in searches:
        tool = cast(Any, tools.pop(key))
        if (model_id != "deepseek-v4-pro" or tool.provider not in (None, "deepseek") or tool.config
                or tool.requires_approval or len(searches) > 1):
            raise UnsupportedFeatureError('DeepSeek "web_search" takes no options and requires deepseek-v4-pro.')
    effort = obj(native.get("reasoning")).get("effort")
    if "reasoning" in native:
        if input.reasoning is not None or "thinking" in options or "reasoning_effort" in options:
            raise ValidationError('Pass reasoning once, through reasoning=... or provider_options["reasoning"].')
        if effort == "none":
            options["thinking"] = {"type": "disabled"}
        else:
            options["thinking"] = {"type": "enabled"}
            if effort is not None:
                options["reasoning_effort"] = effort

    # Reuse the Chat Completions validation for reasoning, tools and sampling.
    chat = _chat_body(model_id, _request_base_url(base_url, input),
                      replace(input, provider_options=options, structured_output=None, tools=tools or None),
                      stream=False)
    chat.pop("messages")
    body: dict[str, Any] = {**chat, **native, "input": [item for message in input.messages for item in _input_items(message)]}
    if "max_tokens" in body:
        body["max_output_tokens"] = body.pop("max_tokens")
    thinking, effort = body.pop("thinking", None), body.pop("reasoning_effort", None)
    if thinking is not None and "reasoning" not in native:
        if thinking["type"] == "disabled":
            body["reasoning"] = {"effort": "none"}
        elif effort:
            body["reasoning"] = {"effort": effort}
    if "tools" in body:
        body["tools"] = [
            {"type": "function", **{k: v for k, v in tool["function"].items() if v is not None and k != "strict"}}
            if tool["type"] == "function" else tool for tool in body["tools"]
        ]
    if searches:
        body["tools"] = [*body.get("tools", []), {"type": "web_search"}]
    if isinstance(body.get("tool_choice"), dict) and "function" in body["tool_choice"]:
        body["tool_choice"] = {"type": "function", "name": body["tool_choice"]["function"]["name"]}
    structured = input.structured_output
    if structured is not None and structured.mode == "native":
        if "text" in native:
            raise ValidationError('provider_options["text"] conflicts with structured output.')
        body["text"] = {"format": {"type": "json_schema", "name": structured.name or "response",
                                   "schema": create_schema_adapter(structured.schema).json_schema()}}
    if stream:
        body["stream"] = True
    return body


def _usage(payload: dict[str, Any]) -> TokenUsage | None:
    usage = obj(payload.get("usage"))
    if not usage:
        return None
    return with_openai_usage_details(TokenUsage(
        input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens")), usage)


def _parts(payload: dict[str, Any]) -> list[Any]:
    from .deepseek import _parse_tool_call

    def data(**value: Any) -> ProviderDataPart:
        return ProviderDataPart(provider="deepseek", data=deepcopy(value))

    text, reasoning = "", ""
    calls: list[Any] = []
    extra: list[Any] = []
    annotations: list[Any] = []
    for item in map(obj, items(payload.get("output"))):
        kind = item.get("type")
        content = "".join(str(obj(part).get("text") or "") for part in items(item.get("content")))
        if kind == "message":
            text += content
            annotations.extend(note for part in items(item.get("content")) for note in items(obj(part).get("annotations")))
        elif kind == "reasoning":
            reasoning += content
        elif kind == "function_call":
            calls.append(ToolCallPart(tool_call=_parse_tool_call({
                "id": item.get("call_id"), "type": "function",
                "function": {"name": item.get("name"), "arguments": item.get("arguments")}})))
        elif kind == "web_search_call":
            extra.append(data(web_search_call=item))
    if annotations:
        extra.append(data(annotations=annotations))
    if reasoning:
        extra.append(data(reasoning_content=reasoning))
    if payload.get("title"):
        extra.append(data(title=payload["title"]))
    if payload.get("usage"):
        extra.append(data(usage=payload["usage"]))
    return [*([TextPart(text=text)] if text else []), *extra, *calls]


def _failure(payload: dict[str, Any]) -> ProviderHTTPError:
    retryable = obj(payload.get("error")).get("code") == "server_error"
    return ProviderHTTPError("deepseek response failed.", 503 if retryable else 400,
                             response_body=json.dumps(payload), retryable=retryable)


@dataclass(slots=True)
class DeepSeekResponsesLanguageModel:
    provider: str
    model_id: str
    capabilities: ModelCapabilities
    chat: Any = field(repr=False)

    @classmethod
    def wrap(cls, chat: Any) -> "DeepSeekResponsesLanguageModel":
        capabilities = chat.capabilities
        if chat.model_id == "deepseek-v4-pro":
            capabilities = replace(capabilities, web_search=True, agent_capabilities=replace(
                capabilities.agent_capabilities, hosted_web_search=True))
        return cls(chat.provider, chat.model_id, capabilities, chat)

    def _request(self, input: ModelGenerateInput, *, stream: bool) -> Any:
        from .deepseek import _checked_fetch, _headers

        validate_message_parts(self, input.messages)
        base_url = self.chat.base_url.removesuffix("/beta")
        body = _body(self.model_id, base_url, input, stream=stream)
        return lambda: _checked_fetch(fetch=self.chat.fetch, url=f"{base_url}/responses",
                                      headers=_headers(self.chat.api_key), json_body=body,
                                      timeout_ms=input.timeout_ms, stream=stream)

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        send = self._request(input, stream=False)

        async def request() -> dict[str, Any]:
            payload = await json_object(await send(), self.provider)
            if payload.get("status") == "failed":
                raise _failure(payload)
            return payload

        payload = await with_retry(request, max_retries=input.max_retries or 0,
                                   retry_backoff_ms=input.retry_backoff_ms or 250)
        parts = _parts(payload)
        reason, raw = _parse_response_finish_reason(payload)
        return GenerateResult(
            messages=[ModelMessage(role="assistant", parts=parts)],
            text="".join(part.text for part in parts if isinstance(part, TextPart)),
            finish_reason=reason, provider_finish_reason=raw, usage=_usage(payload), raw_response=payload,
        )

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        response = await with_retry(self._request(input, stream=True), max_retries=input.max_retries or 0,
                                    retry_backoff_ms=input.retry_backoff_ms or 250)

        async def events() -> AsyncIterable[StreamEvent]:
            reasoned = False
            async for event in parse_sse(response.iter_lines()):
                payload = obj(decode_sse_json(event.data))
                kind = payload.get("type")
                if kind == "response.output_text.delta" and payload.get("delta"):
                    yield StreamTextDeltaEvent(text_delta=str(payload["delta"]))
                elif kind == "response.reasoning_text.delta" and payload.get("delta"):
                    reasoned = True
                    yield StreamProviderDataEvent(provider="deepseek", data={"reasoning_content": payload["delta"]})
                elif kind in {"response.completed", "response.incomplete", "response.failed"}:
                    final = obj(payload.get("response"))
                    for part in _parts(final):
                        if isinstance(part, ToolCallPart):
                            yield StreamToolCallEvent(tool_call=part.tool_call)
                        elif isinstance(part, ProviderDataPart) and not (reasoned and "reasoning_content" in part.data):
                            yield StreamProviderDataEvent(provider="deepseek", data=part.data)
                    reason, raw = _parse_response_finish_reason(final)
                    if kind == "response.failed":
                        reason, raw = "error", "failed"
                    yield StreamFinishEvent(finish_reason=reason, provider_finish_reason=raw, usage=_usage(final))
                    return
            raise truncated_stream_error("deepseek")

        return events()
