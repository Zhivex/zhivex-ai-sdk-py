"""Wire-format helpers shared by Chat Completions adapters."""

from __future__ import annotations

import base64
import binascii
import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, Callable, Iterable
from copy import deepcopy
from typing import Any

from .._http import ResponseLike
from .._sse import decode_sse_json, mark_truncated, parse_sse
from ..errors import ValidationError
from ..messages import _resolve_finish_reason, normalize_finish_reason
from .._usage import with_openai_usage_details
from ..types import (
    FilePart,
    GenerateResult,
    ImagePart,
    ModelGenerateInput,
    ModelMessage,
    ProviderDataPart,
    StreamEvent,
    StreamFinishEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    TextPart,
    TokenUsage,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from ._chat_reasoning import chat_reasoning_details, merge_reasoning_details
from ._payload import drop_none


def _image_url(part: ImagePart) -> str:
    if part.image.startswith(("https://", "http://", "data:image/")):
        return part.image
    if not part.image or not re.fullmatch(
        r"image/[a-zA-Z0-9.+-]+", part.media_type or ""
    ):
        raise ValidationError("Inline image data requires an image MIME type.")
    try:
        base64.b64decode(part.image, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValidationError("Inline image data requires valid base64.") from error
    return f"data:{part.media_type};base64,{part.image}"


def chat_messages(
    messages: list[ModelMessage],
    provider: str,
    *,
    encode_inline_images: bool = True,
    file_content: Callable[[FilePart], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    result = []
    for message in messages:
        content: list[dict[str, Any]] = []
        calls = []
        reasoning = []
        details: list[dict[str, Any]] = []
        for part in message.parts:
            if isinstance(part, TextPart):
                content.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                url = _image_url(part) if encode_inline_images else part.image
                content.append({"type": "image_url", "image_url": {"url": url}})
            elif isinstance(part, FilePart) and file_content is not None:
                content.append(file_content(part))
            elif isinstance(part, ToolCallPart):
                calls.append(
                    {
                        "id": part.tool_call.id,
                        "type": "function",
                        "function": {
                            "name": part.tool_call.name,
                            "arguments": json.dumps(part.tool_call.input),
                        },
                    }
                )
            elif isinstance(part, ToolResultPart):
                tool_result = part.tool_result
                output = (
                    {"error": tool_result.error.message}
                    if tool_result.is_error and tool_result.error
                    else tool_result.output
                )
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_result.tool_call_id,
                        "content": json.dumps(output),
                    }
                )
            elif isinstance(part, ProviderDataPart) and part.provider == provider:
                if isinstance(part.data, dict) and isinstance(
                    part.data.get("reasoning_content"), str
                ):
                    reasoning.append(part.data["reasoning_content"])
                extra = chat_reasoning_details(part.data, provider) if isinstance(part.data, dict) else None
                if extra:
                    details.append(extra)
        if content or calls or reasoning or details:
            result.append(
                drop_none(
                    {
                        "role": message.role,
                        "content": "".join(item["text"] for item in content)
                        if all(item["type"] == "text" for item in content)
                        else content,
                        "tool_calls": calls or None,
                        "reasoning_content": "".join(reasoning) or None,
                        **merge_reasoning_details(details),
                    }
                )
            )
    return result


def _usage(payload: dict[str, Any]) -> TokenUsage | None:
    usage = payload.get("usage")
    if not usage:
        return None
    return with_openai_usage_details(TokenUsage(
        input_tokens=usage.get("prompt_tokens"),
        output_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
    ), usage)


def _call(item: dict[str, Any], provider: str) -> ToolCall:
    function = item.get("function") or {}
    arguments = function.get("arguments", "{}")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise ValidationError(
                f"{provider} returned invalid function arguments."
            ) from error
    if not all(isinstance(value, str) and value.strip() for value in (item.get("id"), function.get("name"))):
        raise ValidationError(f"{provider} returned an incomplete function call.")
    if not isinstance(arguments, dict):
        raise ValidationError(f"{provider} function arguments must be a JSON object.")
    return ToolCall(
        id=item["id"],
        name=function["name"],
        input=arguments,
        provider_metadata={"provider": provider, "raw_tool_call": deepcopy(item)},
    )


def _validated_calls(
    items: Iterable[dict[str, Any]], provider: str, finish: str | None
) -> list[ToolCall]:
    calls = [_call(item, provider) for item in items]
    if calls and normalize_finish_reason(finish) not in ("tool-calls", "stop"):
        raise ValidationError(f"{provider} returned an incomplete tool call.")
    if len({call.id for call in calls}) != len(calls):
        raise ValidationError(f"{provider} returned duplicate tool call IDs.")
    return calls


class ChatCompletionsResultMixin(ABC):
    provider: str

    @abstractmethod
    async def _send(self, input: ModelGenerateInput, stream: bool) -> ResponseLike: ...

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        response = await self._send(input, False)
        payload = await response.json()
        if not payload.get("choices"):
            raise ValidationError(
                f"{self.provider} Chat Completions returned no choices."
            )
        choice = payload["choices"][0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        parts: list[Any] = [TextPart(text=text)] if text else []
        if message.get("reasoning_content"):
            parts.append(
                ProviderDataPart(
                    provider=self.provider,
                    data={"reasoning_content": message["reasoning_content"]},
                )
            )
        details = chat_reasoning_details(message, self.provider)
        if details:
            parts.append(ProviderDataPart(provider=self.provider, data=details))
        calls = _validated_calls(message.get("tool_calls") or [], self.provider, choice.get("finish_reason"))
        parts.extend(ToolCallPart(tool_call=call) for call in calls)
        return GenerateResult(
            messages=[ModelMessage(role="assistant", parts=parts)],
            text=text,
            finish_reason=_resolve_finish_reason(
                choice.get("finish_reason"), has_tool_calls=bool(calls), refused=bool(message.get("refusal")),
            ),
            provider_finish_reason=choice.get("finish_reason"),
            usage=_usage(payload),
            raw_response=payload,
        )

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        response = await self._send(input, True)

        async def events() -> AsyncIterable[StreamEvent]:
            calls: dict[int, dict[str, Any]] = {}
            finish = None
            refused = False
            usage = None
            lines = response.iter_lines()
            try:
                async for event in parse_sse(lines):
                    if event.data == "[DONE]":
                        break
                    payload = decode_sse_json(event.data)
                    if payload.get("error"):
                        raise ValidationError(
                            f"{self.provider} returned an error during Chat Completions streaming."
                        )
                    usage = _usage(payload) or usage
                    for choice in payload.get("choices") or []:
                        if choice.get("index", 0) != 0:
                            continue
                        delta = choice.get("delta") or {}
                        refused = refused or bool(delta.get("refusal"))
                        if delta.get("content"):
                            yield StreamTextDeltaEvent(text_delta=delta["content"])
                        if delta.get("reasoning_content"):
                            yield StreamProviderDataEvent(
                                provider=self.provider,
                                data={"reasoning_content": delta["reasoning_content"]},
                            )
                        details = chat_reasoning_details(delta, self.provider)
                        if details:
                            yield StreamProviderDataEvent(provider=self.provider, data=details)
                        for item in delta.get("tool_calls") or []:
                            current = calls.setdefault(
                                item.get("index", 0),
                                {"id": "", "function": {"name": "", "arguments": ""}},
                            )
                            if item.get("id"):
                                current["id"] = item["id"]
                            for key in ("name", "arguments"):
                                current["function"][key] += (
                                    item.get("function") or {}
                                ).get(key) or ""
                        finish = choice.get("finish_reason") or finish
            finally:
                close = getattr(lines, "aclose", None)
                if close is not None:
                    await close()
            if finish is None:
                raise mark_truncated(ValidationError(
                    f"{self.provider} Chat Completions stream ended without a finish reason."
                ))
            for call in _validated_calls(calls.values(), self.provider, finish):
                yield StreamToolCallEvent(tool_call=call)
            yield StreamFinishEvent(
                finish_reason=_resolve_finish_reason(finish, has_tool_calls=bool(calls), refused=refused),
                provider_finish_reason=finish,
                usage=usage,
            )

        return events()
