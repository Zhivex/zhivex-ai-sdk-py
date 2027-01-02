"""Qwen4-Max route selection and request contracts for DashScope."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from typing import Any, Literal
from urllib.parse import urlsplit

from ..errors import ConfigurationError, UnsupportedFeatureError, ValidationError
from ..messages import is_hosted_tool_definition
from ..types import (
    FilePart,
    ImagePart,
    ModelGenerateInput,
    ModelMessage,
    OpenAIResponseReference,
    ProviderDataPart,
    TextPart,
    ToolCall,
    ToolChoiceName,
)
from ._model_families import is_qwen4_family

Qwen4Route = Literal["chat", "responses"]
_TOKEN_PLAN_HOSTS = {"token-plan.maas.qwencloudapi.com", "token-plan.ap-southeast-1.maas.aliyuncs.com"}
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


_KNOWN_QWEN4 = {"qwen4-max", "qwen4-max-preview", "qwen4-35b-a3b"}
# Unprofiled IDs may raise these limits, so only their lower bounds are checked locally.
_UNBOUNDED = 2**53


def is_qwen4(model_id: str) -> bool:
    return model_id.lower() in _KNOWN_QWEN4 or is_qwen4_family(model_id)


def _is_pdf(part: FilePart) -> bool:
    media_type = (part.media_type or "").strip().lower()
    if media_type:
        return media_type == "application/pdf"
    if part.data:
        return part.data.startswith("data:application/pdf")
    return (part.filename or urlsplit(part.url or "").path).lower().endswith(".pdf")


def check_qwen4_endpoint(model_id: str, base_url: str) -> None:
    if model_id.lower() != "qwen4-max-preview":
        return
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError as error:
        raise ConfigurationError("qwen4-max-preview requires a valid Token Plan endpoint.") from error
    if (
        url.scheme != "https"
        or url.hostname not in _TOKEN_PLAN_HOSTS
        or port not in (443, None)
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or url.path.rstrip("/") != "/compatible-mode/v1"
    ):
        raise ConfigurationError("qwen4-max-preview requires the QwenCloud Token Plan endpoint.")


def qwen4_part_options(part: TextPart | ImagePart | FilePart) -> dict[str, Any]:
    keys: tuple[str, ...] = ("cache_control", "prompt_cache_breakpoint")
    if isinstance(part, (ImagePart, FilePart)):
        keys += ("max_pixels", "min_pixels", "fps")
    return {key: part.provider_metadata[key] for key in keys if key in part.provider_metadata}


def _pdf_content(part: FilePart, *, chat: bool) -> dict[str, Any]:
    if part.url is not None:
        return {"type": "file", "file": {"file_url": part.url}} if chat else {"type": "input_file", "file_url": part.url}
    if not chat or not part.data:
        raise UnsupportedFeatureError("Qwen4 PDF input requires a URL, or inline data on the Chat route.")
    data = part.data if part.data.startswith("data:") else f"data:application/pdf;base64,{part.data}"
    return {"type": "file", "file": {"file_data": data, "filename": part.filename or "document.pdf"}}


def qwen4_video_content(part: FilePart, *, chat: bool) -> dict[str, Any]:
    """Map a Qwen4 file input: a video or a PDF document."""
    if _is_pdf(part):
        return _pdf_content(part, chat=chat)
    if part.url is not None:
        source = part.url
    elif part.data:
        source = part.data if part.data.startswith("data:") else f"data:{part.media_type};base64,{part.data}"
    else:
        raise ValidationError("Qwen4 video input requires a URL or inline data.")
    if chat:
        return {"type": "video_url", "video_url": {"url": source}}
    return {"type": "input_video", "video_url": source}


def qwen4_chat_ciphertext(message: ModelMessage) -> str | None:
    cipher = None
    for part in message.parts:
        if (
            isinstance(part, ProviderDataPart)
            and part.provider == "qwen"
            and isinstance(part.data, dict)
            and part.data.get("type") in (None, "encrypted_content")
        ):
            value = part.data.get("encrypted_content")
            if isinstance(value, str) and value:
                if cipher is not None and cipher != value:
                    raise ValidationError(
                        "Qwen encrypted reasoning must remain unchanged per assistant message."
                    )
                cipher = value
    return cipher


def check_qwen4_chat_calls(calls: list[ToolCall], finish_reason: str | None) -> None:
    if not calls:
        return
    if finish_reason not in ("tool_calls", "stop"):
        raise ValidationError("Incomplete Qwen4 Chat tool call.")
    seen: set[str] = set()
    for call in calls:
        if not call.id or call.id in seen or not call.name.strip() or not isinstance(call.input, dict):
            raise ValidationError(
                "Qwen4 Chat tool calls require a unique ID, name, and JSON object arguments."
            )
        seen.add(call.id)


def _responses_history(messages: list[ModelMessage], options: dict[str, Any]) -> list[ModelMessage]:
    if options.get("store") is False:
        return messages
    for index in reversed(range(len(messages) - 1)):
        message = messages[index]
        if message.role != "assistant":
            continue
        for part in message.parts:
            if not isinstance(part, ProviderDataPart) or part.provider != "qwen":
                continue
            response_id: Any
            if isinstance(part.data, OpenAIResponseReference):
                response_id = part.data.response_id
            elif isinstance(part.data, dict):
                response_id = part.data.get("response_id")
            else:
                continue
            if isinstance(response_id, str) and response_id:
                options["previous_response_id"] = response_id
                return [m for m in messages[:index] if m.role == "system"] + messages[index + 1 :]
    return messages


def _check_content(messages: list[ModelMessage], preview: bool) -> None:
    style = None
    for message in messages:
        if message.role == "assistant":
            qwen4_chat_ciphertext(message)
        for part in message.parts:
            if isinstance(part, FilePart) and not (part.media_type or "").lower().startswith("video/"):
                if preview or not _is_pdf(part):
                    raise UnsupportedFeatureError(
                        "Qwen4 file inputs require video/* or application/pdf; use ImagePart for images."
                    )
                if part.url is None and not part.data:
                    raise UnsupportedFeatureError("Qwen4 PDF input requires a URL or inline data.")
            if isinstance(part, (ImagePart, FilePart)) and message.role != "user":
                raise UnsupportedFeatureError("Qwen4 visual inputs require a user message.")
            if not isinstance(part, (TextPart, ImagePart, FilePart)):
                continue
            for key, value in qwen4_part_options(part).items():
                if key in ("cache_control", "prompt_cache_breakpoint"):
                    if preview:
                        raise UnsupportedFeatureError("Explicit cache breakpoints require qwen4-max.")
                    if style is not None and key != style:
                        raise ValidationError("Use a single Qwen cache breakpoint style per request.")
                    style = key
                    field, expected = (
                        ("type", "ephemeral") if key == "cache_control" else ("mode", "explicit")
                    )
                    if (
                        not isinstance(value, dict)
                        or value.get(field) != expected
                        or value.get("ttl", "5m") not in ("5m", "1h")
                    ):
                        raise ValidationError("Invalid Qwen cache breakpoint.")
                elif (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value)
                    or value <= 0
                ):
                    raise ValidationError(f"Qwen {key} must be positive and finite.")


def _bounded_integer(name: str, value: Any, minimum: int, maximum: int) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValidationError(f"Qwen4 {name} must be an integer from {minimum} to {maximum}.")


def _single_option(name: str, *values: Any) -> Any:
    provided = [value for value in values if value is not None]
    if len(provided) > 1:
        raise ValidationError(f"Set Qwen4 {name} through one option only.")
    return provided[0] if provided else None


def _validate_options(input: ModelGenerateInput, options: dict[str, Any], preview: bool) -> None:
    reserved = {
        "model",
        "input",
        "messages",
        "instructions",
        "tool_choice",
        "tools",
        "stream",
        "temperature",
        "text",
        "previous_response_id",
    } & options.keys()
    if reserved:
        raise ValidationError(
            "Qwen4 provider_options cannot override SDK-owned fields: " + ", ".join(sorted(reserved))
        )
    _check_content(input.messages, preview)
    if "audio" in options or options.get("modalities", ["text"]) != ["text"]:
        raise UnsupportedFeatureError("Qwen4 supports text output only.")
    if options.get("n", 1) not in (0, 1):
        raise UnsupportedFeatureError("Qwen4 supports one output candidate.")
    if options.pop("preserve_thinking", True) is False:
        raise ValidationError("Qwen4 must preserve reasoning across tool calls.")
    if "prompt_cache_options" in options:
        if preview:
            raise UnsupportedFeatureError("Explicit cache settings require qwen4-max.")
        cache = options["prompt_cache_options"]
        if (
            not isinstance(cache, dict)
            or cache.get("mode", "implicit") not in ("implicit", "explicit")
            or cache.get("ttl", "5m") not in ("5m", "1h")
        ):
            raise ValidationError("Invalid Qwen prompt cache mode or TTL.")


def _reasoning_options(
    input: ModelGenerateInput, options: dict[str, Any], preview: bool, known: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    nested = options.pop("reasoning", {})
    if not isinstance(nested, dict):
        raise ValidationError("Qwen4 reasoning must be an object.")
    effort = _single_option(
        "effort",
        input.reasoning.effort if input.reasoning else None,
        options.pop("reasoning_effort", None),
        nested.get("effort"),
    )
    budget = _single_option(
        "thinking budget",
        input.reasoning.budget_tokens if input.reasoning else None,
        options.pop("thinking_budget", None),
    )
    if effort is not None and effort not in _EFFORTS:
        raise ValidationError("Unsupported Qwen4 reasoning effort.")
    if budget is not None:
        _bounded_integer("thinking_budget", budget, 0 if preview else 1, 262144 if known else _UNBOUNDED)
        if effort is not None:
            raise ValidationError("Qwen4 reasoning effort and token budget cannot be combined.")
    enable = options.pop("enable_thinking", None)
    disabled = enable is False or effort == "none"
    if (enable is False and (effort not in (None, "none") or budget is not None)) or (
        enable is True and effort == "none"
    ):
        raise ValidationError("Qwen4 enable_thinking conflicts with the reasoning configuration.")
    if not disabled and (input.tool_choice == "required" or isinstance(input.tool_choice, ToolChoiceName)):
        raise UnsupportedFeatureError("Qwen4 forced tool choice requires thinking to be disabled.")
    display = options.pop("thinking_display", None)
    summary = nested.get("summary")
    if summary is not None or display is not None:
        if preview:
            raise UnsupportedFeatureError("Thinking summaries require qwen4-max.")
        if disabled or display not in (None, "summarized") or summary not in (None, "auto"):
            raise ValidationError("Qwen4 summaries require thinking and summarized display or auto summary.")
        summary = "auto"
    chat: dict[str, Any] = {"preserve_thinking": True}
    if disabled or enable is True or summary:
        chat["enable_thinking"] = not disabled
    if summary:
        chat["thinking_display"] = "summarized"
    if not disabled and effort:
        chat_effort = {
            "minimal": "low",
            "low": "low",
            "medium": "medium" if preview else "high",
            "high": "xhigh" if preview else "high",
            "xhigh": "xhigh",
            "max": "xhigh",
        }
        chat["reasoning_effort"] = chat_effort[effort]
    if budget is not None:
        chat["thinking_budget"] = budget
    responses = {
        key: value
        for key, value in (("effort", "none" if disabled else effort), ("summary", summary))
        if value is not None
    }
    return chat, responses


def prepare_qwen4(
    model_id: str, input: ModelGenerateInput, *, streaming: bool
) -> tuple[Qwen4Route, ModelGenerateInput]:
    options = dict(input.provider_options or {})
    # Both spellings select the wire protocol locally, never on the request body.
    requested = (
        _single_option("API mode", options.pop("api_mode", None), options.pop("apiMode", None)) or "auto"
    )
    if requested not in ("auto", "chat", "responses"):
        raise ValidationError("Qwen4 api_mode must be auto, chat, or responses.")
    preview = model_id.lower() == "qwen4-max-preview"
    _validate_options(input, options, preview)
    known = model_id.lower() in _KNOWN_QWEN4
    chat_reasoning, response_reasoning = _reasoning_options(input, options, preview, known)
    disabled = chat_reasoning.get("enable_thinking") is False
    max_output = options.pop("max_output_tokens", None)
    chat_limit = _single_option(
        "Chat output limit", options.pop("max_completion_tokens", None), options.pop("max_tokens", None)
    )
    limit = input.max_tokens
    for value in (limit, chat_limit, max_output):
        if value is not None:
            ceiling = 393216 if preview else 131072 if disabled else 262144
            _bounded_integer("output limit", value, 1, ceiling if known else _UNBOUNDED)
            if limit is not None and value != limit:
                raise ValidationError("Qwen4 output limits must agree.")
    hosted = [tool for tool in (input.tools or {}).values() if is_hosted_tool_definition(tool)]
    if "max_tool_calls" in options or any(
        tool.type == "web_search"
        and isinstance(tool.config, dict)
        and {"max_tool_calls", "max_uses"} & tool.config.keys()
        for tool in hosted
    ):
        raise UnsupportedFeatureError("Qwen4 hosted tool-call limits are not supported.")
    if disabled and any(tool.type in ("web_extractor", "code_interpreter") for tool in hosted):
        raise UnsupportedFeatureError("These hosted Qwen tools require thinking.")
    needs_responses = bool(hosted) or max_output is not None
    structured = input.structured_output is not None and input.structured_output.mode == "native"
    if structured and "response_format" in options:
        raise ValidationError("Qwen4 response_format cannot override a native structured output schema.")
    if structured and (requested == "responses" or needs_responses):
        raise UnsupportedFeatureError(
            "Qwen4 native structured output requires Chat; use prompted mode with Responses."
        )
    if options.get("tool_stream") is True and not streaming:
        raise UnsupportedFeatureError("Qwen4 tool_stream requires streaming.")
    # Qwen documents inline PDF data for Chat Completions only.
    inline_pdf = any(
        isinstance(part, FilePart) and _is_pdf(part) and part.url is None
        for message in input.messages for part in message.parts
    )
    needs_chat = (
        structured
        or inline_pdf
        or "thinking_budget" in chat_reasoning
        or chat_limit is not None
        or "response_format" in options
        or options.get("tool_stream") is True
        or (limit is not None and requested == "auto" and not needs_responses)
    )
    if (needs_chat and (needs_responses or requested == "responses")) or (
        needs_responses and requested == "chat"
    ):
        raise UnsupportedFeatureError("Qwen4 cannot combine Responses-only and Chat-only operations.")
    if requested == "chat" or needs_chat:
        options.update(chat_reasoning)
        return "chat", replace(
            input, reasoning=None, max_tokens=limit or chat_limit, provider_options=options
        )
    limit = limit or max_output
    if limit is not None and limit < 16:
        raise ValidationError("Qwen Responses output limit must be at least 16.")
    if response_reasoning:
        options["reasoning"] = response_reasoning
    messages = _responses_history(input.messages, options)
    return "responses", replace(
        input, messages=messages, reasoning=None, max_tokens=limit, provider_options=options
    )
