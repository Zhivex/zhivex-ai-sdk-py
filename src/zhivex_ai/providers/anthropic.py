from __future__ import annotations

from copy import deepcopy
import json
import os
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from .._http import Fetcher, default_fetch
from .._sse import decode_sse_json, parse_sse, truncated_stream_error
from .._streaming import stream_activity
from ..errors import ConfigurationError, ProviderHTTPError, UnsupportedFeatureError, ValidationError, _response_headers
from ..messages import hosted_tool, is_callable_tool_definition, normalize_finish_reason, serialize_json_value, validate_file_part, validate_message_parts
from ..runtime import _with_response_retry as with_retry
from ..schema import create_schema_adapter
from .._usage import add_tokens, token_count
from ..types import (
    AgentCapabilities,
    FinishReason,
    CodeExecutionResultPart,
    CountTokensClient,
    CountTokensResult,
    FilePart,
    FilesClient,
    GenerateResult,
    GroundedGenerateResult,
    GroundedLanguageModel,
    GroundingSource,
    GroundedModelGenerateInput,
    HostedToolDefinition,
    LanguageModel,
    ModelCapabilities,
    ModelGenerateInput,
    ModelMessage,
    ProviderDataPart,
    ProviderFile,
    StreamEvent,
    StreamFinishEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    StreamToolResultEvent,
    TextPart,
    TokenCountDetail,
    TokenUsage,
    ToolCall,
    ToolCallPart,
    ToolChoiceName,
    ToolExecutionResult,
    ToolResultPart,
    PortableSupport,
    RetryOptions,
)
from ._anthropic_binding import (
    BINDING_BETA, PrefixMismatchBehavior, bind_thinking, has_binding, has_preserved_thinking, split_binding,
    tool_block_extras, validate_binding,
)
from ._model_families import is_later_claude
from ._payload import drop_none
from ._native_sessions import AnthropicMessagesClient
from .base import ProviderAdapter, ProviderBundle, create_provider_bundle

ANTHROPIC_CAPABILITIES = ModelCapabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    parallel_tool_calls=True,
    vision=True,
    files=True,
    audio_input=False,
    audio_output=False,
    embeddings=False,
    reasoning=True,
    web_search=False,
    agent_capabilities=AgentCapabilities(
        support_tier="tier-b",
        tool_choice_none=True,
        named_hosted_tool_choice=True,
        hosted_web_search=True,
        code_execution=True,
        toolsets=True,
    ),
)

ANTHROPIC_GROUNDED_CAPABILITIES = ModelCapabilities(
    streaming=False,
    tools=True,
    structured_output=False,
    json_mode=False,
    tool_choice=False,
    parallel_tool_calls=False,
    vision=True,
    files=True,
    audio_input=False,
    audio_output=False,
    embeddings=False,
    reasoning=True,
    web_search=True,
    agent_capabilities=AgentCapabilities(
        support_tier="tier-b",
        tool_choice_none=True,
        named_hosted_tool_choice=True,
        hosted_web_search=True,
        code_execution=True,
        toolsets=True,
    ),
)

_CLAUDE_52 = ("claude-fable-5-2", "claude-mythos-5-2")
_CLAUDE_56 = ("claude-opus-5-6", "claude-sonnet-5-6")
_CLAUDE_56_ADVISORS = ("claude-opus-5", "claude-fable-5", "claude-mythos-5")
_SCHEMA_ENFORCEMENT_FAILED = "schema_enforcement_failed"
_ANTHROPIC_VERSION_2026_10_21 = "2026-10-21"
_DEFAULT_MAX_TOKENS = 1024
_DEFAULT_THINKING_MAX_TOKENS = 16000
_ANTHROPIC_THINKING_BLOCK_TYPES = {"thinking", "redacted_thinking"}
_ANTHROPIC_FILES_BETA = "files-api-2025-04-14"
_ANTHROPIC_MCP_BETA = "mcp-client-2025-04-04"
_ANTHROPIC_CURRENT_MCP_BETA = "mcp-client-2025-11-20"
_ANTHROPIC_DEFAULT_CODE_EXECUTION_TYPE = "code_execution_20260521"
_ANTHROPIC_DEFAULT_WEB_SEARCH_TYPE = "web_search_20260318"
_ANTHROPIC_DEFAULT_WEB_FETCH_TYPE = "web_fetch_20260318"
_ANTHROPIC_FAST_MODE_BETA = "fast-mode-2026-02-01"
_ANTHROPIC_ADAPTIVE_THINKING_PREFIXES = (
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-sonnet-5",
    "claude-haiku-5",
)
_ANTHROPIC_MID_CONVERSATION_SYSTEM_PREFIXES = (
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
)
_ANTHROPIC_DISABLE_THINKING_PREFIXES = ("claude-opus-5", "claude-sonnet-5")
_ANTHROPIC_DISABLED_THINKING_EFFORT_CAPPED_PREFIXES = ("claude-opus-5", "claude-haiku-5-5")
_ANTHROPIC_ASSISTANT_PREFILL_UNSUPPORTED_PREFIXES = ("claude-opus-5", "claude-sonnet-5", "claude-haiku-5")
_ANTHROPIC_WEB_FETCH_UNSUPPORTED_PREFIXES = ("claude-opus-5",)
_ANTHROPIC_EFFORT_LEVELS = {"low", "medium", "high", "xhigh", "max"}
AnthropicMcpVersion = Literal["legacy", "current"]
_ANTHROPIC_MCP_BETA_BY_VERSION: dict[AnthropicMcpVersion, str] = {
    "legacy": _ANTHROPIC_MCP_BETA,
    "current": _ANTHROPIC_CURRENT_MCP_BETA,
}
_ANTHROPIC_UNSUPPORTED_SCHEMA_KEYS = {
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
    "pattern",
    "format",
}


def _coerce_beta_headers(value: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _merge_beta_headers(*values: str | list[str] | tuple[str, ...] | None) -> str | None:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        for item in _coerce_beta_headers(value):
            if item not in seen:
                seen.add(item)
                merged.append(item)
    return ",".join(merged) if merged else None


def _coerce_mcp_beta(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValidationError('Provider "anthropic" expects "anthropic_mcp_beta" to be a non-empty string.')
    return value.strip()


def _merge_mcp_beta(*values: str | None) -> str | None:
    selected: str | None = None
    for value in values:
        if value is None:
            continue
        if selected is None:
            selected = value
        elif selected != value:
            raise UnsupportedFeatureError('Provider "anthropic" received conflicting MCP beta header versions.')
    return selected


def _mcp_beta_from_tool(tool: HostedToolDefinition) -> str | None:
    return _coerce_mcp_beta(tool.metadata.get("anthropic_mcp_beta"))


def _extract_mcp_beta_from_tools(tools: dict[str, Any] | None) -> str | None:
    selected: str | None = None
    for tool in (tools or {}).values():
        if is_callable_tool_definition(tool) or not isinstance(tool, HostedToolDefinition):
            continue
        if tool.type != "mcp_toolset":
            continue
        selected = _merge_mcp_beta(selected, _mcp_beta_from_tool(tool))
    return selected


def _extract_mcp_beta_from_server_options(value: Any) -> str | None:
    if not isinstance(value, list):
        return None
    selected: str | None = None
    for item in value:
        if isinstance(item, HostedToolDefinition) and item.type == "mcp_toolset":
            selected = _merge_mcp_beta(selected, _mcp_beta_from_tool(item))
    return selected


def anthropic_web_search_tool(
    *,
    name: str = "web_search",
    max_uses: int | None = None,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
    user_location: dict[str, Any] | None = None,
    tool_type: str = _ANTHROPIC_DEFAULT_WEB_SEARCH_TYPE,
    **extra: Any,
) -> HostedToolDefinition:
    return hosted_tool(
        name=name,
        provider="anthropic",
        type=tool_type,
        tool_class="web-search",
        config=drop_none(
            {
                "max_uses": max_uses,
                "allowed_domains": list(allowed_domains) if allowed_domains else None,
                "blocked_domains": list(blocked_domains) if blocked_domains else None,
                "user_location": deepcopy(user_location) if user_location is not None else None,
                **deepcopy(extra),
            }
        ),
    )


def anthropic_web_fetch_tool(
    *,
    name: str = "web_fetch",
    max_uses: int | None = None,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
    citations_enabled: bool | None = None,
    max_content_tokens: int | None = None,
    use_cache: bool | None = None,
    response_inclusion: Literal["full", "excluded"] | None = None,
    tool_type: str = _ANTHROPIC_DEFAULT_WEB_FETCH_TYPE,
    **extra: Any,
) -> HostedToolDefinition:
    return hosted_tool(
        name=name,
        provider="anthropic",
        type=tool_type,
        tool_class="custom",
        config=drop_none(
            {
                "max_uses": max_uses,
                "allowed_domains": list(allowed_domains) if allowed_domains else None,
                "blocked_domains": list(blocked_domains) if blocked_domains else None,
                "citations": {"enabled": citations_enabled} if citations_enabled is not None else None,
                "max_content_tokens": max_content_tokens,
                "use_cache": use_cache,
                "response_inclusion": response_inclusion,
                **deepcopy(extra),
            }
        ),
    )


def anthropic_mcp_server(
    *,
    url: str,
    name: str,
    version: AnthropicMcpVersion = "legacy",
    authorization_token: str | None = None,
    enabled: bool | None = None,
    allowed_tools: list[str] | None = None,
    tool_configuration: dict[str, Any] | None = None,
    **extra: Any,
) -> HostedToolDefinition:
    config = deepcopy(tool_configuration) if tool_configuration is not None else {}
    if enabled is not None:
        config["enabled"] = enabled
    if allowed_tools is not None:
        config["allowed_tools"] = list(allowed_tools)
    try:
        mcp_beta = _ANTHROPIC_MCP_BETA_BY_VERSION[version]
    except KeyError as exc:
        raise ValidationError('Provider "anthropic" expects MCP helper version to be "legacy" or "current".') from exc
    return hosted_tool(
        name=name,
        provider="anthropic",
        type="mcp_toolset",
        tool_class="toolset",
        config=drop_none(
            {
                "server": {
                    "type": "url",
                    "name": name,
                    "url": url,
                    "authorization_token": authorization_token,
                },
                "default_config": config or None,
                **deepcopy(extra),
            }
        ),
        metadata={"anthropic_mcp_beta": mcp_beta},
    )


def anthropic_code_execution_tool(
    *,
    name: str = "code_execution",
    tool_type: str = _ANTHROPIC_DEFAULT_CODE_EXECUTION_TYPE,
    **extra: Any,
) -> HostedToolDefinition:
    return hosted_tool(
        name=name,
        provider="anthropic",
        type=tool_type,
        tool_class="code-execution",
        config=drop_none(deepcopy(extra)),
    )


def _parse_response_error(provider: str, response: Any) -> ProviderHTTPError:
    return ProviderHTTPError(
        f'Provider "{provider}" request failed with status {response.status_code}.',
        response.status_code,
        response_body="",
        response_headers=_response_headers(response),
    )


def _is_image_media_type(media_type: str | None) -> bool:
    return bool(media_type and media_type.lower().startswith("image/"))


def _has_uploaded_file_reference(messages: list[ModelMessage]) -> bool:
    for message in messages:
        for part in message.parts:
            if part.type != "file":
                continue
            if part.file_id is not None:
                return True
            if part.provider_metadata.get("anthropic_block_type") == "container_upload":
                return True
    return False


def _validate_compaction_request(input: ModelGenerateInput) -> None:
    options = input.provider_options or {}
    if options.get("compaction") is None:
        return
    choice = options.get("tool_choice") or {}
    output = options.get("output_config") or {}
    if (input.structured_output is not None or options.get("stop_sequences") is not None
            or (isinstance(output, dict) and output.get("format") is not None)
            or input.tool_choice not in (None, "auto", "none")
            or (isinstance(choice, dict) and choice.get("type") in {"any", "tool"})):
        raise ValidationError("Anthropic on-demand compaction cannot force tools, structured output, or stop sequences.")


def _extract_provider_options(provider_options: dict[str, Any] | None) -> tuple[dict[str, Any], list[str], str | None]:
    options = dict(provider_options or {})
    request_betas = _coerce_beta_headers(options.pop("anthropic_beta", None))
    mcp_beta = _merge_mcp_beta(
        _coerce_mcp_beta(options.pop("anthropic_mcp_beta", None)),
        _extract_mcp_beta_from_server_options(options.get("mcp_servers")),
    )
    compaction = options.get("compaction")
    if compaction is not None:
        if not isinstance(compaction, dict) or compaction.get("type") != "summarize":
            raise ValidationError("Anthropic compaction must have type=summarize.")
        if options.get("context_management") is not None:
            raise ValidationError("Anthropic compaction cannot be combined with context_management.")
        request_betas.append("compact-2026-09-04")
    options, binding = split_binding(options)
    if binding is not None:
        options["_block_binding"] = binding
        request_betas.append(BINDING_BETA)
    return options, request_betas, mcp_beta


def _tool_type(tool: dict[str, Any]) -> str | None:
    value = tool.get("type")
    return str(value) if isinstance(value, str) and value else None


def _tool_beta_headers(
    mapped_tools: list[dict[str, Any]] | None,
    provider_options: dict[str, Any],
    *,
    mcp_beta: str | None = None,
) -> list[str]:
    headers: list[str] = []
    tool_types = {
        tool_type
        for tool in mapped_tools or []
        if isinstance(tool, dict)
        for tool_type in [_tool_type(tool)]
        if tool_type is not None
    }
    raw_mcp_servers = provider_options.get("mcp_servers")
    if raw_mcp_servers is not None or "mcp_tool" in tool_types or "mcp_tool_use" in tool_types:
        headers.append(mcp_beta or _ANTHROPIC_MCP_BETA)
    return headers


def _normalize_anthropic_file(payload: dict[str, Any]) -> ProviderFile:
    return ProviderFile(
        provider="anthropic",
        id=str(payload.get("id") or ""),
        filename=payload.get("filename"),
        media_type=payload.get("mime_type"),
        size_bytes=payload.get("size_bytes"),
        status=payload.get("status"),
        created_at=payload.get("created_at"),
        downloadable=payload.get("downloadable"),
        metadata=dict(payload),
    )


def _normalize_binary(data: bytes | bytearray | memoryview) -> bytes:
    if isinstance(data, memoryview):
        return data.tobytes()
    return bytes(data)


def _anthropic_schema(schema: Any) -> dict[str, Any]:
    def sanitize(node: Any) -> Any:
        if isinstance(node, list):
            return [sanitize(item) for item in node]
        if not isinstance(node, dict):
            return node
        cleaned = {key: sanitize(value) for key, value in node.items() if key not in _ANTHROPIC_UNSUPPORTED_SCHEMA_KEYS}
        if cleaned.get("type") == "object":
            cleaned.setdefault("additionalProperties", False)
            properties = cleaned.get("properties")
            if isinstance(properties, dict):
                cleaned["properties"] = {str(key): sanitize(value) for key, value in properties.items()}
        return cleaned

    return sanitize(create_schema_adapter(schema).json_schema())


def _tool_block_type(part: FilePart) -> str:
    block_type = str(part.provider_metadata.get("anthropic_block_type") or "")
    if block_type:
        return block_type
    if _is_image_media_type(part.media_type):
        return "image"
    return "document"


def _document_source(part: FilePart) -> dict[str, Any]:
    if part.file_uri is not None:
        raise ValidationError('Provider "anthropic" does not support "file_uri". Use "file_id" instead.')
    if part.document_content is not None:
        return {"type": "content", "content": serialize_json_value(part.document_content)}
    if part.text is not None:
        return {"type": "text", "media_type": "text/plain", "data": part.text}
    if part.url is not None:
        return {"type": "url", "url": part.url}
    if part.data is not None:
        if (part.media_type or "").lower() == "text/plain":
            return {"type": "text", "media_type": "text/plain", "data": part.data}
        return {
            "type": "base64",
            "media_type": part.media_type or "application/pdf",
            "data": part.data,
        }
    return {"type": "file", "file_id": part.file_id}


def _image_source(part: FilePart) -> dict[str, Any]:
    if part.file_uri is not None:
        raise ValidationError('Provider "anthropic" does not support "file_uri". Use "file_id" instead.')
    if part.text is not None or part.document_content is not None:
        raise ValidationError('Provider "anthropic" image file blocks do not support "text" or "document_content" sources.')
    if part.url is not None:
        return {"type": "url", "url": part.url}
    if part.data is not None:
        return {
            "type": "base64",
            "media_type": part.media_type or "image/png",
            "data": part.data,
        }
    return {"type": "file", "file_id": part.file_id}


def _anthropic_file_block(part: FilePart) -> dict[str, Any]:
    validate_file_part(part)
    block_type = _tool_block_type(part)
    extra_fields = dict(part.provider_metadata.get("anthropic_block_fields") or {})
    if block_type == "container_upload":
        if part.file_id is None:
            raise ValidationError('Provider "anthropic" container uploads require "file_id".')
        return {"type": "container_upload", "file_id": part.file_id, **extra_fields}
    if block_type == "image":
        return {
            "type": "image",
            "source": _image_source(part),
            **({"cache_control": serialize_json_value(part.cache_control)} if part.cache_control is not None else {}),
            **extra_fields,
        }

    block = {
        "type": "document",
        "source": _document_source(part),
        **({"title": part.title or part.filename} if (part.title or part.filename) else {}),
        **({"context": part.context} if part.context else {}),
        **({"citations": {"enabled": bool(part.citations_enabled)}} if part.citations_enabled is not None else {}),
        **({"cache_control": serialize_json_value(part.cache_control)} if part.cache_control is not None else {}),
    }
    block.update(extra_fields)
    return block


def _map_block_parts(message: ModelMessage) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for part in message.parts:
        if part.type == "text":
            thinking_blocks = part.provider_metadata.get("anthropic_thinking_blocks")
            if isinstance(thinking_blocks, list):
                blocks.extend(deepcopy(thinking_blocks))
            raw_block = part.provider_metadata.get("anthropic_raw_block")
            if isinstance(raw_block, dict):
                blocks.append(deepcopy(raw_block))
                continue
            block: dict[str, Any] = {"type": "text", "text": part.text}
            if part.provider_metadata.get("cache_control") is not None:
                block["cache_control"] = serialize_json_value(part.provider_metadata.get("cache_control"))
            blocks.append(block)
        elif part.type == "image":
            image_block: dict[str, Any]
            if part.image.startswith("data:") and ";base64," in part.image:
                header, body = part.image[len("data:"):].split(";base64,", 1)
                image_block = {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": part.media_type or header.lower(),
                        "data": body,
                    },
                }
            else:
                image_block = {"type": "image", "source": {"type": "url", "url": part.image}}
            if part.provider_metadata.get("cache_control") is not None:
                image_block["cache_control"] = serialize_json_value(part.provider_metadata.get("cache_control"))
            blocks.append(image_block)
        elif part.type == "file":
            blocks.append(_anthropic_file_block(part))
        elif part.type == "tool-call":
            thinking_blocks = part.tool_call.provider_metadata.get("anthropic_thinking_blocks")
            if isinstance(thinking_blocks, list):
                blocks.extend(deepcopy(thinking_blocks))
            block_type = part.tool_call.provider_metadata.get("anthropic_tool_block_type") or "tool_use"
            blocks.append(
                {
                    "type": block_type,
                    "id": part.tool_call.id,
                    "name": part.tool_call.name,
                    "input": serialize_json_value(part.tool_call.input),
                    **tool_block_extras(part.tool_call.provider_metadata),
                    **({"toolset_name": part.tool_call.provider_metadata["toolset_name"]}
                       if part.tool_call.provider_metadata.get("toolset_name") is not None else {}),
                }
            )
        elif part.type == "provider-data":
            if part.provider == "anthropic" and isinstance(part.data, dict):
                if part.data.get("type") == "thinking_blocks" and isinstance(part.data.get("blocks"), list):
                    blocks.extend(deepcopy(part.data["blocks"]))
                elif part.data.get("type") == "raw_content_block" and isinstance(part.data.get("block"), dict):
                    blocks.append(deepcopy(part.data["block"]))
        elif part.type == "tool-result":
            raw_block = part.tool_result.provider_metadata.get("anthropic_raw_block")
            raw_block_type = str(raw_block.get("type") or "") if isinstance(raw_block, dict) else ""
            if isinstance(raw_block, dict) and (
                raw_block_type in {"mcp_tool_result", "web_search_tool_result", "web_fetch_tool_result"}
                or raw_block_type.endswith("_code_execution_tool_result")
            ):
                blocks.append(deepcopy(raw_block))
                continue
            blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": part.tool_result.tool_call_id,
                    "content": json.dumps(
                        part.tool_result.error.__dict__ if part.tool_result.is_error else part.tool_result.output
                    ),
                    "is_error": part.tool_result.is_error,
                    **({"toolset_name": part.tool_result.provider_metadata["toolset_name"]}
                       if part.tool_result.provider_metadata.get("toolset_name") is not None else {}),
                }
            )
        elif part.type == "code-result":
            raw_block = part.provider_metadata.get("anthropic_raw_block")
            if isinstance(raw_block, dict):
                blocks.append(deepcopy(raw_block))
    return blocks


def _uses_current_claude_contract(model_id: str) -> bool:
    normalized = model_id.strip().lower()
    return is_later_claude(normalized) or normalized.startswith(
        (*_CLAUDE_52, "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
    )


def _is_anthropic_adaptive_thinking_model(model_id: str) -> bool:
    normalized = model_id.strip().lower()
    return is_later_claude(normalized) or any(normalized.startswith(prefix) for prefix in _ANTHROPIC_ADAPTIVE_THINKING_PREFIXES)


def _supports_disabled_thinking(model_id: str) -> bool:
    normalized = model_id.strip().lower()
    if normalized.startswith("claude-haiku-5-5"):
        return True
    return (not _uses_current_claude_contract(normalized)
            and any(normalized.startswith(prefix) for prefix in _ANTHROPIC_DISABLE_THINKING_PREFIXES))


def _disabled_thinking_effort_is_capped(model_id: str) -> bool:
    normalized = model_id.strip().lower()
    return any(normalized.startswith(prefix) for prefix in _ANTHROPIC_DISABLED_THINKING_EFFORT_CAPPED_PREFIXES)


def _supports_mid_conversation_system_messages(model_id: str) -> bool:
    normalized = model_id.strip().lower()
    return is_later_claude(normalized) or any(normalized.startswith(prefix) for prefix in _ANTHROPIC_MID_CONVERSATION_SYSTEM_PREFIXES)


def _system_text(message: ModelMessage) -> str:
    return "\n".join(part.text for part in message.parts if part.type == "text")


def _leading_system_count(messages: list[ModelMessage]) -> int:
    count = 0
    for message in messages:
        if message.role != "system":
            break
        count += 1
    return count


def _system_prompt_from_messages(messages: list[ModelMessage], model_id: str | None = None) -> str:
    if model_id is not None and _supports_mid_conversation_system_messages(model_id):
        leading = messages[: _leading_system_count(messages)]
        return "\n".join(_system_text(message) for message in leading if _system_text(message))
    return "\n".join(_system_text(message) for message in messages if message.role == "system" and _system_text(message))


def _message_ends_with_server_tool_result(message: ModelMessage) -> bool:
    for part in reversed(message.parts):
        if part.type == "provider-data":
            continue
        if part.type == "code-result":
            block_type = str(part.provider_metadata.get("anthropic_tool_block_type") or "")
            return block_type.endswith("_code_execution_tool_result")
        if part.type != "tool-result":
            return False
        metadata = part.tool_result.provider_metadata
        block_type = str(metadata.get("anthropic_tool_block_type") or "")
        return block_type in {
            "mcp_tool_result",
            "web_search_tool_result",
            "web_fetch_tool_result",
        } or block_type.endswith("_code_execution_tool_result")
    return False


def _validate_mid_conversation_system_messages(messages: list[ModelMessage], model_id: str) -> None:
    if not _supports_mid_conversation_system_messages(model_id):
        return
    leading_count = _leading_system_count(messages)
    index = leading_count
    while index < len(messages):
        if messages[index].role != "system":
            index += 1
            continue
        section_start = index
        while index + 1 < len(messages) and messages[index + 1].role == "system":
            index += 1
        section_end = index
        previous = messages[section_start - 1] if section_start > 0 else None
        previous_is_valid = previous is not None and (
            previous.role == "user"
            or (previous.role == "assistant" and _message_ends_with_server_tool_result(previous))
        )
        if not previous_is_valid:
            raise ValidationError(
                'Provider "anthropic" requires mid-conversation system messages to immediately follow '
                "a user message or an assistant message ending in a server tool result."
            )
        next_message = messages[section_end + 1] if section_end + 1 < len(messages) else None
        if next_message is not None and next_message.role != "assistant":
            raise ValidationError(
                'Provider "anthropic" requires a mid-conversation system section to be the last section '
                'or be followed by an assistant message.'
            )
        index += 1


def _validate_assistant_prefill(messages: list[ModelMessage], model_id: str) -> None:
    normalized = model_id.strip().lower()
    if not is_later_claude(normalized) and not any(normalized.startswith(prefix) for prefix in _ANTHROPIC_ASSISTANT_PREFILL_UNSUPPORTED_PREFIXES):
        return
    if messages and messages[-1].role == "assistant":
        raise UnsupportedFeatureError(
            f'Provider "anthropic" does not support assistant prefill on model "{model_id}".'
        )


def _map_messages(messages: list[ModelMessage], model_id: str | None = None) -> list[dict[str, Any]]:
    supports_mid_conversation_system = bool(model_id and _supports_mid_conversation_system_messages(model_id))
    leading_system_count = _leading_system_count(messages) if supports_mid_conversation_system else 0
    mapped = []
    for index, message in enumerate(messages):
        if message.role == "system":
            if supports_mid_conversation_system and index >= leading_system_count:
                mapped.append({"role": "system", "content": _map_block_parts(message)})
            continue
        role = "assistant" if message.role == "assistant" else "user"
        if message.role == "tool":
            role = "user"
        mapped.append({"role": role, "content": _map_block_parts(message)})
    return mapped


def _map_tools(tools: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    mapped: list[dict[str, Any]] = []
    mcp_toolset_names: set[str] = set()
    for tool in tools.values():
        if not is_callable_tool_definition(tool):
            if tool.provider not in (None, "anthropic"):
                raise UnsupportedFeatureError(
                    f'Provider "anthropic" does not support hosted tools declared for provider "{tool.provider}".'
                )
            if tool.type == "mcp_toolset":
                config = tool.config if isinstance(tool.config, dict) else {}
                server = config.get("server") if isinstance(config, dict) else None
                if not isinstance(server, dict) or not server.get("name"):
                    raise UnsupportedFeatureError('Provider "anthropic" requires a named MCP server for "mcp_toolset".')
                server_name = str(server["name"])
                if server_name in mcp_toolset_names:
                    raise UnsupportedFeatureError(
                        f'Provider "anthropic" does not support multiple "mcp_toolset" entries for MCP server "{server_name}".'
                    )
                mcp_toolset_names.add(server_name)
                mcp_payload: dict[str, Any] = {
                    "type": "mcp_toolset",
                    "mcp_server_name": server_name,
                }
                if config.get("default_config") is not None:
                    mcp_payload["default_config"] = deepcopy(config["default_config"])
                if config.get("configs") is not None:
                    mcp_payload["configs"] = deepcopy(config["configs"])
                if config.get("cache_control") is not None:
                    mcp_payload["cache_control"] = deepcopy(config["cache_control"])
                mapped.append(mcp_payload)
                continue

            hosted_payload: dict[str, Any] = {"type": tool.type}
            if tool.type not in {"computer_toolset_20260801", "browser_toolset_20260801"}:
                hosted_payload["name"] = tool.name
            if isinstance(tool.config, dict):
                hosted_payload.update(deepcopy(tool.config))
            mapped.append(hosted_payload)
            continue
        callable_payload: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "input_schema": _anthropic_schema(tool.schema),
        }
        if tool.input_examples:
            callable_payload["input_examples"] = [serialize_json_value(item) for item in tool.input_examples]
        if tool.strict is not None:
            callable_payload["strict"] = tool.strict
        if tool.defer_loading is not None:
            callable_payload["defer_loading"] = tool.defer_loading
        if tool.eager_input_streaming is not None:
            callable_payload["eager_input_streaming"] = tool.eager_input_streaming
        if tool.allowed_callers:
            callable_payload["allowed_callers"] = list(tool.allowed_callers)
        if tool.cache_control is not None:
            callable_payload["cache_control"] = serialize_json_value(tool.cache_control)
        mapped.append(callable_payload)
    return mapped


def _extract_mcp_servers_from_tools(tools: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    servers: dict[str, dict[str, Any]] = {}
    for tool in tools.values():
        if is_callable_tool_definition(tool) or tool.type != "mcp_toolset":
            continue
        if tool.provider not in (None, "anthropic"):
            raise UnsupportedFeatureError(
                f'Provider "anthropic" does not support hosted tools declared for provider "{tool.provider}".'
            )
        config = tool.config if isinstance(tool.config, dict) else {}
        server = deepcopy(config.get("server")) if isinstance(config, dict) else None
        if not isinstance(server, dict) or not server.get("name") or not server.get("url"):
            raise UnsupportedFeatureError(
                'Provider "anthropic" requires MCP toolsets to declare "server.name" and "server.url".'
            )
        existing = servers.get(server["name"])
        if existing is not None and existing != server:
            raise UnsupportedFeatureError(
                f'Provider "anthropic" received conflicting MCP server definitions for "{server["name"]}".'
            )
        servers[server["name"]] = server
    return list(servers.values()) or None


def _merge_tool_payloads(
    mapped_tools: list[dict[str, Any]] | None,
    provider_options: dict[str, Any],
    *,
    mcp_servers: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    options = dict(provider_options)
    extra_tools = options.pop("tools", None)
    extra_mcp_servers = options.get("mcp_servers")
    if extra_mcp_servers is not None and not isinstance(extra_mcp_servers, list):
        raise ValidationError('Provider "anthropic" expects "provider_options[\'mcp_servers\']" to be a list when provided.')
    mapped_mcp_server_names = {
        str(server.get("name"))
        for server in mcp_servers or []
        if isinstance(server, dict) and server.get("name")
    }
    if isinstance(extra_mcp_servers, list):
        seen_extra_servers: dict[str, dict[str, Any]] = {}
        normalized_extra_servers: list[dict[str, Any]] = []
        for item in extra_mcp_servers:
            server_payload: dict[str, Any] | None = None
            if isinstance(item, HostedToolDefinition):
                if item.type != "mcp_toolset":
                    raise ValidationError(
                        'Provider "anthropic" only accepts MCP toolset helpers inside "provider_options[\'mcp_servers\']".'
                    )
                config = item.config if isinstance(item.config, dict) else {}
                server = deepcopy(config.get("server")) if isinstance(config, dict) else None
                if isinstance(server, dict):
                    server_payload = server
            elif isinstance(item, dict):
                server_payload = deepcopy(item)
            if not isinstance(server_payload, dict):
                raise ValidationError(
                    'Provider "anthropic" expects "provider_options[\'mcp_servers\']" entries to be dictionaries.'
                )
            name = server_payload.get("name")
            if not name:
                raise ValidationError(
                    'Provider "anthropic" requires each "provider_options[\'mcp_servers\']" entry to declare "name".'
                )
            name = str(name)
            existing = seen_extra_servers.get(name)
            if existing is not None and existing != server_payload:
                raise UnsupportedFeatureError(
                    f'Provider "anthropic" received conflicting MCP server definitions for "{name}".'
                )
            seen_extra_servers[name] = deepcopy(server_payload)
            normalized_extra_servers.append(server_payload)
            if name in mapped_mcp_server_names:
                raise UnsupportedFeatureError(
                    f'Provider "anthropic" does not support declaring MCP server "{name}" in both hosted toolsets and "provider_options[\'mcp_servers\']".'
                )
        extra_mcp_servers = normalized_extra_servers
    if mcp_servers:
        merged_mcp_servers = [*mcp_servers, *(deepcopy(extra_mcp_servers) if isinstance(extra_mcp_servers, list) else [])]
        options["mcp_servers"] = merged_mcp_servers
    if extra_tools is None:
        return mapped_tools, options
    if not isinstance(extra_tools, list):
        raise ValidationError('Provider "anthropic" expects "provider_options[\'tools\']" to be a list when provided.')
    if mapped_tools and any(
        isinstance(item, dict) and item.get("type") == "mcp_toolset" for item in mapped_tools
    ) and any(isinstance(item, dict) and item.get("type") == "mcp_toolset" for item in extra_tools):
        raise UnsupportedFeatureError(
            'Provider "anthropic" does not support mixing first-class "mcp_toolset" tools with raw "provider_options[\'tools\']" MCP toolsets.'
        )
    merged = [*list(mapped_tools or []), *(serialize_json_value(item) for item in extra_tools)]
    return merged or None, options


def _validate_model_tool_choice(model_id: str, choice: Any) -> None:
    normalized = model_id.strip().lower()
    # Haiku 5.5 still accepts forced tools, so later Haiku releases are left to the provider.
    later = is_later_claude(normalized) and not normalized.startswith("claude-haiku-")
    if not later and not normalized.startswith((
        *_CLAUDE_52, "claude-fable-5-1", "claude-mythos-5-1", "claude-opus-5-5", "claude-sonnet-5-5",
    )):
        return
    kind = choice.get("type") if isinstance(choice, dict) else choice
    if kind is not None and kind != "auto" and kind != "none":
        raise UnsupportedFeatureError(f'Provider "anthropic" model "{model_id}" only supports auto or none tool choice.')


def _map_tool_choice(
    tool_choice: str | ToolChoiceName | None,
    *,
    manual_extended_thinking: bool = False,
    model_id: str = "",
) -> dict[str, Any] | None:
    if tool_choice is None or tool_choice == "auto":
        return None
    if tool_choice == "none":
        return {"type": "none"}
    _validate_model_tool_choice(model_id, tool_choice)
    if manual_extended_thinking:
        raise UnsupportedFeatureError(
            'Provider "anthropic" only supports "tool_choice=auto" or "tool_choice=none" when manual extended thinking is enabled.'
        )
    if tool_choice == "required":
        return {"type": "any"}
    if not isinstance(tool_choice, ToolChoiceName):
        raise UnsupportedFeatureError(f'Provider "anthropic" does not support tool_choice={tool_choice!r}.')
    return {"type": "tool", "name": tool_choice.tool_name}


def _map_reasoning(input: ModelGenerateInput | GroundedModelGenerateInput, model_id: str) -> dict[str, Any] | None:
    if input.reasoning is None:
        return None
    if input.reasoning.effort is not None and input.reasoning.budget_tokens is not None:
        raise ValidationError('Provider "anthropic" does not accept reasoning.effort and reasoning.budget_tokens together.')
    if input.reasoning.effort is not None:
        if input.reasoning.effort == "none":
            if model_id.strip().lower().startswith("claude-sonnet-5-5"):
                return {"type": "between_tools"}
            if _supports_disabled_thinking(model_id):
                return {"type": "disabled"}
            raise UnsupportedFeatureError(
                f'Provider "anthropic" does not support disabling thinking through reasoning.effort="none" '
                f'on model "{model_id}".'
            )
        if input.reasoning.effort not in _ANTHROPIC_EFFORT_LEVELS:
            raise UnsupportedFeatureError(
                'Provider "anthropic" supports reasoning.effort values "low", "medium", "high", "xhigh", and "max".'
            )
        if _is_anthropic_adaptive_thinking_model(model_id):
            return {"type": "adaptive"}
        return None
    if input.reasoning.budget_tokens is None:
        return None
    if _is_anthropic_adaptive_thinking_model(model_id):
        raise UnsupportedFeatureError(
            f'Provider "anthropic" does not support reasoning.budget_tokens on model "{model_id}"; '
            "use reasoning.effort with adaptive thinking instead."
        )
    return {"type": "enabled", "budget_tokens": input.reasoning.budget_tokens}


def _map_structured_output(input: ModelGenerateInput) -> dict[str, Any] | None:
    if input.structured_output is None or input.structured_output.mode != "native":
        return None
    return {
        "format": {
            "type": "json_schema",
            "schema": _anthropic_schema(input.structured_output.schema),
        }
    }


def _map_effort(input: ModelGenerateInput | GroundedModelGenerateInput) -> str | None:
    if input.reasoning is None or input.reasoning.effort is None:
        return None
    if input.reasoning.effort == "none":
        return None
    if input.reasoning.effort not in _ANTHROPIC_EFFORT_LEVELS:
        raise UnsupportedFeatureError(
            'Provider "anthropic" supports reasoning.effort values "low", "medium", "high", "xhigh", and "max".'
        )
    return input.reasoning.effort


def _merge_output_config(
    mapped_output_config: dict[str, Any] | None,
    provider_options: dict[str, Any],
    *,
    effort: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    options = dict(provider_options)
    raw_output_config = options.pop("output_config", None)
    if raw_output_config is not None and not isinstance(raw_output_config, dict):
        raise ValidationError('Provider "anthropic" expects "provider_options[\'output_config\']" to be a dict.')
    output_config = deepcopy(raw_output_config) if isinstance(raw_output_config, dict) else {}
    for key, value in (mapped_output_config or {}).items():
        if key in output_config and output_config[key] != value:
            raise ValidationError(f'Provider "anthropic" received conflicting output_config.{key!s} values.')
        output_config[key] = value
    existing_effort = output_config.get("effort")
    if existing_effort is not None and existing_effort not in _ANTHROPIC_EFFORT_LEVELS:
        raise UnsupportedFeatureError(
            'Provider "anthropic" output_config.effort supports "low", "medium", "high", "xhigh", and "max".'
        )
    if effort is not None:
        if existing_effort is not None and existing_effort != effort:
            raise ValidationError('Pass either reasoning.effort or provider_options={"output_config": {"effort": ...}}, not both.')
        output_config["effort"] = effort
    return output_config or None, options


def _merge_thinking_config(
    mapped_thinking: dict[str, Any] | None,
    provider_options: dict[str, Any],
    default_binding: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    options = dict(provider_options)
    binding = options.pop("_block_binding", None)
    thinking, options = _merge_thinking_type(mapped_thinking, options)
    return bind_thinking(thinking, binding, default_binding), options


def _merge_thinking_type(
    mapped_thinking: dict[str, Any] | None,
    options: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    raw_thinking = options.pop("thinking", None)
    if raw_thinking is not None and not isinstance(raw_thinking, dict):
        raise ValidationError('Provider "anthropic" expects "provider_options[\'thinking\']" to be a dict.')
    if mapped_thinking is None:
        return deepcopy(raw_thinking) if isinstance(raw_thinking, dict) else None, options
    if raw_thinking is not None and raw_thinking != mapped_thinking:
        raise ValidationError('Pass either reasoning=... or provider_options={"thinking": ...}, not both.')
    return mapped_thinking, options


def _validate_adaptive_thinking_request(
    model_id: str,
    input: ModelGenerateInput | GroundedModelGenerateInput,
    provider_options: dict[str, Any],
) -> None:
    if not _is_anthropic_adaptive_thinking_model(model_id):
        return
    if input.temperature is not None:
        raise UnsupportedFeatureError(
            f'Provider "anthropic" does not support non-default temperature for model "{model_id}".'
        )
    configured = sorted(key for key in ("top_p", "top_k") if provider_options.get(key) is not None)
    if configured:
        joined = ", ".join(configured)
        raise UnsupportedFeatureError(
            f'Provider "anthropic" does not support non-default sampling parameters for model "{model_id}": {joined}.'
        )
    thinking = provider_options.get("thinking")
    if not isinstance(thinking, dict):
        return
    thinking_type = thinking.get("type")
    if thinking_type == "between_tools" and model_id.strip().lower().startswith("claude-sonnet-5-5"):
        return
    if thinking_type == "disabled" and _supports_disabled_thinking(model_id):
        return
    if thinking_type != "adaptive":
        raise UnsupportedFeatureError(
            f'Provider "anthropic" only supports adaptive thinking for model "{model_id}".'
        )


def _validate_final_thinking_config(
    model_id: str,
    thinking: dict[str, Any] | None,
    output_config: dict[str, Any] | None,
) -> None:
    if not thinking:
        return
    thinking_type = thinking.get("type")
    if thinking_type == "between_tools":
        if not model_id.strip().lower().startswith("claude-sonnet-5-5"):
            raise UnsupportedFeatureError(f'Provider "anthropic" does not support between_tools on model "{model_id}".')
        if output_config and output_config.get("effort") in {"xhigh", "max"}:
            raise UnsupportedFeatureError('Anthropic between_tools requires effort "high" or below.')
    if thinking_type == "disabled":
        if not _supports_disabled_thinking(model_id):
            raise UnsupportedFeatureError(
                f'Provider "anthropic" does not support thinking.type="disabled" on model "{model_id}".'
            )
        effort = output_config.get("effort") if output_config else None
        if _disabled_thinking_effort_is_capped(model_id) and effort in {"xhigh", "max"}:
            raise UnsupportedFeatureError(
                f'Provider "anthropic" only supports thinking.type="disabled" with effort "high" or below '
                f'on model "{model_id}".'
            )


def _default_max_tokens(model_id: str, thinking: dict[str, Any] | None) -> int:
    """Leave room for thinking, which counts against max_tokens."""
    thinking = thinking or {}
    if thinking.get("type") == "enabled":
        budget = thinking.get("budget_tokens")
        return max(_DEFAULT_THINKING_MAX_TOKENS, (budget if isinstance(budget, int) else 0) + _DEFAULT_MAX_TOKENS)
    if thinking.get("type") == "disabled":
        return _DEFAULT_MAX_TOKENS
    if thinking or _is_anthropic_adaptive_thinking_model(model_id):
        return _DEFAULT_THINKING_MAX_TOKENS
    return _DEFAULT_MAX_TOKENS


def _has_user_citations(block: Any) -> bool:
    if not isinstance(block, dict):
        return False
    if block.get("type") == "text":
        return bool(block.get("citations"))
    content = block.get("content")
    return block.get("type") == "search_result" and isinstance(content, list) and any(map(_has_user_citations, content))


def _validate_api_version_request(version: str | None, body: dict[str, Any]) -> dict[str, Any]:
    """Reject request shapes removed by Messages API version 2026-10-21."""
    if version != _ANTHROPIC_VERSION_2026_10_21:
        return body
    hint = f'API version "{version}"'
    fallback = 'or set anthropic_version="2023-06-01".'
    removed = [key for key in ("temperature", "top_p", "top_k") if body.get(key) is not None]
    if removed:
        raise UnsupportedFeatureError(f'Anthropic {hint} does not accept {", ".join(removed)}. Omit them {fallback}')
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        if message.get("role") == "assistant" and any(
            isinstance(block, dict) and block.get("type") == "document" for block in content
        ):
            raise UnsupportedFeatureError(
                f"Anthropic {hint} does not accept document blocks in assistant messages. Send them in a user message {fallback}"
            )
        if message.get("role") == "user" and any(map(_has_user_citations, content)):
            raise UnsupportedFeatureError(
                f"Anthropic {hint} does not accept citations on user text blocks. Remove them {fallback}"
            )
    return body


def _validate_model_specific_tools(model_id: str, tools: list[dict[str, Any]] | None) -> None:
    normalized = model_id.strip().lower()
    if _uses_current_claude_contract(normalized):
        later = is_later_claude(normalized)
        toolset = "computer_toolset_" if later and not normalized.startswith(_CLAUDE_56) else "computer_toolset_20260801"
        if any(str(item.get("type") or "").startswith("computer_")
               and not str(item.get("type")).startswith(toolset) for item in tools or []):
            raise UnsupportedFeatureError(
                f'Provider "anthropic" model "{model_id}" requires computer_toolset_20260801 for computer use.'
            )
        for item in tools or []:
            if (normalized.startswith(_CLAUDE_52) and str(item.get("type", "")).startswith("advisor_")
                    and item.get("model") not in _CLAUDE_52):
                raise UnsupportedFeatureError("Claude 5.2 requires a Fable 5.2 or Mythos 5.2 advisor.")
            if later:
                advisor = str(item.get("model") or "").lower()
                if normalized.startswith(_CLAUDE_56) and item.get("type") == "advisor_20260301":
                    allowed = _CLAUDE_56_ADVISORS + (("claude-sonnet-5-6",) if normalized.startswith("claude-sonnet-5-6") else ())
                    if not advisor.startswith(allowed):
                        raise UnsupportedFeatureError(f'Provider "anthropic" model "{model_id}" does not support advisor "{advisor}".')
                continue
            if item.get("type") == "advisor_20260301" and str(item.get("model") or "").startswith(
                ("claude-opus-4", "claude-sonnet-5")
            ) and not str(item.get("model") or "").startswith("claude-sonnet-5-5"):
                raise UnsupportedFeatureError(
                    f'Provider "anthropic" model "{model_id}" requires an advisor returning encrypted results.'
                )
        return
    if not any(normalized.startswith(prefix) for prefix in _ANTHROPIC_WEB_FETCH_UNSUPPORTED_PREFIXES):
        return
    if any(str(tool.get("type") or "").startswith("web_fetch") for tool in tools or [] if isinstance(tool, dict)):
        raise UnsupportedFeatureError(
            f'Provider "anthropic" does not support the server-side web fetch tool on model "{model_id}". '
            "Use web search, a callable fetch tool, or another supported Claude model."
        )


def _parse_tool_input(raw_input: str) -> tuple[Any, dict[str, Any]]:
    if not raw_input:
        return {}, {}
    try:
        return json.loads(raw_input), {}
    except Exception:
        return {"INVALID_JSON": raw_input}, {"invalid_tool_json": True, "raw_tool_json": raw_input}


def _parse_token_usage(payload: dict[str, Any]) -> TokenUsage | None:
    usage = payload.get("usage") or {}
    if not usage:
        return None
    # Anthropic reports cached input separately from "input_tokens".
    cached = token_count(usage.get("cache_read_input_tokens"))
    written = token_count(usage.get("cache_creation_input_tokens"))
    input_tokens = add_tokens(usage.get("input_tokens"), cached, written)
    output_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_input_tokens=cached,
        cache_write_input_tokens=written,
    )


def _text_part_from_block(block: dict[str, Any]) -> TextPart:
    provider_metadata = {}
    if block.get("citations") is not None:
        provider_metadata["citations"] = deepcopy(block["citations"])
    if block.get("cache_control") is not None:
        provider_metadata["cache_control"] = deepcopy(block["cache_control"])
    return TextPart(text=str(block.get("text") or ""), provider_metadata=provider_metadata)


def _anthropic_result_text(block: dict[str, Any]) -> str:
    for key in ("stdout", "stderr", "text", "result"):
        value = block.get(key)
        if isinstance(value, str) and value:
            return value
    content = block.get("content")
    if isinstance(content, str) and content:
        return content
    if content is not None:
        return json.dumps(serialize_json_value(content))
    return json.dumps(serialize_json_value(block))


def _parse_provider_tool_result_block(block: dict[str, Any]) -> ToolResultPart:
    block_type = str(block.get("type") or "")
    return ToolResultPart(
        tool_result=ToolExecutionResult(
            tool_call_id=str(block.get("tool_use_id") or block.get("id") or ""),
            tool_name=str(block.get("name") or block_type),
            output=serialize_json_value(block.get("content") or block),
            is_error=bool(block.get("is_error")),
            provider_metadata={
                "anthropic_tool_block_type": block_type,
                "provider_managed": True,
                "anthropic_raw_block": deepcopy(block),
            },
        )
    )


def _anthropic_finish_reason(reason: str | None) -> FinishReason | None:
    return "error" if reason == _SCHEMA_ENFORCEMENT_FAILED else normalize_finish_reason(reason)


def _parse_assistant_message(payload: dict[str, Any], *, later: bool = False, structured: bool = False) -> ModelMessage:
    parts: list[Any] = []
    pending_thinking_blocks: list[dict[str, Any]] = []
    content = payload.get("content") or []
    reason = payload.get("stop_reason")
    last_text = max((index for index, block in enumerate(content) if block.get("type") == "text"), default=-1)
    for index, block in enumerate(content):
        block_type = str(block.get("type") or "")
        if later and block_type == "tool_use" and reason != "tool_use":
            # An early stop can leave strict tool calls incomplete or invalid.
            continue
        if later and structured and block_type == "text" and (index != last_text or reason == _SCHEMA_ENFORCEMENT_FAILED):
            # Only the last text block holds the JSON output. Keep the rest replayable.
            hidden = TextPart(text="", provider_metadata={"anthropic_raw_block": deepcopy(block)})
            if pending_thinking_blocks:
                hidden.provider_metadata["anthropic_thinking_blocks"] = deepcopy(pending_thinking_blocks)
                pending_thinking_blocks.clear()
            parts.append(hidden)
        elif block_type == "text":
            text_part = _text_part_from_block(block)
            if pending_thinking_blocks:
                text_part.provider_metadata["anthropic_thinking_blocks"] = deepcopy(pending_thinking_blocks)
                pending_thinking_blocks.clear()
            parts.append(text_part)
        elif block_type in _ANTHROPIC_THINKING_BLOCK_TYPES:
            pending_thinking_blocks.append(deepcopy(block))
        elif block_type in {"tool_use", "server_tool_use", "mcp_tool_use"}:
            provider_metadata = {
                "anthropic_tool_block_type": block_type,
                "provider_managed": block_type in {"server_tool_use", "mcp_tool_use"},
                "anthropic_raw_block": deepcopy(block),
            }
            if block.get("toolset_name") is not None:
                provider_metadata["toolset_name"] = block["toolset_name"]
            if block.get("server_name") is not None:
                provider_metadata["server_name"] = block.get("server_name")
            if pending_thinking_blocks:
                provider_metadata["anthropic_thinking_blocks"] = deepcopy(pending_thinking_blocks)
                pending_thinking_blocks.clear()
            parts.append(
                ToolCallPart(
                    tool_call=ToolCall(
                        id=str(block.get("id") or ""),
                        name=str(block.get("name") or ""),
                        input=serialize_json_value(block.get("input") or {}),
                        provider_metadata=provider_metadata,
                        )
                    )
                )
        elif block_type in {"mcp_tool_result", "web_search_tool_result", "web_fetch_tool_result"}:
            parts.append(_parse_provider_tool_result_block(block))
        elif (
            block_type.endswith("_code_execution_tool_result")
            or block_type.endswith("_code_execution_result")
            or block_type == "code_execution_result"
        ):
            content = block.get("content")
            result_block = content if isinstance(content, dict) else block
            parts.append(
                CodeExecutionResultPart(
                    output=_anthropic_result_text(result_block),
                    outcome=str(result_block.get("type") or block_type),
                    provider_metadata={
                        "anthropic_tool_block_type": block_type,
                        "provider_managed": True,
                        "anthropic_raw_block": deepcopy(block),
                    },
                )
            )
        elif block_type == "compaction":
            parts.append(ProviderDataPart(provider="anthropic", data={
                "type": "raw_content_block", "block": deepcopy(block),
            }))
        elif block_type:
            if block_type == "fallback":
                pending_thinking_blocks.clear()
            parts.append(TextPart(text="", provider_metadata={"anthropic_raw_block": deepcopy(block)}))
    if pending_thinking_blocks:
        parts.append(
            ProviderDataPart(
                provider="anthropic",
                data={"type": "thinking_blocks", "blocks": deepcopy(pending_thinking_blocks)},
            )
        )
    if payload.get("stop_details") is not None:
        parts.append(
            ProviderDataPart(
                provider="anthropic",
                data={"type": "stop_details", "stop_details": deepcopy(payload["stop_details"])},
            )
        )
    return ModelMessage(role="assistant", parts=parts)


def _extract_web_search_sources(payload: dict[str, Any]) -> list[GroundingSource]:
    sources: list[GroundingSource] = []
    seen: set[tuple[str, str | None]] = set()
    results_by_url: dict[str, dict[str, Any]] = {}

    for block in payload.get("content") or []:
        if block.get("type") != "web_search_tool_result":
            continue
        content = block.get("content") or []
        if isinstance(content, dict):
            content = [content]
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "web_search_result":
                continue
            url = str(item.get("url") or "")
            if not url:
                continue
            results_by_url[url] = dict(item)
            key: tuple[str, str | None] = (url, None)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                GroundingSource(
                    url=url,
                    title=item.get("title"),
                    provider_metadata={"anthropic_web_search_result": dict(item)},
                )
            )

    for block in payload.get("content") or []:
        if block.get("type") != "text":
            continue
        for citation in block.get("citations") or []:
            if not isinstance(citation, dict) or citation.get("type") != "web_search_result_location":
                continue
            url = str(citation.get("url") or "")
            if not url:
                continue
            result = results_by_url.get(url, {})
            snippet = citation.get("cited_text") or result.get("cited_text")
            key = (url, str(snippet) if snippet is not None else None)
            if key in seen:
                continue
            seen.add(key)
            provider_metadata = {
                "anthropic_web_search_citation": dict(citation),
                **({"anthropic_web_search_result": result} if result else {}),
            }
            sources.append(
                GroundingSource(
                    url=url,
                    title=citation.get("title") or result.get("title"),
                    snippet=snippet,
                    provider_metadata=provider_metadata,
                )
            )

    return sources


def _build_web_search_tool(provider_options: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    remaining = dict(provider_options)
    web_search = remaining.pop("web_search", None)
    if web_search is False:
        raise ValidationError('Provider "anthropic" grounded generation requires web search to remain enabled.')
    if web_search is None or web_search is True:
        config: dict[str, Any] = {"type": _ANTHROPIC_DEFAULT_WEB_SEARCH_TYPE, "name": "web_search"}
    elif isinstance(web_search, dict):
        config = dict(web_search)
    else:
        raise ValidationError('Provider "anthropic" expects "provider_options[\'web_search\']" to be a dict or boolean.')
    config.setdefault("type", _ANTHROPIC_DEFAULT_WEB_SEARCH_TYPE)
    config.setdefault("name", "web_search")
    return config, remaining


@dataclass(slots=True)
class AnthropicFilesClient(FilesClient):
    api_key: str = field(repr=False)
    base_url: str
    anthropic_version: str
    fetch: Fetcher
    beta_headers: list[str] = field(default_factory=list)

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "anthropic-beta": _merge_beta_headers(self.beta_headers, _ANTHROPIC_FILES_BETA) or _ANTHROPIC_FILES_BETA,
        }
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    async def upload(
        self,
        *,
        data: bytes | bytearray | memoryview,
        filename: str,
        media_type: str = "application/pdf",
        purpose: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderFile:
        form_data = {"purpose": purpose or "user_data"}
        if metadata:
            form_data["metadata"] = json.dumps(metadata)
        response = await self.fetch(
            f"{self.base_url}/files",
            headers=self._headers(json_content=False),
            body={
                "data": form_data,
                "files": {"file": (filename, _normalize_binary(data), media_type)},
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                'Provider "anthropic" request failed.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_anthropic_file(await response.json())

    async def list(self) -> list[ProviderFile]:
        response = await self.fetch(
            f"{self.base_url}/files",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                'Provider "anthropic" request failed.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        return [_normalize_anthropic_file(dict(item)) for item in payload.get("data") or []]

    async def get(self, file_id: str) -> ProviderFile:
        response = await self.fetch(
            f"{self.base_url}/files/{file_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                'Provider "anthropic" request failed.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_anthropic_file(await response.json())

    async def download(self, file_id: str) -> bytes:
        response = await self.fetch(
            f"{self.base_url}/files/{file_id}/content",
            method="GET",
            headers=self._headers(json_content=False),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                'Provider "anthropic" request failed.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return await response.read()

    async def delete(self, file_id: str) -> bool:
        response = await self.fetch(
            f"{self.base_url}/files/{file_id}",
            method="DELETE",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                'Provider "anthropic" request failed.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        deleted_type = str(payload.get("type") or "")
        return bool(payload.get("deleted")) or deleted_type == "file_deleted"


@dataclass(slots=True)
class _AnthropicBase:
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    anthropic_version: str
    fetch: Fetcher
    beta_headers: list[str] = field(default_factory=list)
    prefix_mismatch_behavior: str | None = field(default=None, kw_only=True)

    def _merge_thinking(
        self, model_id: str, mapped: dict[str, Any] | None, options: dict[str, Any], request_betas: list[str],
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        default = self.prefix_mismatch_behavior if has_preserved_thinking(model_id) else None
        thinking, options = _merge_thinking_config(mapped, options, default)
        if has_binding(thinking) and BINDING_BETA not in request_betas:
            request_betas.append(BINDING_BETA)
        return thinking, options

    def _headers(self, extra_beta_headers: list[str] | None = None) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
        }
        merged = _merge_beta_headers(self.beta_headers, extra_beta_headers)
        if merged:
            headers["anthropic-beta"] = merged
        return headers

    def _message_beta_headers(
        self,
        *,
        messages: list[ModelMessage],
        provider_options: dict[str, Any],
        body_tools: list[dict[str, Any]] | None = None,
        request_betas: list[str],
        mcp_beta: str | None = None,
    ) -> list[str]:
        extra = list(request_betas)
        if any(
            part.type == "provider-data" and part.provider == "anthropic"
            and isinstance(part.data, dict)
            and isinstance(part.data.get("block"), dict)
            and part.data["block"].get("type") == "compaction"
            and part.data["block"].get("signature")
            for message in messages for part in message.parts
        ):
            extra.append("compact-2026-09-04")
        if _has_uploaded_file_reference(messages):
            extra.append(_ANTHROPIC_FILES_BETA)
        if provider_options.get("speed") == "fast":
            extra.append(_ANTHROPIC_FAST_MODE_BETA)
        extra.extend(_tool_beta_headers(body_tools, provider_options, mcp_beta=mcp_beta))
        return extra


@dataclass(slots=True)
class AnthropicCountTokensClient(_AnthropicBase, CountTokensClient):
    async def count(
        self,
        *,
        model_id: str,
        prompt: str | None = None,
        messages: list[ModelMessage] | None = None,
        system: str | None = None,
        tools: dict[str, Any] | None = None,
        provider_options: dict[str, Any] | None = None,
        options: Any = None,
    ) -> CountTokensResult:
        built_messages = messages
        if built_messages is None:
            content = prompt or ""
            built_messages = [ModelMessage(role="user", parts=[TextPart(text=content)])]
            if system:
                built_messages.insert(0, ModelMessage(role="system", parts=[TextPart(text=system)]))
        elif system:
            built_messages = [ModelMessage(role="system", parts=[TextPart(text=system)]), *built_messages]
        validate_message_parts(cast(Any, self), built_messages)
        _validate_mid_conversation_system_messages(built_messages, model_id)
        _validate_assistant_prefill(built_messages, model_id)
        extracted_options, request_betas, mcp_beta = _extract_provider_options(provider_options)
        if "_block_binding" in extracted_options or self.prefix_mismatch_behavior is not None:
            thinking, extracted_options = self._merge_thinking(model_id, None, extracted_options, request_betas)
            if thinking is not None:
                extracted_options["thinking"] = thinking
        _validate_model_tool_choice(model_id, extracted_options.get("tool_choice"))
        mcp_beta = _merge_mcp_beta(mcp_beta, _extract_mcp_beta_from_tools(tools))
        body_tools, extracted_options = _merge_tool_payloads(
            _map_tools(tools),
            extracted_options,
            mcp_servers=_extract_mcp_servers_from_tools(tools),
        )
        _validate_model_specific_tools(model_id, body_tools)
        body = _validate_api_version_request(self.anthropic_version, drop_none(
            {
                "model": model_id,
                "system": _system_prompt_from_messages(built_messages, model_id),
                "messages": _map_messages(built_messages, model_id),
                "tools": body_tools,
                **extracted_options,
            }
        ))
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/messages/count_tokens",
                headers=self._headers(
                    self._message_beta_headers(
                        messages=built_messages,
                        provider_options=extracted_options,
                        body_tools=body_tools,
                        request_betas=request_betas,
                        mcp_beta=mcp_beta,
                    )
                ),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                'Provider "anthropic" request failed.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        return CountTokensResult(
            total_tokens=payload.get("input_tokens"),
            details=[
                TokenCountDetail(
                    modality="input",
                    token_count=payload.get("input_tokens"),
                    provider_metadata=dict(payload),
                )
            ]
            if payload.get("input_tokens") is not None
            else [],
            raw_response=payload,
        )


async def _gate_later_claude_stream(
    events: AsyncIterable[StreamEvent], *, structured: bool, block_starts: list[StreamEvent],
) -> AsyncIterable[StreamEvent]:
    """Hold client tool calls and JSON output until the stop reason confirms them."""
    held: list[StreamEvent] = []
    holding = False
    async for event in events:
        if isinstance(event, StreamFinishEvent):
            reason = event.provider_finish_reason
            last_text = max((i for i, item in enumerate(held) if isinstance(item, StreamTextDeltaEvent)), default=-1)
            for index, item in enumerate(held):
                if isinstance(item, StreamToolCallEvent) and reason != "tool_use":
                    if not item.tool_call.provider_metadata.get("provider_managed"):
                        thinking = item.tool_call.provider_metadata.get("anthropic_thinking_blocks")
                        if thinking:
                            yield StreamProviderDataEvent(provider="anthropic", data={"type": "thinking_blocks", "blocks": thinking})
                        continue
                if structured and isinstance(item, StreamTextDeltaEvent) and (
                    index != last_text or reason == _SCHEMA_ENFORCEMENT_FAILED
                ):
                    # Same shape as generate(), so redaction covers the hidden text.
                    yield StreamTextDeltaEvent(text_delta="", provider_metadata={
                        "anthropic_raw_block": {"type": "text", "text": item.text_delta},
                    })
                    continue
                yield item
            held.clear()
            holding = False
        elif holding or (
            isinstance(event, StreamToolCallEvent) and not event.tool_call.provider_metadata.get("provider_managed")
        ) or (structured and isinstance(event, StreamTextDeltaEvent)):
            holding = True
            if (activity := stream_activity.get()) is not None:
                activity()
            previous = held[-1] if held else None
            if (isinstance(event, StreamTextDeltaEvent) and isinstance(previous, StreamTextDeltaEvent)
                    and not any(event is start for start in block_starts)):
                held[-1] = StreamTextDeltaEvent(text_delta=previous.text_delta + event.text_delta)
            else:
                held.append(event)
            continue
        yield event


@dataclass(slots=True)
class AnthropicLanguageModel(_AnthropicBase, LanguageModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: ANTHROPIC_CAPABILITIES)

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        validate_message_parts(cast(Any, self), input.messages)
        _validate_mid_conversation_system_messages(input.messages, self.model_id)
        _validate_assistant_prefill(input.messages, self.model_id)
        provider_options, request_betas, mcp_beta = _extract_provider_options(input.provider_options)
        _validate_compaction_request(input)
        _validate_adaptive_thinking_request(self.model_id, input, provider_options)
        _validate_model_tool_choice(self.model_id, provider_options.get("tool_choice"))
        mcp_beta = _merge_mcp_beta(mcp_beta, _extract_mcp_beta_from_tools(input.tools))
        body_tools, provider_options = _merge_tool_payloads(
            _map_tools(input.tools),
            provider_options,
            mcp_servers=_extract_mcp_servers_from_tools(input.tools),
        )
        _validate_model_specific_tools(self.model_id, body_tools)
        output_config, provider_options = _merge_output_config(
            _map_structured_output(input),
            provider_options,
            effort=_map_effort(input),
        )
        thinking, provider_options = self._merge_thinking(self.model_id, _map_reasoning(input, self.model_id), provider_options, request_betas)
        _validate_final_thinking_config(self.model_id, thinking, output_config)
        manual_extended_thinking = bool(thinking and thinking.get("type") == "enabled")
        body = _validate_api_version_request(self.anthropic_version, drop_none(
            {
                "model": self.model_id,
                "system": _system_prompt_from_messages(input.messages, self.model_id),
                "messages": _map_messages(input.messages, self.model_id),
                "tools": body_tools,
                "tool_choice": _map_tool_choice(
                    input.tool_choice,
                    manual_extended_thinking=manual_extended_thinking,
                    model_id=self.model_id,
                ),
                "temperature": input.temperature,
                "max_tokens": input.max_tokens or _default_max_tokens(self.model_id, thinking),
                "output_config": output_config,
                **provider_options,
                "thinking": thinking,
            }
        ))
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/messages",
                headers=self._headers(
                    self._message_beta_headers(
                        messages=input.messages,
                        provider_options=provider_options,
                        body_tools=body_tools,
                        request_betas=request_betas,
                        mcp_beta=mcp_beta,
                    )
                ),
                json_body=body,
                timeout_ms=input.timeout_ms,
            ),
            max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms or 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                "Anthropic request failed.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        assistant_message = _parse_assistant_message(
            payload, later=is_later_claude(self.model_id), structured=bool(output_config and output_config.get("format")),
        )
        return GenerateResult(
            messages=[assistant_message],
            text="".join(part.text for part in assistant_message.parts if part.type == "text"),
            finish_reason=_anthropic_finish_reason(payload.get("stop_reason")),
            provider_finish_reason=payload.get("stop_reason"),
            usage=_parse_token_usage(payload),
            raw_response=payload,
        )

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        validate_message_parts(cast(Any, self), input.messages)
        _validate_mid_conversation_system_messages(input.messages, self.model_id)
        _validate_assistant_prefill(input.messages, self.model_id)
        provider_options, request_betas, mcp_beta = _extract_provider_options(input.provider_options)
        _validate_compaction_request(input)
        _validate_adaptive_thinking_request(self.model_id, input, provider_options)
        _validate_model_tool_choice(self.model_id, provider_options.get("tool_choice"))
        mcp_beta = _merge_mcp_beta(mcp_beta, _extract_mcp_beta_from_tools(input.tools))
        body_tools, provider_options = _merge_tool_payloads(
            _map_tools(input.tools),
            provider_options,
            mcp_servers=_extract_mcp_servers_from_tools(input.tools),
        )
        _validate_model_specific_tools(self.model_id, body_tools)
        output_config, provider_options = _merge_output_config(
            _map_structured_output(input),
            provider_options,
            effort=_map_effort(input),
        )
        thinking, provider_options = self._merge_thinking(self.model_id, _map_reasoning(input, self.model_id), provider_options, request_betas)
        _validate_final_thinking_config(self.model_id, thinking, output_config)
        manual_extended_thinking = bool(thinking and thinking.get("type") == "enabled")
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/messages",
                headers=self._headers(
                    self._message_beta_headers(
                        messages=input.messages,
                        provider_options=provider_options,
                        body_tools=body_tools,
                        request_betas=request_betas,
                        mcp_beta=mcp_beta,
                    )
                ),
                json_body=_validate_api_version_request(self.anthropic_version, drop_none(
                    {
                        "model": self.model_id,
                        "system": _system_prompt_from_messages(input.messages, self.model_id),
                        "messages": _map_messages(input.messages, self.model_id),
                        "tools": body_tools,
                        "tool_choice": _map_tool_choice(
                            input.tool_choice,
                            manual_extended_thinking=manual_extended_thinking,
                            model_id=self.model_id,
                        ),
                        "temperature": input.temperature,
                        "max_tokens": input.max_tokens or _default_max_tokens(self.model_id, thinking),
                        "stream": True,
                        "output_config": output_config,
                        **provider_options,
                        "thinking": thinking,
                    }
                )),
                timeout_ms=input.timeout_ms,
                stream=True,
            ),
            max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms or 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                "Anthropic request failed.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )

        block_starts: list[StreamEvent] = []
        structured = bool(output_config and output_config.get("format"))

        async def generator() -> AsyncIterable[StreamEvent]:
            text_index: Any = None
            tool_buffers: dict[int, dict[str, Any]] = {}
            thinking_buffers: dict[int, dict[str, Any]] = {}
            pending_thinking_blocks: list[dict[str, Any]] = []
            usage: TokenUsage | None = None
            stream_usage: dict[str, Any] = {}
            finish_reason: str | None = None
            stop_details_emitted = False
            stopped = False
            async for event in parse_sse(response.iter_lines()):
                if not event.data:
                    continue
                payload = decode_sse_json(event.data)
                transformations = payload.get("input_transformations")
                if transformations is None and isinstance(payload.get("message"), dict):
                    transformations = payload["message"].get("input_transformations")
                if transformations is not None:
                    yield StreamProviderDataEvent(
                        provider="anthropic",
                        data={"type": "input_transformations", "input_transformations": deepcopy(transformations)},
                    )
                if event.event == "message_start" and isinstance(payload.get("message"), dict):
                    start_usage = payload["message"].get("usage")
                    if isinstance(start_usage, dict):
                        stream_usage.update(start_usage)
                if event.event == "content_block_delta" and payload.get("delta", {}).get("type") == "text_delta":
                    if pending_thinking_blocks:
                        yield StreamProviderDataEvent(
                            provider="anthropic",
                            data={"type": "thinking_blocks", "blocks": deepcopy(pending_thinking_blocks)},
                        )
                        pending_thinking_blocks.clear()
                    text_event = StreamTextDeltaEvent(text_delta=str(payload["delta"]["text"]))
                    if structured and payload.get("index") != text_index:
                        text_index = payload.get("index")
                        block_starts.append(text_event)
                    yield text_event
                elif event.event == "content_block_start" and payload.get("content_block", {}).get("type") in {
                    "thinking",
                    "redacted_thinking",
                }:
                    thinking_buffers[payload["index"]] = deepcopy(payload["content_block"])
                elif event.event == "content_block_start" and payload.get("content_block", {}).get("type") in {
                    "tool_use",
                    "server_tool_use",
                    "mcp_tool_use",
                }:
                    block = payload["content_block"]
                    tool_buffers[payload["index"]] = {
                        "id": str(block.get("id") or ""),
                        "name": str(block.get("name") or ""),
                        "input": "",
                        "provider_metadata": {
                            "anthropic_tool_block_type": block.get("type"),
                            "provider_managed": block.get("type") in {"server_tool_use", "mcp_tool_use"},
                            "anthropic_raw_block": deepcopy(block),
                            **({"toolset_name": block["toolset_name"]} if block.get("toolset_name") is not None else {}),
                            **({"server_name": block.get("server_name")} if block.get("server_name") is not None else {}),
                        },
                    }
                    if pending_thinking_blocks:
                        tool_buffers[payload["index"]]["provider_metadata"]["anthropic_thinking_blocks"] = deepcopy(
                            pending_thinking_blocks
                        )
                        pending_thinking_blocks.clear()
                elif event.event == "content_block_start" and payload.get("content_block", {}).get("type") in {
                    "mcp_tool_result",
                    "web_search_tool_result",
                    "web_fetch_tool_result",
                }:
                    yield StreamToolResultEvent(
                        tool_result=_parse_provider_tool_result_block(payload["content_block"]).tool_result
                    )
                elif event.event == "content_block_start" and payload.get("content_block", {}).get("type") in {"fallback", "compaction", "advisor_tool_result"}:
                    if payload["content_block"]["type"] in {"fallback", "compaction"}:
                        pending_thinking_blocks.clear()
                    yield StreamProviderDataEvent(
                        provider="anthropic",
                        data={"type": "raw_content_block", "block": deepcopy(payload["content_block"])},
                    )
                elif event.event == "content_block_start" and str(
                    payload.get("content_block", {}).get("type") or ""
                ).endswith("_code_execution_tool_result"):
                    yield StreamToolResultEvent(
                        tool_result=_parse_provider_tool_result_block(payload["content_block"]).tool_result
                    )
                elif event.event == "content_block_delta" and payload.get("index") in thinking_buffers:
                    delta = payload.get("delta") or {}
                    current_thinking = thinking_buffers[payload["index"]]
                    for key, value in delta.items():
                        if key == "type":
                            continue
                        if isinstance(value, str) and isinstance(current_thinking.get(key), str):
                            current_thinking[key] += value
                        else:
                            current_thinking[key] = deepcopy(value)
                elif event.event == "content_block_delta" and payload.get("delta", {}).get("type") == "input_json_delta":
                    current = tool_buffers.get(payload["index"])
                    if current is not None:
                        current["input"] += str(payload["delta"]["partial_json"])
                elif event.event == "content_block_stop":
                    thinking_block = thinking_buffers.pop(payload["index"], None)
                    if thinking_block is not None:
                        pending_thinking_blocks.append(thinking_block)
                        continue
                    current = tool_buffers.pop(payload["index"], None)
                    if current is not None:
                        parsed_input, metadata = _parse_tool_input(str(current["input"]))
                        provider_metadata = dict(current["provider_metadata"])
                        provider_metadata.update(metadata)
                        yield StreamToolCallEvent(
                            tool_call=ToolCall(
                                id=current["id"],
                                name=current["name"],
                                input=parsed_input,
                                provider_metadata=provider_metadata,
                            )
                        )
                elif event.event == "message_delta":
                    finish_reason = payload.get("delta", {}).get("stop_reason") or finish_reason
                    stop_details = payload.get("delta", {}).get("stop_details")
                    if stop_details is not None:
                        stop_details_emitted = True
                        yield StreamProviderDataEvent(
                            provider="anthropic",
                            data={"type": "stop_details", "stop_details": deepcopy(stop_details)},
                        )
                    delta_usage = payload.get("usage")
                    if isinstance(delta_usage, dict):
                        # Delta counts are cumulative and may omit the input counts sent at the start.
                        stream_usage.update({key: value for key, value in delta_usage.items() if value is not None})
                        usage = _parse_token_usage({"usage": stream_usage})
                elif event.event == "message_stop":
                    stopped = True
                    if pending_thinking_blocks:
                        yield StreamProviderDataEvent(
                            provider="anthropic",
                            data={"type": "thinking_blocks", "blocks": deepcopy(pending_thinking_blocks)},
                        )
                        pending_thinking_blocks.clear()
                    if not stop_details_emitted and payload.get("stop_details") is not None:
                        yield StreamProviderDataEvent(
                            provider="anthropic",
                            data={"type": "stop_details", "stop_details": deepcopy(payload["stop_details"])},
                        )
                    usage = usage or _parse_token_usage(payload) or _parse_token_usage({"usage": stream_usage})
                    yield StreamFinishEvent(
                        finish_reason=_anthropic_finish_reason(finish_reason or payload.get("stop_reason")),
                        provider_finish_reason=finish_reason or payload.get("stop_reason"),
                        usage=usage,
                    )
            if not stopped:
                raise truncated_stream_error(self.provider)

        if is_later_claude(self.model_id):
            return _gate_later_claude_stream(generator(), structured=structured, block_starts=block_starts)
        return generator()


@dataclass(slots=True)
class AnthropicGroundedLanguageModel(_AnthropicBase, GroundedLanguageModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: ANTHROPIC_GROUNDED_CAPABILITIES)

    async def generate(self, input: GroundedModelGenerateInput) -> GroundedGenerateResult:
        validate_message_parts(cast(Any, self), input.messages)
        _validate_mid_conversation_system_messages(input.messages, self.model_id)
        _validate_assistant_prefill(input.messages, self.model_id)
        provider_options, request_betas, mcp_beta = _extract_provider_options(input.provider_options)
        if provider_options.get("compaction") is not None:
            raise UnsupportedFeatureError("Use native Messages for on-demand compaction.")
        _validate_adaptive_thinking_request(self.model_id, input, provider_options)
        _validate_model_tool_choice(self.model_id, provider_options.get("tool_choice"))
        web_search_tool, remaining_options = _build_web_search_tool(provider_options)
        body_tools, remaining_options = _merge_tool_payloads([web_search_tool], remaining_options)
        _validate_model_specific_tools(self.model_id, body_tools)
        output_config, remaining_options = _merge_output_config(None, remaining_options, effort=_map_effort(input))
        thinking, remaining_options = self._merge_thinking(self.model_id, _map_reasoning(input, self.model_id), remaining_options, request_betas)
        _validate_final_thinking_config(self.model_id, thinking, output_config)
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/messages",
                headers=self._headers(
                    self._message_beta_headers(
                        messages=input.messages,
                        provider_options=remaining_options,
                        body_tools=body_tools,
                        request_betas=request_betas,
                        mcp_beta=mcp_beta,
                    )
                ),
                json_body=_validate_api_version_request(self.anthropic_version, drop_none(
                    {
                        "model": self.model_id,
                        "system": _system_prompt_from_messages(input.messages, self.model_id),
                        "messages": _map_messages(input.messages, self.model_id),
                        "tools": body_tools,
                        "temperature": input.temperature,
                        "max_tokens": input.max_tokens or _default_max_tokens(self.model_id, thinking),
                        "output_config": output_config,
                        **remaining_options,
                        "thinking": thinking,
                    }
                )),
                timeout_ms=input.timeout_ms,
            ),
            max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms or 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                "Anthropic request failed.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        assistant_message = _parse_assistant_message(payload, later=is_later_claude(self.model_id))
        return GroundedGenerateResult(
            messages=[assistant_message],
            text="".join(part.text for part in assistant_message.parts if part.type == "text"),
            sources=_extract_web_search_sources(payload),
            finish_reason=_anthropic_finish_reason(payload.get("stop_reason")),
            provider_finish_reason=payload.get("stop_reason"),
            usage=_parse_token_usage(payload),
            raw_response=payload,
        )


class _ValidatedAnthropicMessagesClient(AnthropicMessagesClient):
    """Apply known model constraints while preserving native request/response blocks."""

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        model_id = str(body.get("model") or "")
        _validate_api_version_request(self.headers.get("anthropic-version"), body)
        if not _uses_current_claude_contract(model_id):
            return await super().create(body, options)
        _validate_model_tool_choice(model_id, body.get("tool_choice"))
        _validate_model_specific_tools(model_id, body.get("tools"))
        # Reuse the normalized adapter's validation without mapping native content.
        input = ModelGenerateInput(messages=[], temperature=body.get("temperature"))
        _validate_adaptive_thinking_request(model_id, input, body)
        _validate_final_thinking_config(model_id, body.get("thinking"), body.get("output_config"))
        return await super().create(body, options)


def create_anthropic(
    *,
    api_key: str | None = None,
    base_url: str = "https://api.anthropic.com/v1",
    anthropic_version: str = "2023-06-01",
    beta_headers: str | list[str] | tuple[str, ...] | None = None,
    fetch: Fetcher | None = None,
    prefix_mismatch_behavior: PrefixMismatchBehavior | None = None,
) -> ProviderBundle:
    """Create an Anthropic provider.

    ``prefix_mismatch_behavior`` sets ``thinking.block_binding`` on models with preserved thinking.
    """
    if prefix_mismatch_behavior is not None:
        validate_binding(prefix_mismatch_behavior)
    resolved_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not resolved_key:
        raise ConfigurationError("Missing Anthropic API key.")
    requester = fetch or default_fetch
    resolved_betas = _coerce_beta_headers(beta_headers)
    native = ProviderAdapter(
        name="anthropic",
        language_model_factory=lambda model_id: AnthropicLanguageModel(
            provider="anthropic",
            model_id=model_id,
            api_key=resolved_key,
            base_url=base_url.rstrip("/"),
            anthropic_version=anthropic_version,
            fetch=requester,
            beta_headers=list(resolved_betas),
            prefix_mismatch_behavior=prefix_mismatch_behavior,
        ),
        grounded_language_model_factory=lambda model_id: AnthropicGroundedLanguageModel(
            provider="anthropic",
            model_id=model_id,
            api_key=resolved_key,
            base_url=base_url.rstrip("/"),
            anthropic_version=anthropic_version,
            fetch=requester,
            beta_headers=list(resolved_betas),
            prefix_mismatch_behavior=prefix_mismatch_behavior,
        ),
        files_client_factory=lambda: AnthropicFilesClient(
            api_key=resolved_key,
            base_url=base_url.rstrip("/"),
            anthropic_version=anthropic_version,
            fetch=requester,
            beta_headers=list(resolved_betas),
        ),
        count_tokens_client_factory=lambda: AnthropicCountTokensClient(
            provider="anthropic",
            model_id="",
            api_key=resolved_key,
            base_url=base_url.rstrip("/"),
            anthropic_version=anthropic_version,
            fetch=requester,
            beta_headers=list(resolved_betas),
            prefix_mismatch_behavior=prefix_mismatch_behavior,
        ),
    )
    native.messages_client_factory = lambda: _ValidatedAnthropicMessagesClient(
        provider="anthropic", base_url=base_url.rstrip("/"), fetch=requester,
        headers={"x-api-key": resolved_key, "content-type": "application/json",
                 "anthropic-version": anthropic_version,
                 "anthropic-beta": _merge_beta_headers(resolved_betas, "compact-2026-09-04") or "compact-2026-09-04"},
    )
    return create_provider_bundle(
        name="anthropic",
        native=native,
        agent_capabilities=ANTHROPIC_CAPABILITIES.agent_capabilities or AgentCapabilities(),
        portable_support=PortableSupport(
            text_generation=True,
            streaming=True,
            structured_output=True,
            tools=True,
            embeddings=False,
            grounding=True,
            retrieval=True,
            transcription=False,
            speech=False,
            portable_badge=True,
            tier="portable",
        ),
    )
