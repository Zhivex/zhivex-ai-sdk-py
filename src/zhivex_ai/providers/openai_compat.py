from __future__ import annotations

import asyncio
import base64
import builtins
import json
import os
import time
from collections.abc import AsyncIterable, Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from typing import Any
from urllib.parse import urlencode, urlparse, urlunparse

from .._http import Fetcher, default_fetch
from .._sse import decode_sse_json, mark_truncated, parse_sse, truncated_stream_error
from .._usage import with_openai_usage_details
from ..errors import (
    ConfigurationError,
    ProviderHTTPError,
    UnsupportedFeatureError,
    ValidationError,
    ZhivexAIError,
    _response_headers,
)
from ..messages import (
    is_callable_tool_definition,
    is_hosted_tool_definition,
    validate_file_part,
    validate_message_parts,
)
from ..realtime import (
    CallbackRealtimeSession,
    RealtimeConnectionFactory,
    RealtimeSessionCallbacks,
    encode_audio_frame,
    open_websocket_connection,
    tool_result_payload,
)
from ..runtime import _with_response_retry as with_retry
from ..schema import create_schema_adapter
from ..types import (
    AgentCapabilities,
    AudioFrame,
    AudioInput,
    BatchesClient,
    ContainersClient,
    ConversationsClient,
    EmbeddingContent,
    EmbeddingModel,
    EmbedResult,
    FilePart,
    FilesClient,
    FileSearchBatch,
    FileSearchDocument,
    FileSearchDocumentListResult,
    FileSearchOperation,
    FileSearchSearchResult,
    FileSearchStore,
    FileSearchStoreListResult,
    FileSearchStoresClient,
    GenerateResult,
    GroundedGenerateResult,
    GroundedLanguageModel,
    GroundedModelGenerateInput,
    GroundingSource,
    ImagesClient,
    ImagesResult,
    LanguageModel,
    ModelCapabilities,
    ModelGenerateInput,
    ModelMessage,
    ModerationsClient,
    ProviderDataPart,
    ProviderFile,
    ProviderImage,
    ProviderUpload,
    ProviderUploadPart,
    RealtimeAudioOutputEvent,
    RealtimeConnectOptions,
    RealtimeErrorEvent,
    RealtimeModel,
    RealtimeResponseCompletedEvent,
    RealtimeSession,
    RealtimeSessionConfig,
    RealtimeSessionEndedEvent,
    RealtimeTextDeltaEvent,
    RealtimeTokenResult,
    RealtimeToolCallEvent,
    RealtimeTranscriptEvent,
    ResponsesClient,
    RetryOptions,
    SkillsClient,
    SpeechModel,
    SpeechOutput,
    StreamEvent,
    StreamFinishEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    TextPart,
    TokenUsage,
    ToolCall,
    ToolCallPart,
    ToolChoiceName,
    ToolExecutionResult,
    ToolResultPart,
    TranscriptionModel,
    TranscriptionOutput,
    UploadsClient,
)
from ._gpt6_limits import (
    AZURE_EARLY_GPT6,
    validate_azure_early_gpt6,
    validate_gpt6_output_limit,
    with_encrypted_reasoning,
)
from ._model_families import GPT6_CYBER, gpt6_base, gpt6_kind, is_gpt6_family
from ._openai_astra63 import ASTRA_63, astra_media_input, validate_astra_options
from ._openai_responses_normalization import (
    _image_media_type_from_format,
    _is_openai_attributed_item,
    _is_openai_final_message,
    _is_provider_managed_output_item,
    _normalize_tool_call_input,
    _parse_output_item,
    _parse_provider_data_output_item,
    _parse_provider_data_value,
    _parse_response_finish_reason,
    _parse_responses_message,
    _parse_responses_usage,
    _provider_managed_tool_call,
    _response_reference_part,
)
from ._payload import drop_none
from ._qwen4 import is_qwen4, qwen4_part_options, qwen4_video_content
from ._qwen_omni import is_qwen_omni, omni_file_content, validate_omni_input
from ._responses_replay import (
    StreamReplay,
    needs_ordered_replay,
    ordered_items,
    uses_developer_instructions,
    with_developer_instructions,
)
from ._responses_stream_items import ResponsesStreamItems
from .base import ProviderAdapter

_TERMINAL_RESPONSE_STATUSES = {"completed", "failed", "incomplete", "cancelled"}

MAX_STREAM_RAW_CHUNKS = 1_000
MAX_STREAM_AUDIO_BASE64_BYTES = 64 * 1024 * 1024


def _openai_compat_agent_capabilities(provider_name: str) -> AgentCapabilities:
    if provider_name in {"openai", "azure-openai"}:
        return AgentCapabilities(
            support_tier="tier-a",
            tool_choice_none=True,
            approval_requests=True,
            hosted_web_search=True,
            hosted_file_search=True,
            remote_mcp=True,
            computer_use=True,
            code_execution=provider_name == "openai",
            hosted_tool_provider_aliases=("openai",) if provider_name == "azure-openai" else (),
        )
    if provider_name == "openrouter":
        return AgentCapabilities(
            support_tier="tier-c",
            tool_choice_none=True,
            hosted_web_search=True,
        )
    if provider_name == "qwen":
        return AgentCapabilities(
            support_tier="tier-b",
            tool_choice_none=True,
            hosted_web_search=True,
            hosted_file_search=True,
            remote_mcp=True,
            code_execution=True,
        )
    if provider_name == "kimi":
        return AgentCapabilities(
            support_tier="tier-c",
            tool_choice_none=True,
        )
    if provider_name == "ollama":
        return AgentCapabilities(
            support_tier="tier-c",
            tool_choice_none=False,
        )
    if provider_name == "vllm":
        return AgentCapabilities(
            support_tier="tier-b",
            tool_choice_none=True,
        )
    return AgentCapabilities()


def _with_agent_capabilities(capabilities: ModelCapabilities, agent_capabilities: AgentCapabilities) -> ModelCapabilities:
    return replace(capabilities, agent_capabilities=agent_capabilities)


OPENAI_COMPAT_CAPABILITIES = ModelCapabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    parallel_tool_calls=True,
    vision=True,
    files=False,
    audio_input=False,
    audio_output=False,
    embeddings=True,
    reasoning=True,
    web_search=False,
)

OPENAI_COMPAT_TRANSCRIPTION_CAPABILITIES = replace(
    OPENAI_COMPAT_CAPABILITIES,
    streaming=False,
    tools=False,
    structured_output=False,
    json_mode=False,
    tool_choice=False,
    parallel_tool_calls=False,
    vision=False,
    audio_input=True,
    audio_output=False,
    embeddings=False,
    reasoning=False,
    web_search=False,
    agent_capabilities=AgentCapabilities(),
)

OPENAI_COMPAT_SPEECH_CAPABILITIES = replace(
    OPENAI_COMPAT_TRANSCRIPTION_CAPABILITIES,
    audio_input=False,
    audio_output=True,
)

OPENAI_COMPAT_GROUNDED_CAPABILITIES = replace(
    OPENAI_COMPAT_CAPABILITIES,
    web_search=True,
)

OPENAI_COMPAT_REALTIME_CAPABILITIES = replace(
    OPENAI_COMPAT_CAPABILITIES,
    audio_input=True,
    audio_output=True,
    realtime=True,
    realtime_audio_input=True,
    realtime_audio_output=True,
    realtime_tools=True,
    realtime_browser_tokens=True,
)



def _parse_json_error(provider_name: str, status_code: int, body: str, *, response: Any = None) -> ProviderHTTPError:
    return ProviderHTTPError(
        f"{provider_name} request failed with status {status_code}.", status_code,
        response_body=body, response_headers=_response_headers(response),
    )


def _request_url(base_url: str, path: str, params: dict[str, Any] | None = None) -> str:
    if not params:
        return f"{base_url}{path}"
    pairs: list[tuple[str, str]] = []
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            pairs.extend((key, str(item)) for item in value if item is not None)
            continue
        pairs.append((key, str(value)))
    query = urlencode(pairs)
    return f"{base_url}{path}" if not query else f"{base_url}{path}?{query}"


def _system_instructions(messages: list[ModelMessage]) -> str | None:
    text = "\n".join(
        part.text for message in messages if message.role == "system" for part in message.parts if part.type == "text"
    )
    return text or None


def _map_file_part(part: FilePart) -> dict[str, Any]:
    validate_file_part(part)
    if part.text is not None or part.document_content is not None:
        raise ValidationError('This SDK does not map FilePart "text" or "document_content" to OpenAI-compatible file inputs.')
    payload: dict[str, Any] = {"type": "input_file"}
    if part.data is not None:
        payload["file_data"] = part.data
    if part.file_id is not None:
        payload["file_id"] = part.file_id
    if part.url is not None:
        payload["file_url"] = part.url
    if part.filename is not None:
        payload["filename"] = part.filename
    return payload


def _map_message_content(message: ModelMessage, *, astra63: bool = False) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for part in message.parts:
        if part.type == "text":
            content.append({"type": "output_text" if message.role == "assistant" else "input_text", "text": part.text})
        elif part.type == "image":
            content.append({"type": "input_image", "image_url": part.image})
        elif part.type == "file":
            media = astra_media_input(part, message.role) if astra63 else None
            content.append(media or _map_file_part(part))
    return content


def _map_qwen_responses_message_content(message: ModelMessage, model_id: str = "") -> str | list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    text_chunks: list[str] = []
    for part in message.parts:
        if part.type == "text":
            text_chunks.append(part.text)
            content.append(
                {
                    "type": "output_text" if message.role == "assistant" else "input_text",
                    "text": part.text,
                }
            )
        elif part.type == "image":
            if message.role == "assistant":
                raise UnsupportedFeatureError(
                    'Provider "qwen" Responses history does not accept assistant image input.'
                )
            content.append({"type": "input_image", "image_url": part.image})
        elif part.type == "file":
            if message.role == "assistant":
                raise UnsupportedFeatureError(
                    'Provider "qwen" Responses history does not accept assistant file input.'
                )
            if is_qwen4(model_id):
                content.append(qwen4_video_content(part, chat=False))
            else:
                content.append(omni_file_content(part) if is_qwen_omni(model_id) else _map_file_part(part))
        if is_qwen4(model_id) and part.type in ("text", "image", "file"):
            content[-1].update(qwen4_part_options(part))
    if message.role != "assistant" and content and all(item.get("type") == "input_text" and len(item) == 2 for item in content):
        return "".join(text_chunks)
    return content


def _serialize_tool_output(tool_result: ToolExecutionResult) -> str:
    value = (
        {"message": tool_result.error.message}
        if tool_result.is_error and tool_result.error is not None
        else tool_result.output
    )
    return json.dumps(value)


def _serialize_provider_data_input(message: ModelMessage, provider_name: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    accepted_providers = {provider_name}
    if provider_name == "azure-openai":
        accepted_providers.add("openai")
    for part in message.parts:
        if getattr(part, "type", None) != "provider-data":
            continue
        provider = getattr(part, "provider", "")
        data = getattr(part, "data", None)
        if provider not in accepted_providers:
            continue
        if provider_name == "openai" and isinstance(data, dict) and data.get("type") == "openai_multi_agent_item":
            if isinstance(data.get("item"), dict):
                items.append(deepcopy(data["item"]))
            continue
        if provider_name == "openai" and isinstance(data, dict) and data.get("type") == "reasoning" and data.get("encrypted_content"):
            items.append(deepcopy(data))
            continue
        if isinstance(data, dict) and data.get("type") in {"program", "program_output"}:
            items.append(deepcopy(data))
            continue
        parsed = _parse_provider_data_value(data, provider_name)
        if parsed is None:
            continue
        if getattr(parsed, "type", None) == "mcp_approval_response":
            items.append(drop_none(asdict(parsed)))
    return items


def _responses_call_item(part: ToolCallPart) -> dict[str, Any]:
    # Reuse the standard mapping for a single call.
    return _to_responses_input([ModelMessage(role="assistant", parts=[part])], "openai")[0]


def _to_responses_input(messages: list[ModelMessage], provider_name: str, model_id: str = "") -> list[dict[str, Any]]:
    astra63 = provider_name == "openai" and gpt6_base(model_id) == ASTRA_63 and gpt6_kind(model_id) == "general"
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            continue
        if message.role == "tool":
            for part in message.parts:
                if isinstance(part, ToolResultPart):
                    if part.tool_result.provider_metadata.get("item_type") == "computer_call":
                        result = part.tool_result
                        if result.is_error or not isinstance(result.output, dict):
                            raise ValidationError("Cannot replay an unsuccessful computer effect.")
                        output = result.output.get("output")
                        checks = result.output.get("acknowledged_safety_checks", [])
                        pending = result.provider_metadata.get("pending_safety_checks", [])
                        if not isinstance(output, dict) or output.get("type") != "computer_screenshot" or checks != pending:
                            raise ValidationError("Computer screenshot or safety acknowledgement does not match its call.")
                        items.append({
                            "type": "computer_call_output", "call_id": result.tool_call_id,
                            "output": deepcopy(output), "acknowledged_safety_checks": deepcopy(checks),
                        })
                        continue
                    payload: dict[str, Any] = {
                            "type": "function_call_output",
                            "call_id": part.tool_result.tool_call_id,
                            "output": _serialize_tool_output(part.tool_result),
                        }
                    caller = part.tool_result.provider_metadata.get("caller")
                    if isinstance(caller, dict):
                        payload["caller"] = deepcopy(caller)
                    items.append(payload)
            items.extend(_serialize_provider_data_input(message, provider_name))
            continue

        if needs_ordered_replay(message, provider_name):
            items.extend(ordered_items(
                message, provider_name,
                content=lambda parts: _map_message_content(ModelMessage(role="assistant", parts=parts), astra63=astra63),
                call=_responses_call_item,
                other=lambda part: _serialize_provider_data_input(ModelMessage(role="assistant", parts=[part]), provider_name),
            ))
            continue

        if provider_name == "openai" and message.role == "assistant":
            # Opaque attributed items already carry their text and client calls.
            ordinary_parts = [
                part for part in message.parts
                if not (
                    getattr(part, "provider_metadata", {}).get("openai_multi_agent_item")
                    or isinstance(part, ToolCallPart) and part.tool_call.provider_metadata.get("openai_multi_agent_item")
                )
            ]
            content = _map_message_content(ModelMessage(role=message.role, parts=ordinary_parts), astra63=astra63)
        else:
            content = _map_message_content(message, astra63=astra63)
        if content:
            items.append(
                {
                    "type": "message",
                    "role": "assistant" if message.role == "assistant" else "user",
                    "content": content,
                }
            )

        if message.role == "assistant":
            # Preserve provider-owned response items before the function calls
            # they initiated. Programmatic Tool Calling relies on this order
            # when output items are replayed with store=False.
            items.extend(_serialize_provider_data_input(message, provider_name))
            for part in message.parts:
                if isinstance(part, ToolCallPart):
                    if provider_name == "openai" and part.tool_call.provider_metadata.get("openai_multi_agent_item"):
                        continue
                    if part.tool_call.provider_metadata.get("item_type") == "computer_call":
                        native = deepcopy(part.tool_call.provider_metadata)
                        native.pop("provider_managed", None)
                        native.pop("item_type", None)
                        items.append(native)
                        continue
                    payload = {
                            "type": "function_call",
                            "call_id": part.tool_call.id,
                            "name": part.tool_call.name,
                            "arguments": json.dumps(part.tool_call.input),
                        }
                    caller = part.tool_call.provider_metadata.get("caller")
                    if isinstance(caller, dict):
                        payload["caller"] = deepcopy(caller)
                    items.append(payload)
        else:
            items.extend(_serialize_provider_data_input(message, provider_name))
    return items


def _to_qwen_responses_input(messages: list[ModelMessage], model_id: str = "") -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            continue
        if message.role == "tool":
            for part in message.parts:
                if isinstance(part, ToolResultPart):
                    items.append(
                        {
                            "type": "function_call_output",
                            "call_id": part.tool_result.tool_call_id,
                            "output": _serialize_tool_output(part.tool_result),
                        }
                    )
            items.extend(_serialize_provider_data_input(message, "qwen"))
            continue
        if needs_ordered_replay(message, "qwen", verbatim=is_qwen4(model_id)):
            items.extend(ordered_items(
                message, "qwen", verbatim=is_qwen4(model_id),
                content=lambda parts: _map_qwen_responses_message_content(ModelMessage(role="assistant", parts=parts), model_id),
                message_item=lambda body: {"role": "assistant", "content": body},
                call=lambda part: {
                    "type": "function_call", "call_id": part.tool_call.id, "name": part.tool_call.name,
                    "arguments": json.dumps(part.tool_call.input),
                },
                other=lambda part: _serialize_provider_data_input(ModelMessage(role="assistant", parts=[part]), "qwen"),
            ))
            continue
        content = _map_qwen_responses_message_content(message, model_id)
        if content:
            items.append(
                {
                    "role": "assistant" if message.role == "assistant" else "user",
                    "content": content,
                }
            )
        if message.role == "assistant":
            for part in message.parts:
                if isinstance(part, ToolCallPart):
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": part.tool_call.id,
                            "name": part.tool_call.name,
                            "arguments": json.dumps(part.tool_call.input),
                        }
                    )
        items.extend(_serialize_provider_data_input(message, "qwen"))
    return items


def _map_hosted_tool(tool: Any, provider_name: str) -> dict[str, Any]:
    provider = getattr(tool, "provider", None)
    accepted_providers = {None, provider_name}
    if provider_name == "azure-openai":
        accepted_providers.add("openai")
    if provider not in accepted_providers:
        raise ValidationError(
            f'Hosted tool "{getattr(tool, "name", "")}" targets provider "{provider}", but this model uses "{provider_name}".'
        )
    payload = {"type": tool.type}
    if isinstance(tool.config, dict):
        payload.update(deepcopy(tool.config))
    elif tool.config is not None:
        payload["config"] = deepcopy(tool.config)
    return drop_none(payload)


def _map_tools(tools: dict[str, Any] | None, *, provider_name: str) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    mapped = []
    for tool in tools.values():
        if tool.metadata.get("zhivex_native_computer") == "openai-ga":
            if provider_name != "openai":
                raise ValidationError("Native GA computer execution is supported only on OpenAI Responses.")
            mapped.append({"type": "computer"})
            continue
        if is_hosted_tool_definition(tool):
            mapped.append(_map_hosted_tool(tool, provider_name))
            continue
        parameters = create_schema_adapter(tool.schema).json_schema()
        if getattr(tool, "source", None) == "mcp":
            parameters = _normalize_openai_strict_tool_schema(parameters)
        _validate_openai_strict_tool_schema(tool.name, parameters)
        mapped.append(
            drop_none(
                {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "strict": True,
                "parameters": parameters,
                    "output_schema": create_schema_adapter(tool.output_schema).json_schema()
                    if tool.output_schema is not None
                    else None,
                    "allowed_callers": list(tool.allowed_callers) if tool.allowed_callers else None,
                    "defer_loading": tool.defer_loading,
                }
            )
        )
    return mapped


def _resolve_json_schema_ref(ref: str, root: dict[str, Any]) -> dict[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    current: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current if isinstance(current, dict) else None


def _visit_json_schema_nodes(schema: Any, root: dict[str, Any], visit: Any, seen: set[int]) -> None:
    if not isinstance(schema, dict):
        if isinstance(schema, list):
            for item in schema:
                _visit_json_schema_nodes(item, root, visit, seen)
        return
    marker = id(schema)
    if marker in seen:
        return
    seen.add(marker)
    visit(schema)
    ref = schema.get("$ref")
    if isinstance(ref, str):
        resolved = _resolve_json_schema_ref(ref, root)
        if resolved is not None:
            _visit_json_schema_nodes(resolved, root, visit, seen)
    for key in ("properties", "$defs", "definitions", "patternProperties"):
        nested = schema.get(key)
        if isinstance(nested, dict):
            for value in nested.values():
                _visit_json_schema_nodes(value, root, visit, seen)
    if isinstance(schema.get("additionalProperties"), dict):
        _visit_json_schema_nodes(schema["additionalProperties"], root, visit, seen)
    if isinstance(schema.get("items"), dict):
        _visit_json_schema_nodes(schema["items"], root, visit, seen)
    elif isinstance(schema.get("items"), list):
        for item in schema["items"]:
            _visit_json_schema_nodes(item, root, visit, seen)
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        nested = schema.get(key)
        if isinstance(nested, list):
            for item in nested:
                _visit_json_schema_nodes(item, root, visit, seen)
    if isinstance(schema.get("not"), dict):
        _visit_json_schema_nodes(schema["not"], root, visit, seen)


def _is_object_schema(schema: dict[str, Any]) -> bool:
    kind = schema.get("type")
    if kind == "object":
        return True
    return isinstance(kind, list) and "object" in kind


def _schema_allows_null(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type")
    if kind == "null":
        return True
    if isinstance(kind, list) and "null" in kind:
        return True
    for key in ("anyOf", "oneOf"):
        variants = schema.get(key)
        if isinstance(variants, list):
            for item in variants:
                if isinstance(item, dict) and item.get("type") == "null":
                    return True
    return False


def _make_schema_nullable(schema: dict[str, Any]) -> dict[str, Any]:
    if _schema_allows_null(schema):
        return schema
    return {"anyOf": [schema, {"type": "null"}]}


def _normalize_openai_strict_tool_schema(schema: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(schema)

    def visit(node: Any) -> Any:
        if isinstance(node, list):
            return [visit(item) for item in node]
        if not isinstance(node, dict):
            return node

        updated = {key: visit(value) for key, value in node.items()}

        properties = updated.get("properties")
        if isinstance(properties, dict):
            required = updated.get("required")
            required_names = set(required) if isinstance(required, list) else set()
            normalized_properties: dict[str, Any] = {}
            for name, property_schema in properties.items():
                if name not in required_names and isinstance(property_schema, dict):
                    normalized_properties[name] = _make_schema_nullable(property_schema)
                else:
                    normalized_properties[name] = property_schema
            updated["properties"] = normalized_properties
            updated["required"] = list(normalized_properties.keys())

        if _is_object_schema(updated):
            updated["additionalProperties"] = False

        return updated

    return visit(normalized)


def _validate_openai_strict_tool_schema(tool_name: str, schema: dict[str, Any]) -> None:
    errors: list[str] = []

    def visit(node: dict[str, Any]) -> None:
        if not _is_object_schema(node):
            return
        if node.get("additionalProperties") is not False:
            errors.append('set "additionalProperties": false on every object')
        properties = node.get("properties")
        if isinstance(properties, dict) and properties:
            required = node.get("required")
            required_names = set(required) if isinstance(required, list) else set()
            missing = sorted(name for name in properties if name not in required_names)
            if missing:
                errors.append(f'mark every property as required (missing: {", ".join(missing)})')

    _visit_json_schema_nodes(schema, schema, visit, set())
    if not errors:
        return
    unique_errors: list[str] = []
    for error in errors:
        if error not in unique_errors:
            unique_errors.append(error)
    details = "; ".join(unique_errors)
    raise ValidationError(
        f'OpenAI tool "{tool_name}" uses a schema that is incompatible with strict mode: {details}. '
        'Use a closed object schema, for example a Pydantic BaseModel with extra="forbid", '
        "instead of an open-ended mapping like dict[str, str]."
    )


def _map_tool_choice(
    tool_choice: str | ToolChoiceName | None,
    *,
    provider_name: str,
) -> str | dict[str, Any] | None:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return tool_choice
    if provider_name == "qwen":
        return {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "function", "name": tool_choice.tool_name}],
        }
    return {
        "type": "function",
        "name": tool_choice.tool_name,
    }


def _map_structured_output(input: ModelGenerateInput) -> dict[str, Any] | None:
    if input.structured_output is None or input.structured_output.mode != "native":
        return None
    return {
        "format": {
            "type": "json_schema",
            "name": input.structured_output.name or "response",
            "strict": True,
            "schema": create_schema_adapter(input.structured_output.schema).json_schema(),
        }
    }


def _map_reasoning(input: ModelGenerateInput, provider_name: str) -> dict[str, Any] | None:
    if input.reasoning is None:
        return None
    if input.reasoning.budget_tokens is not None:
        if provider_name == "vllm":
            return {"effort": input.reasoning.effort} if input.reasoning.effort is not None else None
        raise UnsupportedFeatureError(f'Provider "{provider_name}" does not support "reasoning.budgetTokens".')
    return {"effort": input.reasoning.effort}


def _qwen_reasoning_options(model_id: str, input: ModelGenerateInput) -> dict[str, Any]:
    if input.reasoning is None:
        if model_id.strip().lower() in {"qwen3.8-omni-flash", "qwen3.8-max", "qwen3.8-max-0902", "qwen3.8-max-2026-09-02"} and (
            input.tool_choice == "required" or isinstance(input.tool_choice, ToolChoiceName)
        ):
            # Qwen3.8-Max reasons at xhigh by default, while forced tool choice
            # requires non-thinking mode. Preserve the portable tool-choice
            # contract by disabling thinking when the caller did not select an
            # explicit reasoning mode.
            return {"reasoning": {"effort": "none"}}
        return {}
    if input.reasoning.budget_tokens is not None:
        raise UnsupportedFeatureError('Provider "qwen" does not support "reasoning.budgetTokens" through the Responses API.')
    if input.reasoning.effort is None:
        return {}
    return {"reasoning": {"effort": input.reasoning.effort}}


def _validate_qwen_responses_tools(
    model_id: str,
    input: ModelGenerateInput,
    mapped_tools: list[dict[str, Any]],
) -> None:
    tool_types = {str(tool.get("type") or "") for tool in mapped_tools}
    if is_qwen_omni(model_id) and tool_types - {"function", "web_search"}:
        raise UnsupportedFeatureError("Qwen Omni supports only function and web_search tools.")
    reasoning_effort = input.reasoning.effort if input.reasoning is not None else None
    thinking_enabled = reasoning_effort not in {None, "none"}

    if "web_extractor" in tool_types and "web_search" not in tool_types:
        raise ValidationError('Provider "qwen" requires the "web_search" tool when using "web_extractor".')
    thinking_tools = sorted(tool_types & {"code_interpreter", "web_extractor"})
    if thinking_tools and reasoning_effort == "none":
        raise ValidationError(
            f'Provider "qwen" does not support reasoning effort "none" when using '
            f'{", ".join(thinking_tools)}.'
        )
    if thinking_enabled and (input.tool_choice == "required" or isinstance(input.tool_choice, ToolChoiceName)):
        raise UnsupportedFeatureError(
            'Provider "qwen" does not support required or named tool choice while reasoning is enabled. '
            'Omit tool_choice or use "auto".'
        )


_AZURE_GPT6_PROFILES = frozenset({"gpt-6.2-astra", "gpt-6.2-sol", ASTRA_63})


def _gpt6_responses_options(input: ModelGenerateInput | GroundedModelGenerateInput, options: dict[str, Any]) -> dict[str, Any]:
    options = dict(options)
    if "reasoning_effort" in options:
        raise UnsupportedFeatureError("OpenAI Responses takes reasoning.effort.")
    include = options.get("include", [])
    if not isinstance(include, list) or not all(isinstance(item, str) for item in include):
        raise ValidationError("OpenAI Responses include must be a list of strings.")
    if options.get("store") is False:
        options["include"] = list(dict.fromkeys([*include, "reasoning.encrypted_content"]))
    if input.reasoning is not None:
        if input.reasoning.budget_tokens is not None:
            raise UnsupportedFeatureError("OpenAI GPT-6 does not support reasoning token budgets.")
        if input.reasoning.effort is not None:
            raw = options.get("reasoning", {})
            if not isinstance(raw, dict):
                raise ValidationError("OpenAI Responses reasoning must be an object.")
            options["reasoning"] = {**raw, "effort": input.reasoning.effort}
    return options


def _validate_azure_gpt6(body: dict[str, Any]) -> None:
    # Only apply to exact model IDs. Custom deployment names are opaque.
    if body.get("model") not in _AZURE_GPT6_PROFILES:
        validate_azure_early_gpt6(body)
        return
    for message in body.get("input") or []:
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            for part in message["content"]:
                if isinstance(part, dict) and part.get("type") in {"input_audio", "input_video", "input_video_reference", "input_file"}:
                    raise UnsupportedFeatureError("Azure GPT-6.2 and 6.3 accept only text and image inputs.")
    _validate_openai_response_body(body)


def _validate_openai_response_body(body: dict[str, Any]) -> None:
    model_id = str(body.get("model") or "").strip().lower()
    family = next((name for name in ("gpt-6-astra", "gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna")
                   if model_id == name or model_id.startswith(name + "-")), None)
    family = gpt6_base(model_id) or (GPT6_CYBER if model_id == GPT6_CYBER else family)
    reasoning = body.get("reasoning")
    if reasoning is None:
        reasoning = {}
    if family:
        if not isinstance(reasoning, dict):
            raise ValidationError("GPT-6 reasoning must be an object.")
        if family == ASTRA_63:
            validate_astra_options(body, reasoning)
        effort = reasoning.get("effort")
        allowed = {None, "low", "medium", "high", "xhigh", "max"}
        if family in {"gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra"}:
            allowed.add("none")
        if effort is not None and (not isinstance(effort, str) or effort not in allowed):
            raise UnsupportedFeatureError(f'{family} does not support reasoning effort {effort!r}.')
        unsupported: set[str] = set()
        if effort != "none":
            unsupported.update(key for key in ("temperature", "top_p", "top_logprobs", "logprobs") if body.get(key) is not None)
            if "message.output_text.logprobs" in (body.get("include") or []):
                unsupported.add("message.output_text.logprobs")
        if body.get("prompt_cache_retention") is not None:
            unsupported.add("prompt_cache_retention; use prompt_cache_options.ttl")
        if unsupported:
            raise UnsupportedFeatureError(f'{family} does not support: ' + ", ".join(sorted(unsupported)))
    validate_gpt6_output_limit(body)
    multi_agent = body.get("multi_agent")
    if multi_agent is None:
        return
    if not isinstance(multi_agent, dict) or not isinstance(multi_agent.get("enabled", False), bool):
        raise ValidationError("multi_agent must be an object with a boolean enabled field.")
    if not multi_agent.get("enabled"):
        return
    if not (gpt6_kind(model_id) in ("general", "domain") or family == "gpt-6.1-sol" or model_id.startswith("gpt-5.6")):
        raise UnsupportedFeatureError("OpenAI Multi-agent requires a supported GPT-6, GPT-6.1 Sol, or GPT-5.6 model.")
    concurrency = multi_agent.get("max_concurrent_subagents")
    if concurrency is not None and (isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1):
        raise ValidationError("multi_agent.max_concurrent_subagents must be a positive integer.")
    if isinstance(reasoning, dict) and reasoning.get("summary") is not None:
        raise UnsupportedFeatureError("OpenAI Multi-agent does not support reasoning.summary.")
    if body.get("max_tool_calls") is not None:
        raise UnsupportedFeatureError("OpenAI Multi-agent does not support max_tool_calls.")


def _responses_body(model_id: str, provider_name: str, input: ModelGenerateInput, *, stream: bool) -> dict[str, Any]:
    if provider_name == "qwen" and is_qwen_omni(model_id):
        validate_omni_input(input)
    provider_options = deepcopy(input.provider_options or {})
    provider_tools = provider_options.pop("tools", None)
    if provider_tools is not None and not isinstance(provider_tools, list):
        raise ValidationError('The OpenAI-compatible "provider_options.tools" field must be a list.')
    merged_tools = []
    mapped_tools = _map_tools(input.tools, provider_name=provider_name) or []
    if mapped_tools:
        merged_tools.extend(mapped_tools)
    if provider_tools:
        merged_tools.extend(deepcopy(provider_tools))
    if provider_name == "qwen":
        _validate_qwen_responses_tools(model_id, input, merged_tools)
    if provider_name == "qwen" and input.tool_choice == "required" and len(merged_tools) != 1:
        raise UnsupportedFeatureError('Provider "qwen" only supports `tool_choice="required"` when exactly one tool is available.')
    tool_choice = _map_tool_choice(input.tool_choice, provider_name=provider_name)
    parallel_tool_calls = None if provider_name == "qwen" else True if merged_tools else None
    if provider_name == "ollama":
        # Ollama ignores tool_choice and parallel_tool_calls.
        parallel_tool_calls = None
        if tool_choice == "none":
            merged_tools = []
        elif tool_choice not in (None, "auto"):
            raise UnsupportedFeatureError('Provider "ollama" does not support required or named tool_choice.')
        tool_choice = None
    developer = uses_developer_instructions(provider_name, model_id, provider_options)
    if developer:
        responses_input = with_developer_instructions(
            input.messages, lambda messages: _to_responses_input(messages, provider_name, model_id),
        )
    elif provider_name == "qwen":
        responses_input = _to_qwen_responses_input(input.messages, model_id)
    else:
        responses_input = _to_responses_input(input.messages, provider_name, model_id)
    body = {
        "model": model_id,
        "instructions": None if developer else _system_instructions(input.messages),
        "input": responses_input,
        "tools": merged_tools or None,
        "tool_choice": tool_choice,
        "text": _map_structured_output(input),
        "temperature": input.temperature,
        "max_output_tokens": input.max_tokens,
        "reasoning": None if provider_name == "qwen" else _map_reasoning(input, provider_name),
        "parallel_tool_calls": parallel_tool_calls,
        "thinking_token_budget": input.reasoning.budget_tokens if provider_name == "vllm" and input.reasoning else None,
        **provider_options,
        **(_qwen_reasoning_options(model_id, input) if provider_name == "qwen" else {}),
        "stream": True if stream else None,
    }
    if provider_name == "openai":
        _validate_openai_response_body(body)
    if provider_name == "azure-openai" and model_id in _AZURE_GPT6_PROFILES:
        if body.get("model") != model_id:
            raise ValidationError("Azure deployment is selected by the model.")
        _validate_azure_gpt6(body)
    if provider_name == "azure-openai" and model_id in AZURE_EARLY_GPT6:
        body = drop_none(body)
        validate_azure_early_gpt6(body)
        body = with_encrypted_reasoning(body)
    if provider_name == "azure-openai" and model_id.startswith("gpt-6-astra"):
        unsupported = {key for key in ("temperature", "top_p", "top_logprobs", "prompt_cache_retention") if body.get(key) is not None}
        if "message.output_text.logprobs" in (body.get("include") or []):
            unsupported.add("message.output_text.logprobs")
        if unsupported:
            raise UnsupportedFeatureError("GPT-6 Astra does not support: " + ", ".join(sorted(unsupported)))
        reasoning = body.get("reasoning") or {}
        if isinstance(reasoning, dict) and reasoning.get("effort") not in {None, "low", "medium", "high", "xhigh", "max"}:
            raise UnsupportedFeatureError("GPT-6 Astra reasoning effort must be low, medium, high, xhigh, or max.")
    return drop_none(body)


def _extract_sources(value: Any) -> list[GroundingSource]:
    found: list[GroundingSource] = []

    def visit(node: Any) -> None:
        if not isinstance(node, dict):
            if isinstance(node, list):
                for item in node:
                    visit(item)
            return
        if isinstance(node.get("url"), str):
            found.append(
                GroundingSource(
                    url=node["url"],
                    title=node.get("title"),
                    snippet=node.get("snippet"),
                    provider_metadata=node,
                )
            )
        for child in node.values():
            visit(child)

    visit(value)
    deduped: list[GroundingSource] = []
    seen: set[str] = set()
    for item in found:
        if item.url in seen:
            continue
        seen.add(item.url)
        deduped.append(item)
    return deduped


def _normalize_binary(data: bytes | bytearray | memoryview) -> bytes:
    if isinstance(data, memoryview):
        return data.tobytes()
    return bytes(data)


def _normalize_openai_file(payload: dict[str, Any], *, provider: str) -> ProviderFile:
    return ProviderFile(
        provider=provider,
        id=str(payload.get("id") or ""),
        filename=payload.get("filename"),
        media_type=payload.get("mime_type"),
        size_bytes=payload.get("bytes"),
        status=payload.get("status"),
        url=payload.get("url"),
        created_at=payload.get("created_at"),
        metadata=dict(payload),
    )


def _normalize_openai_image(payload: dict[str, Any], *, provider: str, default_media_type: str | None = None) -> ProviderImage:
    media_type = payload.get("media_type") or _image_media_type_from_format(payload.get("output_format"), default=default_media_type or "image/png")
    return ProviderImage(
        provider=provider,
        b64_json=payload.get("b64_json"),
        url=payload.get("url"),
        revised_prompt=payload.get("revised_prompt"),
        media_type=media_type,
        metadata=dict(payload),
    )


def _normalize_openai_upload(payload: dict[str, Any], *, provider: str) -> ProviderUpload:
    file_payload = payload.get("file")
    return ProviderUpload(
        provider=provider,
        id=str(payload.get("id") or ""),
        filename=payload.get("filename"),
        purpose=payload.get("purpose"),
        bytes=payload.get("bytes"),
        status=payload.get("status"),
        mime_type=payload.get("mime_type"),
        created_at=payload.get("created_at"),
        expires_at=payload.get("expires_at"),
        completed_at=payload.get("completed_at"),
        cancelled_at=payload.get("cancelled_at"),
        file=_normalize_openai_file(dict(file_payload), provider=provider) if isinstance(file_payload, dict) else None,
        metadata=dict(payload),
    )


def _normalize_openai_upload_part(payload: dict[str, Any], *, provider: str) -> ProviderUploadPart:
    return ProviderUploadPart(
        provider=provider,
        id=str(payload.get("id") or ""),
        upload_id=payload.get("upload_id"),
        created_at=payload.get("created_at"),
        metadata=dict(payload),
    )


def _normalize_openai_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _normalize_openai_vector_store(payload: dict[str, Any]) -> FileSearchStore:
    return FileSearchStore(
        name=str(payload.get("id") or ""),
        display_name=payload.get("name"),
        create_time=_normalize_openai_timestamp(payload.get("created_at")),
        update_time=_normalize_openai_timestamp(payload.get("last_active_at")),
        metadata=dict(payload),
    )


def _normalize_openai_vector_store_attributes(custom_metadata: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if not custom_metadata:
        return None
    attributes: dict[str, Any] = {}
    for item in custom_metadata:
        if not isinstance(item, dict):
            continue
        if "key" in item:
            key = str(item.get("key") or "")
            if not key:
                continue
            if "value" in item:
                attributes[key] = deepcopy(item.get("value"))
                continue
            for value_key in ("string_value", "number_value", "boolean_value", "bool_value"):
                if value_key in item:
                    attributes[key] = deepcopy(item.get(value_key))
                    break
            continue
        for key, value in item.items():
            attributes[str(key)] = deepcopy(value)
    return attributes or None


def _openai_vector_store_file_name(store_id: str, file_id: str) -> str:
    return f"vector_stores/{store_id}/files/{file_id}"


def _openai_vector_store_file_batch_name(store_id: str, batch_id: str) -> str:
    return f"vector_stores/{store_id}/file_batches/{batch_id}"


def _parse_openai_vector_store_file_name(name: str) -> tuple[str, str]:
    parts = [part for part in name.split("/") if part]
    if len(parts) >= 4 and parts[0] == "vector_stores" and parts[2] == "files":
        return parts[1], parts[3]
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValidationError(
        'OpenAI vector store document names must look like "vector_stores/<store_id>/files/<file_id>" or "<store_id>/<file_id>".'
    )


def _parse_openai_vector_store_file_batch_name(name: str) -> tuple[str, str]:
    parts = [part for part in name.split("/") if part]
    if len(parts) >= 4 and parts[0] == "vector_stores" and parts[2] == "file_batches":
        return parts[1], parts[3]
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValidationError(
        'OpenAI vector store batch names must look like "vector_stores/<store_id>/file_batches/<batch_id>" or "<store_id>/<batch_id>".'
    )


def _normalize_openai_vector_store_file(payload: dict[str, Any], *, store_id: str | None = None) -> FileSearchDocument:
    resolved_store_id = store_id or str(payload.get("vector_store_id") or "")
    file_id = str(payload.get("id") or payload.get("file_id") or "")
    name = _openai_vector_store_file_name(resolved_store_id, file_id) if resolved_store_id and file_id else file_id
    size_bytes = payload.get("usage_bytes")
    try:
        parsed_size = int(size_bytes) if size_bytes is not None else None
    except (TypeError, ValueError):
        parsed_size = None
    attributes = payload.get("attributes")
    custom_metadata = [dict(attributes)] if isinstance(attributes, dict) and attributes else []
    return FileSearchDocument(
        name=name,
        display_name=payload.get("filename") or payload.get("display_name") or file_id or None,
        custom_metadata=custom_metadata,
        state=payload.get("status"),
        size_bytes=parsed_size,
        media_type=payload.get("mime_type"),
        create_time=_normalize_openai_timestamp(payload.get("created_at")),
        update_time=_normalize_openai_timestamp(payload.get("last_active_at")),
        metadata=dict(payload),
    )


def _normalize_openai_vector_store_operation(payload: dict[str, Any], *, store_id: str | None = None) -> FileSearchOperation:
    status = str(payload.get("status") or "").lower()
    file_name = None
    resolved_store_id = store_id or str(payload.get("vector_store_id") or "")
    file_id = str(payload.get("id") or payload.get("file_id") or "")
    if resolved_store_id and file_id:
        file_name = _openai_vector_store_file_name(resolved_store_id, file_id)
    return FileSearchOperation(
        name=file_name or str(payload.get("id") or ""),
        done=bool(payload.get("deleted")) or status in {"completed", "failed", "cancelled"},
        metadata=dict(payload),
        response=dict(payload),
        error=dict(payload.get("last_error") or {}) if isinstance(payload.get("last_error"), dict) else None,
        raw_response=payload,
    )


def _normalize_openai_vector_store_batch(payload: dict[str, Any], *, store_id: str | None = None) -> FileSearchBatch:
    resolved_store_id = store_id or str(payload.get("vector_store_id") or "")
    batch_id = str(payload.get("id") or "")
    name = _openai_vector_store_file_batch_name(resolved_store_id, batch_id) if resolved_store_id and batch_id else batch_id
    return FileSearchBatch(
        name=name,
        file_search_store_name=resolved_store_id or None,
        state=payload.get("status"),
        create_time=_normalize_openai_timestamp(payload.get("created_at")),
        metadata=dict(payload),
        raw_response=payload,
    )


@dataclass(slots=True)
class OpenAICompatibleFilesClient(FilesClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "
    default_purpose: str = "assistants"

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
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
        response = await self.fetch(
            f"{self.base_url}/files",
            headers=self._headers(json_content=False),
            body={
                "data": {"purpose": purpose or self.default_purpose, **({"metadata": json.dumps(metadata)} if metadata else {})},
                "files": {"file": (filename, _normalize_binary(data), media_type)},
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_file(await response.json(), provider=self.provider)

    async def list(self) -> list[ProviderFile]:
        response = await self.fetch(
            f"{self.base_url}/files",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return [_normalize_openai_file(dict(item), provider=self.provider) for item in payload.get("data") or []]

    async def get(self, file_id: str) -> ProviderFile:
        response = await self.fetch(
            f"{self.base_url}/files/{file_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_file(await response.json(), provider=self.provider)

    async def download(self, file_id: str) -> bytes:
        response = await self.fetch(
            f"{self.base_url}/files/{file_id}/content",
            method="GET",
            headers=self._headers(json_content=False),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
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
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return bool(payload.get("deleted"))


@dataclass(slots=True)
class OpenAICompatibleImagesClient(ImagesClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    def _validate_image_options(self, model: str | None, output_format: str | None, extra: dict[str, Any] | None) -> None:
        options = extra or {}
        if self.provider != "openai" or options.get("model", model) not in ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare"):
            return
        if options.get("complexity", "high") not in ("low", "medium", "high"):
            raise ValidationError("GPT-Image 2.6 complexity must be low, medium or high.")
        if options.get("output_format", output_format) == "svg" and (
            options.get("n", 1) != 1 or options.get("stream") or "partial_images" in options or "output_compression" in options
        ):
            raise UnsupportedFeatureError("SVG requires a single non-streaming image without compression or partial images.")

    async def generate(
        self,
        *,
        prompt: str,
        model: str | None = None,
        size: str | None = None,
        quality: str | None = None,
        background: str | None = None,
        output_format: str | None = None,
        moderation: str | None = None,
        user: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        self._validate_image_options(model, output_format, extra_body)
        response = await self.fetch(
            f"{self.base_url}/images/generations",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "prompt": prompt,
                    "model": model,
                    "size": size,
                    "quality": quality,
                    "background": background,
                    "output_format": output_format,
                    "moderation": moderation,
                    "user": user,
                    **deepcopy(extra_body or {}),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return ImagesResult(
            images=[
                _normalize_openai_image(dict(item), provider=self.provider, default_media_type=_image_media_type_from_format((extra_body or {}).get("output_format", output_format)))
                for item in payload.get("data") or []
                if isinstance(item, dict)
            ],
            created_at=payload.get("created"),
            raw_response=payload,
        )

    async def edit(
        self,
        *,
        prompt: str,
        image: bytes | bytearray | memoryview | list[bytes | bytearray | memoryview],
        image_filenames: str | list[str] | None = None,
        image_media_type: str | list[str] | None = None,
        model: str | None = None,
        mask: bytes | bytearray | memoryview | None = None,
        mask_filename: str | None = None,
        mask_media_type: str | None = None,
        size: str | None = None,
        quality: str | None = None,
        background: str | None = None,
        output_format: str | None = None,
        moderation: str | None = None,
        user: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        self._validate_image_options(model, output_format, extra_body)
        images = image if isinstance(image, list) else [image]
        filenames = image_filenames if isinstance(image_filenames, list) else [image_filenames] * len(images)
        media_types = image_media_type if isinstance(image_media_type, list) else [image_media_type] * len(images)
        files_payload: list[tuple[str, tuple[str, bytes, str]]] = []
        for index, image_item in enumerate(images):
            files_payload.append(
                (
                    "image[]",
                    (
                        filenames[index] or f"image-{index + 1}.png",
                        _normalize_binary(image_item),
                        media_types[index] or "image/png",
                    ),
                )
            )
        if mask is not None:
            files_payload.append(
                (
                    "mask",
                    (
                        mask_filename or "mask.png",
                        _normalize_binary(mask),
                        mask_media_type or "image/png",
                    ),
                )
            )
        if isinstance((extra_body or {}).get("markup"), (bytes, bytearray, memoryview)):
            if mask is not None:
                raise ValidationError("Image edits cannot combine markup with mask.")
            extra_body = dict(extra_body or {})
            files_payload.append(("markup", ("markup.png", _normalize_binary(extra_body.pop("markup")), "image/png")))
        response = await self.fetch(
            f"{self.base_url}/images/edits",
            headers=self._headers(json_content=False),
            body={
                "data": drop_none(
                    {
                        "prompt": prompt,
                        "model": model,
                        "size": size,
                        "quality": quality,
                        "background": background,
                        "output_format": output_format,
                        "moderation": moderation,
                        "user": user,
                        **deepcopy(extra_body or {}),
                    }
                ),
                "files": files_payload,
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return ImagesResult(
            images=[
                _normalize_openai_image(dict(item), provider=self.provider, default_media_type=_image_media_type_from_format((extra_body or {}).get("output_format", output_format)))
                for item in payload.get("data") or []
                if isinstance(item, dict)
            ],
            created_at=payload.get("created"),
            raw_response=payload,
        )

    async def variation(
        self,
        *,
        image: bytes | bytearray | memoryview,
        image_filename: str | None = None,
        image_media_type: str | None = None,
        model: str | None = None,
        size: str | None = None,
        quality: str | None = None,
        background: str | None = None,
        output_format: str | None = None,
        user: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ImagesResult:
        response = await self.fetch(
            f"{self.base_url}/images/variations",
            headers=self._headers(json_content=False),
            body={
                "data": drop_none(
                    {
                        "model": model,
                        "size": size,
                        "quality": quality,
                        "background": background,
                        "output_format": output_format,
                        "user": user,
                        **deepcopy(extra_body or {}),
                    }
                ),
                "files": {
                    "image": (
                        image_filename or "image.png",
                        _normalize_binary(image),
                        image_media_type or "image/png",
                    )
                },
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return ImagesResult(
            images=[
                _normalize_openai_image(dict(item), provider=self.provider, default_media_type=_image_media_type_from_format((extra_body or {}).get("output_format", output_format)))
                for item in payload.get("data") or []
                if isinstance(item, dict)
            ],
            created_at=payload.get("created"),
            raw_response=payload,
        )


@dataclass(slots=True)
class OpenAICompatibleUploadsClient(UploadsClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    async def create(
        self,
        *,
        filename: str,
        bytes: int,
        mime_type: str,
        purpose: str,
        expires_after: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderUpload:
        response = await self.fetch(
            f"{self.base_url}/uploads",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "filename": filename,
                    "bytes": bytes,
                    "mime_type": mime_type,
                    "purpose": purpose,
                    "expires_after": deepcopy(expires_after),
                    "metadata": deepcopy(metadata),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_upload(await response.json(), provider=self.provider)

    async def add_part(
        self,
        *,
        upload_id: str,
        data: bytes | bytearray | memoryview,
        filename: str | None = None,
        media_type: str | None = None,
    ) -> ProviderUploadPart:
        response = await self.fetch(
            f"{self.base_url}/uploads/{upload_id}/parts",
            headers=self._headers(json_content=False),
            body={
                "data": None,
                "files": {
                    "data": (
                        filename or "part.bin",
                        _normalize_binary(data),
                        media_type or "application/octet-stream",
                    )
                },
            },
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_upload_part(await response.json(), provider=self.provider)

    async def complete(
        self,
        upload_id: str,
        *,
        part_ids: list[str],
        md5: str | None = None,
    ) -> ProviderUpload:
        response = await self.fetch(
            f"{self.base_url}/uploads/{upload_id}/complete",
            headers=self._headers(),
            json_body=drop_none({"part_ids": list(part_ids), "md5": md5}),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_upload(await response.json(), provider=self.provider)

    async def cancel(self, upload_id: str) -> ProviderUpload:
        response = await self.fetch(
            f"{self.base_url}/uploads/{upload_id}/cancel",
            headers=self._headers(),
            json_body={},
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_upload(await response.json(), provider=self.provider)

    async def upload_bytes(
        self,
        *,
        data: bytes | bytearray | memoryview,
        filename: str,
        mime_type: str,
        purpose: str,
        part_size_bytes: int = 64 * 1024 * 1024,
        expires_after: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        md5: str | None = None,
    ) -> ProviderFile:
        raw = _normalize_binary(data)
        if part_size_bytes <= 0:
            raise ValidationError('"part_size_bytes" must be greater than zero.')
        upload = await self.create(
            filename=filename,
            bytes=len(raw),
            mime_type=mime_type,
            purpose=purpose,
            expires_after=deepcopy(expires_after),
            metadata=deepcopy(metadata),
        )
        part_ids: list[str] = []
        for index in range(0, len(raw), part_size_bytes):
            part = await self.add_part(
                upload_id=upload.id,
                data=raw[index:index + part_size_bytes],
                filename=f"{filename}.part-{len(part_ids) + 1}",
                media_type="application/octet-stream",
            )
            part_ids.append(part.id)
        completed = await self.complete(upload.id, part_ids=part_ids, md5=md5)
        if completed.file is None:
            raise ValidationError('OpenAI upload completed without returning a created file object.')
        return completed.file


@dataclass(slots=True)
class OpenAICompatibleModerationsClient(ModerationsClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        return {self.auth_header: value, "content-type": "application/json"}

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/moderations",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()


@dataclass(slots=True)
class OpenAICompatibleBatchesClient(BatchesClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        return {self.auth_header: value, "content-type": "application/json"}

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/batches",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve(self, batch_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/batches/{batch_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, "/batches", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def cancel(self, batch_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/batches/{batch_id}/cancel",
                headers=self._headers(),
                json_body={},
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()


@dataclass(slots=True)
class OpenAICompatibleContainersClient(ContainersClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve(self, container_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def delete(self, container_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, "/containers", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def create_file(
        self,
        *,
        container_id: str,
        data: bytes | bytearray | memoryview,
        filename: str,
        media_type: str = "application/octet-stream",
        options: RetryOptions | None = None,
    ) -> ProviderFile:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}/files",
                headers=self._headers(json_content=False),
                body={"data": None, "files": {"file": (filename, _normalize_binary(data), media_type)}},
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_file(await response.json(), provider=self.provider)

    async def list_files(
        self,
        container_id: str,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> builtins.list[ProviderFile]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, f"/containers/{container_id}/files", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return [_normalize_openai_file(dict(item), provider=self.provider) for item in payload.get("data") or []]

    async def retrieve_file(
        self,
        container_id: str,
        file_id: str,
        options: RetryOptions | None = None,
    ) -> ProviderFile:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}/files/{file_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_file(await response.json(), provider=self.provider)

    async def delete_file(
        self,
        container_id: str,
        file_id: str,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}/files/{file_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_file_content(
        self,
        container_id: str,
        file_id: str,
        options: RetryOptions | None = None,
    ) -> bytes:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/containers/{container_id}/files/{file_id}/content",
                method="GET",
                headers=self._headers(json_content=False),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()


@dataclass(slots=True)
class OpenAICompatibleSkillsClient(SkillsClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve(self, skill_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_content(self, skill_id: str, options: RetryOptions | None = None) -> bytes:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/content",
                method="GET",
                headers=self._headers(json_content=False),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()

    async def update(self, skill_id: str, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def delete(self, skill_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, "/skills", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def create_version(self, skill_id: str, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/versions",
                headers=self._headers(),
                json_body=deepcopy(body),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_version(
        self,
        skill_id: str,
        version_id: str,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/versions/{version_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_version_content(
        self,
        skill_id: str,
        version_id: str,
        options: RetryOptions | None = None,
    ) -> bytes:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/versions/{version_id}/content",
                method="GET",
                headers=self._headers(json_content=False),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()

    async def delete_version(
        self,
        skill_id: str,
        version_id: str,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/skills/{skill_id}/versions/{version_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list_versions(
        self,
        skill_id: str,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, f"/skills/{skill_id}/versions", {"after": after, "limit": limit}),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()


@dataclass(slots=True)
class OpenAICompatibleFileSearchStoresClient(FileSearchStoresClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "
    default_purpose: str = "assistants"

    def _headers(self) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        return {
            self.auth_header: value,
            "content-type": "application/json",
        }

    def _files_client(self) -> OpenAICompatibleFilesClient:
        return OpenAICompatibleFilesClient(
            provider=self.provider,
            api_key=self.api_key,
            base_url=self.base_url,
            fetch=self.fetch,
            auth_header=self.auth_header,
            auth_prefix=self.auth_prefix,
            default_purpose=self.default_purpose,
        )

    async def create(
        self,
        *,
        display_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FileSearchStore:
        response = await self.fetch(
            f"{self.base_url}/vector_stores",
            headers=self._headers(),
            json_body=drop_none({"name": display_name, "metadata": deepcopy(metadata)}),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store(await response.json())

    async def list(
        self,
        *,
        page_size: int | None = None,
        page_token: str | None = None,
    ) -> FileSearchStoreListResult:
        response = await self.fetch(
            _request_url(self.base_url, "/vector_stores", {"limit": page_size, "after": page_token}),
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return FileSearchStoreListResult(
            stores=[_normalize_openai_vector_store(dict(item)) for item in payload.get("data") or []],
            next_page_token=(payload.get("last_id") or payload.get("next_page")) if payload.get("has_more") else None,
            raw_response=payload,
        )

    async def get(self, name: str) -> FileSearchStore:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{name}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store(await response.json())

    async def update(
        self,
        name: str,
        *,
        display_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        expires_after: dict[str, Any] | None = None,
    ) -> FileSearchStore:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{name}",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "name": display_name,
                    "metadata": deepcopy(metadata),
                    "expires_after": deepcopy(expires_after),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store(await response.json())

    async def delete(self, name: str, *, force: bool = False) -> bool:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{name}",
            method="DELETE",
            headers=self._headers(),
            json_body=({"force": True} if force else None),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return bool(payload.get("deleted"))

    async def upload(
        self,
        *,
        file_search_store_name: str,
        data: bytes | bytearray | memoryview,
        filename: str,
        media_type: str | None = None,
        display_name: str | None = None,
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchOperation:
        uploaded = await self._files_client().upload(
            data=_normalize_binary(data),
            filename=filename,
            media_type=media_type or "application/octet-stream",
            purpose=self.default_purpose,
        )
        return await self.import_file(
            file_search_store_name=file_search_store_name,
            file_name=uploaded.id,
            custom_metadata=custom_metadata,
            chunking_config=deepcopy(chunking_config),
        )

    async def import_file(
        self,
        *,
        file_search_store_name: str,
        file_name: str,
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchOperation:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{file_search_store_name}/files",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "file_id": file_name,
                    "attributes": _normalize_openai_vector_store_attributes(custom_metadata),
                    "chunking_strategy": deepcopy(chunking_config),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_operation(await response.json(), store_id=file_search_store_name)

    async def list_documents(
        self,
        *,
        file_search_store_name: str,
        page_size: int | None = None,
        page_token: str | None = None,
    ) -> FileSearchDocumentListResult:
        response = await self.fetch(
            _request_url(
                self.base_url,
                f"/vector_stores/{file_search_store_name}/files",
                {"limit": page_size, "after": page_token},
            ),
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return FileSearchDocumentListResult(
            documents=[
                _normalize_openai_vector_store_file(dict(item), store_id=file_search_store_name)
                for item in payload.get("data") or []
            ],
            next_page_token=(payload.get("last_id") or payload.get("next_page")) if payload.get("has_more") else None,
            raw_response=payload,
        )

    async def get_document(self, name: str) -> FileSearchDocument:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_file(await response.json(), store_id=store_id)

    async def download_document(self, name: str) -> bytes:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}/content",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.read()

    async def delete_document(self, name: str) -> bool:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}",
            method="DELETE",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return bool(payload.get("deleted"))

    async def update_document(
        self,
        name: str,
        *,
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchDocument:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "attributes": _normalize_openai_vector_store_attributes(custom_metadata),
                    "chunking_strategy": deepcopy(chunking_config),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_file(await response.json(), store_id=store_id)

    async def search(
        self,
        *,
        file_search_store_name: str,
        query: str | builtins.list[str],
        filters: dict[str, Any] | None = None,
        max_num_results: int | None = None,
        ranking_options: dict[str, Any] | None = None,
        rewrite_query: bool | None = None,
    ) -> FileSearchSearchResult:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{file_search_store_name}/search",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "query": deepcopy(query),
                    "filters": deepcopy(filters),
                    "max_num_results": max_num_results,
                    "ranking_options": deepcopy(ranking_options),
                    "rewrite_query": rewrite_query,
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return FileSearchSearchResult(results=list(payload.get("data") or []), raw_response=payload)

    async def create_batch(
        self,
        *,
        file_search_store_name: str,
        file_names: builtins.list[str],
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchBatch:
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{file_search_store_name}/file_batches",
            headers=self._headers(),
            json_body=drop_none(
                {
                    "file_ids": list(file_names),
                    "attributes": _normalize_openai_vector_store_attributes(custom_metadata),
                    "chunking_strategy": deepcopy(chunking_config),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_batch(await response.json(), store_id=file_search_store_name)

    async def get_batch(self, name: str) -> FileSearchBatch:
        store_id, batch_id = _parse_openai_vector_store_file_batch_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/file_batches/{batch_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_batch(await response.json(), store_id=store_id)

    async def cancel_batch(self, name: str) -> FileSearchBatch:
        store_id, batch_id = _parse_openai_vector_store_file_batch_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/file_batches/{batch_id}/cancel",
            headers=self._headers(),
            json_body={},
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_batch(await response.json(), store_id=store_id)

    async def list_batch_documents(
        self,
        *,
        name: str,
        page_size: int | None = None,
        page_token: str | None = None,
        state_filter: str | None = None,
    ) -> FileSearchDocumentListResult:
        store_id, batch_id = _parse_openai_vector_store_file_batch_name(name)
        response = await self.fetch(
            _request_url(
                self.base_url,
                f"/vector_stores/{store_id}/file_batches/{batch_id}/files",
                {"limit": page_size, "after": page_token, "filter": state_filter},
            ),
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return FileSearchDocumentListResult(
            documents=[_normalize_openai_vector_store_file(dict(item), store_id=store_id) for item in payload.get("data") or []],
            next_page_token=(payload.get("last_id") or payload.get("next_page")) if payload.get("has_more") else None,
            raw_response=payload,
        )

    async def wait_batch(
        self,
        name: str,
        *,
        poll_interval_ms: int = 500,
        timeout_ms: int | None = None,
    ) -> FileSearchBatch:
        deadline = None if timeout_ms is None else time.monotonic() + max(0, timeout_ms) / 1000
        while True:
            batch = await self.get_batch(name)
            state = str(batch.state or "").lower()
            if state in {"completed", "failed", "cancelled"}:
                return batch
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'OpenAI vector store batch "{name}" did not finish before timeout.')
                await asyncio.sleep(min(max(poll_interval_ms, 0) / 1000, remaining))
            else:
                await asyncio.sleep(max(poll_interval_ms, 0) / 1000)

    async def get_operation(self, name: str) -> FileSearchOperation:
        store_id, file_id = _parse_openai_vector_store_file_name(name)
        response = await self.fetch(
            f"{self.base_url}/vector_stores/{store_id}/files/{file_id}",
            method="GET",
            headers=self._headers(),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return _normalize_openai_vector_store_operation(await response.json(), store_id=store_id)

    async def wait_operation(
        self,
        name: str,
        *,
        poll_interval_ms: int = 500,
        timeout_ms: int | None = None,
    ) -> FileSearchOperation:
        deadline = None if timeout_ms is None else time.monotonic() + max(0, timeout_ms) / 1000
        while True:
            operation = await self.get_operation(name)
            if operation.done:
                return operation
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'OpenAI vector store operation "{name}" did not finish before timeout.')
                await asyncio.sleep(min(max(poll_interval_ms, 0) / 1000, remaining))
            else:
                await asyncio.sleep(max(poll_interval_ms, 0) / 1000)


def _audio_payload(audio: AudioInput) -> dict[str, Any]:
    data = audio.data
    if isinstance(data, str):
        encoded = data
    elif isinstance(data, memoryview):
        encoded = base64.b64encode(data.tobytes()).decode("ascii")
    else:
        encoded = base64.b64encode(bytes(data)).decode("ascii")
    return {
        "data": {
            "model": None,
            "prompt": None,
            "language": None,
        },
        "files": {
            "file": (audio.filename or "audio", base64.b64decode(encoded), audio.media_type),
        },
    }


def _openai_realtime_url(base_url: str, model_id: str, provider_options: dict[str, Any] | None = None) -> str:
    override = (provider_options or {}).get("realtime_url")
    if isinstance(override, str) and override:
        return override
    parsed = urlparse(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/")
    query = dict((provider_options or {}).get("realtime_query") or {})
    query.setdefault("model", model_id)
    return urlunparse((scheme, parsed.netloc, f"{path}/realtime", "", urlencode(query), ""))


def _openai_realtime_headers(
    api_key: str,
    *,
    auth_header: str,
    auth_prefix: str,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    value = api_key if not auth_prefix else f"{auth_prefix}{api_key}"
    headers = {auth_header: value}
    headers.update(dict(extra_headers or {}))
    return headers


def _openai_realtime_tools(config: RealtimeSessionConfig) -> list[dict[str, Any]] | None:
    if not config.tools:
        return None
    tools = []
    for tool in config.tools.values():
        if not is_callable_tool_definition(tool):
            raise UnsupportedFeatureError("Normalized realtime tools must be callable function definitions.")
        # Realtime has its own declaration schema, without Responses' strict,
        # output_schema, allowed_callers or defer_loading fields.
        tools.append({
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": create_schema_adapter(tool.schema).json_schema(),
        })
    return tools


def _openai_realtime_provider_options(provider_options: dict[str, Any] | None) -> dict[str, Any]:
    if not provider_options:
        return {}
    return {
        key: value
        for key, value in provider_options.items()
        if key not in {"headers", "realtime_url", "realtime_query", "expires_after"}
    }


def _openai_realtime_audio_format(media_type: str | None, sample_rate_hz: int | None) -> dict[str, Any] | None:
    if media_type is None and sample_rate_hz is None:
        return None
    return drop_none({"type": media_type, "rate": sample_rate_hz})


def _openai_realtime_session_config(config: RealtimeSessionConfig, *, model_id: str | None = None) -> dict[str, Any]:
    audio = drop_none(
        {
            "input": drop_none(
                {
                    "format": _openai_realtime_audio_format(config.input_audio_media_type, config.input_sample_rate_hz),
                    "turn_detection": config.turn_detection,
                }
            ),
            "output": drop_none(
                {
                    "format": _openai_realtime_audio_format(config.output_audio_media_type, config.output_sample_rate_hz),
                    "voice": config.voice,
                }
            ),
        }
    )
    session: dict[str, Any] = {
        "type": "realtime",
        "model": model_id,
        "instructions": config.instructions,
        "output_modalities": ["audio"] if config.output_audio_media_type or config.voice else ["text"],
        "tools": _openai_realtime_tools(config),
        "tool_choice": _map_tool_choice(config.tool_choice, provider_name="openai") if config.tool_choice is not None else None,
        "audio": audio or None,
        **_openai_realtime_provider_options(config.provider_options),
    }
    payload = drop_none(session)
    if config.turn_detection == {"type": "none"}:
        payload.setdefault("audio", {}).setdefault("input", {})["turn_detection"] = None
    return payload


def _openai_realtime_session_payload(config: RealtimeSessionConfig) -> dict[str, Any]:
    return {"type": "session.update", "session": _openai_realtime_session_config(config)}


def _openai_realtime_build_audio(frame: AudioFrame, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    payloads = [{"type": "input_audio_buffer.append", "audio": encode_audio_frame(frame)}]
    if frame.is_final:
        payloads.append({"type": "input_audio_buffer.commit"})
        if config.auto_response:
            payloads.append({"type": "response.create"})
    return payloads


def _openai_realtime_build_text(text: str, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    payloads = [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        }
    ]
    if config.auto_response:
        payloads.append({"type": "response.create"})
    return payloads


def _openai_realtime_build_tool_result(result: ToolExecutionResult, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    payloads = [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": result.tool_call_id,
                "output": json.dumps(tool_result_payload(result)),
            },
        }
    ]
    if config.auto_response:
        payloads.append({"type": "response.create"})
    return payloads


def _openai_realtime_build_update(config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    return [_openai_realtime_session_payload(config)]


def _openai_realtime_parse_event(payload: dict[str, Any]) -> list[Any]:
    event_type = str(payload.get("type") or "")
    if event_type in {"response.text.delta", "response.output_text.delta"}:
        return [
            RealtimeTextDeltaEvent(
                text_delta=str(payload.get("delta") or ""),
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type in {"response.audio.delta", "response.output_audio.delta"}:
        delta = payload.get("delta")
        audio = base64.b64decode(delta) if isinstance(delta, str) and delta else b""
        return [
            RealtimeAudioOutputEvent(
                audio=audio,
                media_type=str(payload.get("media_type") or "audio/pcm"),
                sample_rate_hz=payload.get("sample_rate_hz"),
                channels=payload.get("channels"),
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type in {"conversation.item.input_audio_transcription.completed", "input_audio_buffer.transcription.completed"}:
        return [
            RealtimeTranscriptEvent(
                text=str(payload.get("transcript") or ""),
                role="user",
                is_final=True,
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type == "transcription.delta":
        return [
            RealtimeTranscriptEvent(
                text=str(payload.get("delta") or payload.get("text") or ""),
                role="user",
                is_final=False,
                provider_metadata=payload,
            )
        ]
    if event_type == "transcription.done":
        return [
            RealtimeTranscriptEvent(
                text=str(payload.get("text") or payload.get("transcript") or ""),
                role="user",
                is_final=True,
                provider_metadata=payload,
            )
        ]
    if event_type in {
        "response.audio_transcript.delta",
        "response.audio_transcription.delta",
        "response.output_audio_transcript.delta",
    }:
        return [
            RealtimeTranscriptEvent(
                text=str(payload.get("delta") or ""),
                role="assistant",
                is_final=False,
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type in {
        "response.audio_transcript.done",
        "response.audio_transcription.done",
        "response.output_audio_transcript.done",
        "response.output_text.done",
    }:
        text = payload.get("transcript")
        if text is None:
            text = payload.get("text")
        return [
            RealtimeTranscriptEvent(
                text=str(text or ""),
                role="assistant",
                is_final=True,
                item_id=payload.get("item_id"),
                response_id=payload.get("response_id"),
                provider_metadata=payload,
            )
        ]
    if event_type in {"response.output_item.done", "response.function_call_arguments.done"}:
        item = dict(payload.get("item") or {})
        if not item and payload.get("name"):
            item = payload
        if item.get("type") == "function_call" or item.get("name"):
            arguments = item.get("arguments") or "{}"
            return [
                RealtimeToolCallEvent(
                    tool_call=ToolCall(
                        id=item.get("call_id") or item.get("id", ""),
                        name=item.get("name", ""),
                        input=json.loads(arguments),
                    )
                )
            ]
    if event_type == "error":
        return [RealtimeErrorEvent(message="Realtime provider reported an error.")]
    if event_type in {"response.done", "response.completed", "response.incomplete", "response.failed"}:
        response = dict(payload.get("response") or {})
        if event_type in {"response.incomplete", "response.failed"} or response.get("status") in {
            "failed", "cancelled", "incomplete",
        }:
            return [RealtimeErrorEvent(message="Realtime response did not complete successfully.")]
        tool_only = any(
            isinstance(item, dict) and item.get("type") == "function_call"
            for item in response.get("output") or []
        )
        return [RealtimeResponseCompletedEvent(
            reason="tool-calls" if tool_only else event_type, provider_metadata=payload,
        )]
    if event_type == "session.closed":
        return [RealtimeSessionEndedEvent(reason=event_type, provider_metadata=payload)]
    return []


@dataclass(slots=True)
class _BaseOpenAICompatible:
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    auth_header: str = "authorization"
    auth_prefix: str = "Bearer "

    def _headers(self, *, json_content: bool = True) -> dict[str, str]:
        value = self.api_key if not self.auth_prefix else f"{self.auth_prefix}{self.api_key}"
        headers = {self.auth_header: value}
        if json_content:
            headers["content-type"] = "application/json"
        return headers

    def _responses_headers(self, body: dict[str, Any]) -> dict[str, str]:
        headers = self._headers()
        multi_agent = body.get("multi_agent")
        if self.provider == "openai" and isinstance(multi_agent, dict) and multi_agent.get("enabled") is True:
            headers["OpenAI-Beta"] = "responses_multi_agent=v1"
        return headers


@dataclass(slots=True)
class OpenAICompatibleLanguageModel(_BaseOpenAICompatible, LanguageModel):
    _require_terminal_event = False

    capabilities: ModelCapabilities = field(default_factory=lambda: OPENAI_COMPAT_CAPABILITIES)

    def _response_items(self) -> ResponsesStreamItems | None:
        if self.provider == "qwen" and is_qwen4(self.model_id):
            return ResponsesStreamItems("Qwen4")
        if ((self.provider == "openai" and is_gpt6_family(self.model_id))
                or (self.provider == "azure-openai" and self.model_id in _AZURE_GPT6_PROFILES)):
            return ResponsesStreamItems(self.model_id)
        return None

    def _replay_payload(self, request: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
        # A stateless Qwen response can have an ID, but it cannot replace local history.
        if self.provider == "qwen" and is_qwen4(self.model_id) and (
            request.get("store") is False or response.get("store") is False
        ):
            return {**response, "id": None}
        return response

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        validate_message_parts(self, input.messages)
        body = _responses_body(self.model_id, self.provider, input, stream=False)
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/responses",
                headers=self._responses_headers(body),
                json_body=body,
                timeout_ms=input.timeout_ms,
            ),
            max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms or 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        if any(item.get("type") == "computer_call" for item in payload.get("output", []) if isinstance(item, dict)) and payload.get("status") != "completed":
            raise ValidationError("Computer actions require a successfully completed Responses result.")
        for item in payload.get("output", []):
            if isinstance(item, dict) and item.get("type") == "computer_call" and item.get("status", "completed") != "completed":
                raise ValidationError("Computer call has an unfinished or unsupported item status.")
        multi_agent = self.provider == "openai" and bool((body.get("multi_agent") or {}).get("enabled"))
        response_items = self._response_items()
        if response_items is not None:
            if payload.get("status") == "failed" or payload.get("error"):
                raise ZhivexAIError(f"{self.provider} Responses generation failed.")
            response_items.finish(payload)
        if self.provider == "qwen" and is_qwen4(self.model_id):
            output = [
                {"role": "assistant", **item} if item.get("type") == "message" else item
                for item in payload.get("output") or []
            ]
            assistant_message = _parse_responses_message({**self._replay_payload(body, payload), "output": output}, self.provider)
            if isinstance(payload.get("output_text"), str) and not any(part.type == "text" for part in assistant_message.parts):
                assistant_message.parts.append(TextPart(text=payload["output_text"]))
        else:
            assistant_message = _parse_responses_message(payload, self.provider, multi_agent=multi_agent)
        finish_reason, provider_finish_reason = _parse_response_finish_reason(payload)
        return GenerateResult(
            messages=[assistant_message],
            text="".join(part.text for part in assistant_message.parts if part.type == "text"),
            finish_reason=finish_reason,
            provider_finish_reason=provider_finish_reason,
            usage=_parse_responses_usage(payload),
            raw_response=payload,
        )

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        validate_message_parts(self, input.messages)
        body = _responses_body(self.model_id, self.provider, input, stream=True)
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/responses",
                headers=self._responses_headers(body),
                json_body=body,
                timeout_ms=input.timeout_ms,
                stream=True,
            ),
            max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms or 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)

        async def generator() -> AsyncIterable[StreamEvent]:
            terminal = False
            stream_items = self._response_items()
            computer_seen = False
            tool_call_seen = refused = False
            computer_requested = any(item.get("type") == "computer" for item in body.get("tools", []))
            attributed_items: dict[Any, dict[str, Any]] = {}
            multi_agent = self.provider == "openai" and bool((body.get("multi_agent") or {}).get("enabled"))
            replay = StreamReplay("" if multi_agent else self.provider, verbatim=self.provider == "qwen" and is_qwen4(self.model_id))
            lines = response.iter_lines()
            try:
                async for event in parse_sse(lines):
                    if event.data == "[DONE]":
                        if (self._require_terminal_event or computer_requested or computer_seen or stream_items is not None) and not terminal:
                            raise mark_truncated(ZhivexAIError("Responses stream ended without a terminal event."))
                        if not terminal:
                            raise truncated_stream_error(self.provider)
                        return
                    payload = decode_sse_json(event.data)
                    if not attributed_items:
                        replay.observe(payload)
                    if payload.get("type") == "error":
                        raise ZhivexAIError("Responses stream reported an error.")
                    if payload.get("type") == "response.output_text.delta":
                        text_metadata: dict[str, Any] = {}
                        attributed = attributed_items.get(payload.get("output_index"), {})
                        if self.provider == "openai" and (multi_agent or attributed or isinstance(payload.get("agent"), dict)):
                            context = {**attributed, **{key: payload[key] for key in ("agent", "phase") if key in payload}}
                            yield StreamProviderDataEvent(provider="openai", data={"type": "openai_multi_agent_event", "event": deepcopy(payload)})
                            if multi_agent and not context:
                                raise ZhivexAIError("Multi-agent text arrived without output-item attribution.")
                            if not _is_openai_final_message({"type": "message", "role": "assistant", **context}):
                                continue
                            text_metadata = {"openai_multi_agent_item": True, **deepcopy(context)}
                        yield StreamTextDeltaEvent(text_delta=payload.get("delta", ""), provider_metadata=text_metadata)
                        continue
                    if payload.get("type") in {
                        "response.reasoning_summary_text.delta",
                        "response.reasoning_summary_text.done",
                        "response.reasoning_text.delta",
                        "response.reasoning_text.done",
                    }:
                        yield StreamProviderDataEvent(provider=self.provider, data=deepcopy(payload))
                        continue
                    if payload.get("type") in {"response.refusal.delta", "response.refusal.done"}:
                        refused = refused or not multi_agent
                        continue
                    if payload.get("type") in {"response.output_item.added", "response.output_item.done"}:
                        item = payload.get("item") or {}
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            tool_call_seen = True
                        if stream_items is not None and item.get("type") in ("reasoning", "function_call"):
                            if self.provider == "openai" and isinstance(payload.get("agent"), dict) and "agent" not in item:
                                item = {**item, "agent": deepcopy(payload["agent"])}
                            stream_items.record(item, payload.get("output_index"), done=payload["type"] == "response.output_item.done")
                            continue
                        if item.get("type") == "computer_call":
                            computer_seen = True
                            # Only dispatch from the successful authoritative terminal
                            # output, never from a partial stream item.
                            continue
                        if self.provider == "openai" and isinstance(item, dict) and (multi_agent or _is_openai_attributed_item(item)):
                            if isinstance(payload.get("agent"), dict) and "agent" not in item:
                                item = {**item, "agent": deepcopy(payload["agent"])}
                            attributed_items[payload.get("output_index")] = {
                                key: deepcopy(item[key]) for key in ("agent", "phase") if key in item
                            }
                            if payload["type"] == "response.output_item.done":
                                for part in _parse_output_item(item, "openai", multi_agent=multi_agent):
                                    if part.type == "provider-data":
                                        yield StreamProviderDataEvent(provider=part.provider, data=part.data)
                                    elif isinstance(part, ToolCallPart):
                                        yield StreamToolCallEvent(tool_call=part.tool_call)
                            else:
                                yield StreamProviderDataEvent(provider="openai", data={"type": "openai_multi_agent_event", "event": deepcopy(payload)})
                            continue
                        provider_data_part = _parse_provider_data_output_item(item, self.provider) if isinstance(item, dict) else None
                        if provider_data_part is not None:
                            yield StreamProviderDataEvent(provider=provider_data_part.provider, data=provider_data_part.data)
                        elif item.get("type") == "function_call":
                            yield StreamToolCallEvent(
                                tool_call=ToolCall(
                                    id=item.get("call_id") or item.get("id", ""),
                                    name=item.get("name", ""),
                                    input=_normalize_tool_call_input(item.get("arguments")),
                                    provider_metadata=drop_none(
                                        {
                                            "provider": self.provider,
                                            "response_item_id": item.get("id"),
                                            "caller": deepcopy(item.get("caller"))
                                            if isinstance(item.get("caller"), dict)
                                            else None,
                                        }
                                    ),
                                )
                            )
                        elif item.get("type") in {"program", "program_output"}:
                            yield StreamProviderDataEvent(provider=self.provider, data=deepcopy(item))
                        elif isinstance(item, dict) and _is_provider_managed_output_item(item):
                            yield StreamToolCallEvent(tool_call=_provider_managed_tool_call(item))
                        continue
                    if payload.get("type") in {"response.completed", "response.incomplete", "response.failed"}:
                        terminal = True
                        response_payload = payload.get("response") or {}
                        if attributed_items:
                            replay.enabled = False
                        if stream_items is None and payload["type"] != "response.failed":
                            for replay_event in replay.finish(response_payload):
                                yield replay_event
                        if stream_items is not None:
                            if response_payload.get("status") != payload["type"].removeprefix("response.") or payload["type"] == "response.failed":
                                raise ZhivexAIError(f"{self.provider} Responses stream failed or returned an inconsistent terminal status.")
                            for item in stream_items.finish(response_payload):
                                for part in _parse_output_item(item, self.provider, multi_agent=multi_agent):
                                    if isinstance(part, ToolCallPart):
                                        yield StreamToolCallEvent(tool_call=part.tool_call)
                                    elif isinstance(part, ProviderDataPart):
                                        yield StreamProviderDataEvent(provider=part.provider, data=part.data)
                            for replay_event in replay.finish(response_payload, emit_reasoning=False):
                                yield replay_event
                        computer_calls = [item for item in response_payload.get("output", []) if isinstance(item, dict) and item.get("type") == "computer_call"]
                        if computer_seen or computer_calls:
                            if payload["type"] != "response.completed" or response_payload.get("status") != "completed" or not computer_calls:
                                raise ValidationError("Computer actions require a successfully completed Responses stream.")
                            if any(item.get("status", "completed") != "completed" for item in computer_calls):
                                raise ValidationError("Computer call has an unfinished or unsupported item status.")
                            for item in computer_calls:
                                yield StreamToolCallEvent(tool_call=_provider_managed_tool_call(item))
                        if self._require_terminal_event and response_payload.get("status") != payload["type"].removeprefix("response."):
                            raise ZhivexAIError("Responses terminal event has an inconsistent status.")
                        response_reference = _response_reference_part(self._replay_payload(body, response_payload), self.provider)
                        if response_reference is not None:
                            yield StreamProviderDataEvent(provider=response_reference.provider, data=response_reference.data)
                        finish_reason, provider_finish_reason = _parse_response_finish_reason(
                            response_payload, has_tool_calls=tool_call_seen, refused=refused,
                        )
                        yield StreamFinishEvent(
                            finish_reason=finish_reason,
                            provider_finish_reason=provider_finish_reason,
                            usage=_parse_responses_usage(response_payload),
                        )
                        if stream_items is not None:
                            # The terminal output is authoritative. Never dispatch a replayed frame.
                            return
                if (self._require_terminal_event or computer_requested or computer_seen or stream_items is not None) and not terminal:
                    raise mark_truncated(ZhivexAIError("Responses stream ended without a terminal event."))
                if not terminal:
                    raise truncated_stream_error(self.provider)
            finally:
                closer = getattr(lines, "aclose", None)
                if closer is not None:
                    await closer()

        return generator()


@dataclass(slots=True)
class OpenAICompatibleEmbeddingModel(_BaseOpenAICompatible, EmbeddingModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: OPENAI_COMPAT_CAPABILITIES)

    async def embed(self, values: list[EmbeddingContent], options: RetryOptions | None = None) -> EmbedResult:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/embeddings",
                headers=self._headers(),
                json_body={"model": self.model_id, "input": values},
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        usage = payload.get("usage") or {}
        return EmbedResult(
            embeddings=[entry["embedding"] for entry in payload.get("data", [])],
            usage=TokenUsage(
                input_tokens=usage.get("prompt_tokens"),
                total_tokens=usage.get("total_tokens"),
            ),
            raw_response=payload,
        )


@dataclass(slots=True)
class OpenAICompatibleTranscriptionModel(_BaseOpenAICompatible, TranscriptionModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: OPENAI_COMPAT_TRANSCRIPTION_CAPABILITIES)

    async def transcribe(
        self,
        *,
        audio: AudioInput,
        prompt: str | None = None,
        language: str | None = None,
        provider_options: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> TranscriptionOutput:
        form = _audio_payload(audio)
        form["data"]["model"] = self.model_id
        if prompt:
            form["data"]["prompt"] = prompt
        if language:
            form["data"]["language"] = language
        for key, value in (provider_options or {}).items():
            form["data"][key] = value if isinstance(value, str) else json.dumps(value)

        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/audio/transcriptions",
                headers=self._headers(json_content=False),
                body=form,
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        return TranscriptionOutput(text=payload.get("text", ""), raw_response=payload)


@dataclass(slots=True)
class OpenAICompatibleSpeechModel(_BaseOpenAICompatible, SpeechModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: OPENAI_COMPAT_SPEECH_CAPABILITIES)

    async def generate_speech(
        self,
        *,
        input: str,
        voice: str | None = None,
        provider_options: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> SpeechOutput:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/audio/speech",
                headers=self._headers(),
                json_body={
                    "model": self.model_id,
                    "input": input,
                    "voice": voice or "alloy",
                    **(provider_options or {}),
                },
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return SpeechOutput(
            audio=await response.read(),
            media_type=response.headers.get("content-type", "audio/mpeg"),
            raw_response=None,
        )


def _audio_format_to_media_type(value: str | None, *, default: str = "audio/wav") -> str:
    normalized = (value or "").strip().lower()
    if normalized in {"wav", "wave"}:
        return "audio/wav"
    if normalized == "mp3":
        return "audio/mpeg"
    if normalized == "flac":
        return "audio/flac"
    if normalized in {"opus", "ogg_opus"}:
        return "audio/ogg"
    if normalized in {"pcm", "pcm16"}:
        return "audio/pcm"
    return default


@dataclass(slots=True)
class OpenAICompatibleChatSpeechModel(_BaseOpenAICompatible, SpeechModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: OPENAI_COMPAT_SPEECH_CAPABILITIES)

    async def generate_speech(
        self,
        *,
        input: str,
        voice: str | None = None,
        provider_options: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> SpeechOutput:
        remaining_options = deepcopy(provider_options or {})
        audio_config = deepcopy(dict(remaining_options.pop("audio", {}) or {}))
        audio_config.setdefault("format", "wav")
        audio_config["voice"] = voice or audio_config.get("voice") or "alloy"
        modalities = list(remaining_options.pop("modalities", []) or ["text", "audio"])
        if "audio" not in modalities:
            modalities.append("audio")

        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json_body={
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": input}],
                    "modalities": modalities,
                    "audio": audio_config,
                    "stream": True,
                    **remaining_options,
                },
                timeout_ms=options.timeout_ms if options else None,
                stream=True,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)

        raw_chunks: list[dict[str, Any]] = []
        audio_chunks: list[str] = []
        audio_bytes = 0
        async for event in parse_sse(response.iter_lines()):
            if event.data == "[DONE]":
                break
            payload = decode_sse_json(event.data)
            if len(raw_chunks) < MAX_STREAM_RAW_CHUNKS:
                raw_chunks.append(payload)
            delta = ((payload.get("choices") or [{}])[0] or {}).get("delta") or {}
            audio = delta.get("audio") or {}
            data = audio.get("data")
            if isinstance(data, str) and data:
                audio_bytes += len(data.encode("ascii", errors="ignore"))
                if audio_bytes > MAX_STREAM_AUDIO_BASE64_BYTES:
                    raise ValidationError(
                        f'Provider "{self.provider}" returned audio data larger than {MAX_STREAM_AUDIO_BASE64_BYTES} bytes.'
                    )
                audio_chunks.append(data)

        if not audio_chunks:
            raise ValidationError(f'Provider "{self.provider}" did not return audio data for speech generation.')
        return SpeechOutput(
            audio=base64.b64decode("".join(audio_chunks)),
            media_type=_audio_format_to_media_type(str(audio_config.get("format") or "")),
            raw_response=raw_chunks,
        )


@dataclass(slots=True)
class OpenAICompatibleGroundedLanguageModel(_BaseOpenAICompatible, GroundedLanguageModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: OPENAI_COMPAT_GROUNDED_CAPABILITIES)
    default_web_search_tool: dict[str, Any] = field(default_factory=lambda: {"type": "web_search"})

    async def generate(self, input: GroundedModelGenerateInput) -> GroundedGenerateResult:
        provider_options = deepcopy(input.provider_options or {})
        web_search_tool = provider_options.pop("web_search", None)
        if web_search_tool is None:
            web_search_tool = deepcopy(self.default_web_search_tool)
        body = {
            "model": self.model_id,
            "input": _to_responses_input(input.messages, self.provider, self.model_id),
            "tools": [web_search_tool],
            "temperature": input.temperature,
            "max_output_tokens": input.max_tokens,
            **provider_options,
        }
        if uses_developer_instructions(self.provider, self.model_id, provider_options):
            body["input"] = with_developer_instructions(
                input.messages, lambda messages: _to_responses_input(messages, self.provider, self.model_id),
            )
        if self.provider == "openai" and is_gpt6_family(self.model_id):
            if gpt6_kind(self.model_id) == "restricted" and not getattr(self, "_declared_web_search", False):
                raise UnsupportedFeatureError(f'OpenAI model "{self.model_id}" does not declare web search support.')
            if body.get("model") != self.model_id or body.pop("api_mode", "responses") != "responses":
                raise ValidationError("GPT-6 grounding requires the selected model on the Responses API.")
            body = drop_none(_gpt6_responses_options(input, body))
            _validate_openai_response_body(body)
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/responses",
                headers=self._headers(),
                json_body=body,
                timeout_ms=input.timeout_ms,
            ),
            max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms or 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        usage = payload.get("usage") or {}
        text = payload.get("output_text")
        if text is None and self.provider == "openai" and is_gpt6_family(self.model_id):
            message = _parse_responses_message(payload, self.provider)
            text = "".join(part.text for part in message.parts if isinstance(part, TextPart))
        finish_reason, provider_finish_reason = _parse_response_finish_reason(payload)
        return GroundedGenerateResult(
            text=text,
            sources=_extract_sources(payload),
            finish_reason=finish_reason,
            provider_finish_reason=provider_finish_reason,
            usage=with_openai_usage_details(TokenUsage(
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                total_tokens=usage.get("total_tokens"),
            ), usage),
            raw_response=payload,
        )


@dataclass(slots=True)
class OpenAICompatibleResponsesClient(_BaseOpenAICompatible, ResponsesClient):
    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        if self.provider == "openai":
            _validate_openai_response_body(body)
        elif self.provider == "azure-openai":
            _validate_azure_gpt6(body)
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/responses",
                headers=self._responses_headers(body),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def create_background(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        payload = dict(body)
        payload["background"] = True
        return await self.create(payload, options=options)

    async def retrieve(
        self,
        response_id: str,
        *,
        include: list[str] | None = None,
        stream: bool | None = None,
        starting_after: int | None = None,
        include_obfuscation: bool | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(
                    self.base_url,
                    f"/responses/{response_id}",
                    {
                        "include": include,
                        "stream": stream,
                        "starting_after": starting_after,
                        "include_obfuscation": include_obfuscation,
                    },
                ),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def wait(
        self,
        response_id: str,
        *,
        include: list[str] | None = None,
        stream: bool | None = None,
        starting_after: int | None = None,
        include_obfuscation: bool | None = None,
        poll_interval_ms: int = 500,
        timeout_ms: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        deadline = None if timeout_ms is None else time.monotonic() + max(0, timeout_ms) / 1000
        while True:
            payload = await self.retrieve(
                response_id,
                include=include,
                stream=stream,
                starting_after=starting_after,
                include_obfuscation=include_obfuscation,
                options=options,
            )
            status = str(payload.get("status") or "").lower()
            if not status or status in _TERMINAL_RESPONSE_STATUSES:
                return payload
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'OpenAI response "{response_id}" did not reach a terminal state before timeout.')
                await asyncio.sleep(min(max(poll_interval_ms, 0) / 1000, remaining))
            else:
                await asyncio.sleep(max(poll_interval_ms, 0) / 1000)

    async def delete(self, response_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/responses/{response_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list_input_items(
        self,
        response_id: str,
        *,
        after: str | None = None,
        before: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        include: list[str] | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(
                    self.base_url,
                    f"/responses/{response_id}/input_items",
                    {
                        "after": after,
                        "before": before,
                        "include": include,
                        "limit": limit,
                        "order": order,
                    },
                ),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def count_input_tokens(
        self,
        body: dict[str, Any],
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/responses/input_tokens",
                headers=self._headers(),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def cancel(self, response_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/responses/{response_id}/cancel",
                headers=self._headers(),
                json_body={},
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def compact(
        self,
        body: dict[str, Any],
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        multi_agent = body.get("multi_agent")
        if self.provider == "openai" and isinstance(multi_agent, dict) and multi_agent.get("enabled") is True:
            raise UnsupportedFeatureError("OpenAI Multi-agent does not support Responses compaction.")
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/responses/compact",
                headers=self._headers(),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()


@dataclass(slots=True)
class OpenAICompatibleConversationsClient(_BaseOpenAICompatible, ConversationsClient):
    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/conversations",
                headers=self._headers(),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve(self, conversation_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/conversations/{conversation_id}",
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def update(
        self,
        conversation_id: str,
        body: dict[str, Any],
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/conversations/{conversation_id}",
                method="POST",
                headers=self._headers(),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def delete(self, conversation_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/conversations/{conversation_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def create_item(
        self,
        conversation_id: str,
        body: dict[str, Any],
        *,
        include: list[str] | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(self.base_url, f"/conversations/{conversation_id}/items", {"include": include}),
                headers=self._headers(),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def retrieve_item(
        self,
        conversation_id: str,
        item_id: str,
        *,
        include: list[str] | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(
                    self.base_url,
                    f"/conversations/{conversation_id}/items/{item_id}",
                    {"include": include},
                ),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def delete_item(
        self,
        conversation_id: str,
        item_id: str,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/conversations/{conversation_id}/items/{item_id}",
                method="DELETE",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()

    async def list_items(
        self,
        conversation_id: str,
        *,
        after: str | None = None,
        before: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        include: list[str] | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await with_retry(
            lambda: self.fetch(
                _request_url(
                    self.base_url,
                    f"/conversations/{conversation_id}/items",
                    {
                        "after": after,
                        "before": before,
                        "include": include,
                        "limit": limit,
                        "order": order,
                    },
                ),
                method="GET",
                headers=self._headers(),
                json_body=None,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        return await response.json()


@dataclass(slots=True)
class OpenAICompatibleRealtimeModel(_BaseOpenAICompatible, RealtimeModel):
    capabilities: ModelCapabilities = field(default_factory=lambda: OPENAI_COMPAT_REALTIME_CAPABILITIES)
    realtime_url: str | None = None
    browser_token_url: str | None = None
    connection_factory: RealtimeConnectionFactory | None = None

    async def connect(
        self,
        config: RealtimeSessionConfig | None = None,
        options: RealtimeConnectOptions | None = None,
    ) -> RealtimeSession:
        resolved_config = config or RealtimeSessionConfig()
        headers = _openai_realtime_headers(
            self.api_key,
            auth_header=self.auth_header,
            auth_prefix=self.auth_prefix,
            extra_headers=dict((resolved_config.provider_options or {}).get("headers") or {}),
        )
        url = self.realtime_url or _openai_realtime_url(self.base_url, self.model_id, resolved_config.provider_options)
        factory = self.connection_factory or (lambda u, h, o: open_websocket_connection(u, headers=h, options=o))
        connection = await factory(url, headers, options)
        session = CallbackRealtimeSession(
            provider=self.provider,
            model_id=self.model_id,
            capabilities=self.capabilities,
            config=resolved_config,
            connection=connection,
            callbacks=RealtimeSessionCallbacks(
                parse_event=_openai_realtime_parse_event,
                build_audio_payloads=_openai_realtime_build_audio,
                build_text_payloads=_openai_realtime_build_text,
                build_tool_result_payloads=_openai_realtime_build_tool_result,
                build_update_payloads=_openai_realtime_build_update,
                build_initial_payloads=lambda session_config: _openai_realtime_build_update(session_config),
            ),
        )
        await session.initialize()
        return session

    async def create_browser_token(
        self,
        config: RealtimeSessionConfig | None = None,
        options: RealtimeConnectOptions | None = None,
    ) -> RealtimeTokenResult:
        resolved_config = config or RealtimeSessionConfig()
        provider_options = dict(resolved_config.provider_options or {})
        expires_after = provider_options.pop("expires_after", None)
        url = self.browser_token_url or f"{self.base_url}/realtime/client_secrets"
        response = await with_retry(
            lambda: self.fetch(
                url,
                headers=self._headers(),
                json_body=drop_none({
                    "expires_after": expires_after,
                    "session": _openai_realtime_session_config(
                        replace(resolved_config, provider_options=provider_options or None),
                        model_id=self.model_id,
                    ),
                }),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
        payload = await response.json()
        secret = payload.get("client_secret")
        if isinstance(secret, dict):
            value = str(secret.get("value") or "")
            expires_at_ms = secret.get("expires_at_ms")
            expires_at = secret.get("expires_at")
            if expires_at_ms is None and expires_at is not None:
                expires_at_ms = int(expires_at) * 1000
        else:
            value = str(payload.get("token") or payload.get("value") or "")
            expires_at_ms = payload.get("expires_at_ms")
            if expires_at_ms is None and payload.get("expires_at") is not None:
                expires_at_ms = int(payload.get("expires_at")) * 1000
        return RealtimeTokenResult(value=value, expires_at_ms=expires_at_ms, raw_response=payload)


def create_openai_compatible_provider(
    *,
    provider_name: str,
    env_var: str,
    base_url: str,
    api_key: str | None = None,
    fetch: Fetcher | None = None,
    responses_base_url: str | None = None,
    auth_header: str = "authorization",
    auth_prefix: str = "Bearer ",
    capabilities: ModelCapabilities | None = None,
    supports_audio: bool = False,
    supports_transcription: bool | None = None,
    supports_speech: bool | None = None,
    supports_grounding: bool = False,
    supports_realtime: bool = False,
    speech_transport: str = "audio_speech",
    realtime_url: str | None = None,
    browser_token_url: str | None = None,
    realtime_connection_factory: RealtimeConnectionFactory | None = None,
    default_grounding_tool: dict[str, Any] | None = None,
    files_client_factory: Callable[[], FilesClient] | None = None,
    images_client_factory: Callable[[], ImagesClient] | None = None,
    uploads_client_factory: Callable[[], UploadsClient] | None = None,
    moderations_client_factory: Callable[[], ModerationsClient] | None = None,
    batches_client_factory: Callable[[], BatchesClient] | None = None,
    containers_client_factory: Callable[[], ContainersClient] | None = None,
    skills_client_factory: Callable[[], SkillsClient] | None = None,
    file_search_stores_client_factory: Callable[[], FileSearchStoresClient] | None = None,
    responses_client_factory: Callable[[], ResponsesClient] | None = None,
    conversations_client_factory: Callable[[], ConversationsClient] | None = None,
) -> ProviderAdapter:
    resolved_key = api_key or os.getenv(env_var)
    if not resolved_key:
        raise ConfigurationError(f"Missing {provider_name} API key.")
    requester = fetch or default_fetch
    base = base_url.rstrip("/")
    responses_base = (responses_base_url or base).rstrip("/")
    provider_agent_capabilities = _openai_compat_agent_capabilities(provider_name)
    shared_capabilities = _with_agent_capabilities(capabilities or OPENAI_COMPAT_CAPABILITIES, provider_agent_capabilities)
    grounded_capabilities = _with_agent_capabilities(OPENAI_COMPAT_GROUNDED_CAPABILITIES, provider_agent_capabilities)
    realtime_capabilities = _with_agent_capabilities(OPENAI_COMPAT_REALTIME_CAPABILITIES, provider_agent_capabilities)
    resolved_supports_transcription = supports_audio if supports_transcription is None else supports_transcription
    resolved_supports_speech = supports_audio if supports_speech is None else supports_speech
    return ProviderAdapter(
        name=provider_name,
        language_model_factory=lambda model_id: OpenAICompatibleLanguageModel(
            provider=provider_name,
            model_id=model_id,
            api_key=resolved_key,
            base_url=responses_base,
            fetch=requester,
            auth_header=auth_header,
            auth_prefix=auth_prefix,
            capabilities=shared_capabilities,
        ),
        embedding_model_factory=lambda model_id: OpenAICompatibleEmbeddingModel(
            provider=provider_name,
            model_id=model_id,
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
            auth_header=auth_header,
            auth_prefix=auth_prefix,
            capabilities=shared_capabilities,
        ),
        transcription_model_factory=(
            (lambda model_id: OpenAICompatibleTranscriptionModel(
                provider=provider_name,
                model_id=model_id,
                api_key=resolved_key,
                base_url=base,
                fetch=requester,
                auth_header=auth_header,
                auth_prefix=auth_prefix,
            ))
            if resolved_supports_transcription
            else None
        ),
        speech_model_factory=(
            (
                (lambda model_id: OpenAICompatibleSpeechModel(
                    provider=provider_name,
                    model_id=model_id,
                    api_key=resolved_key,
                    base_url=base,
                    fetch=requester,
                    auth_header=auth_header,
                    auth_prefix=auth_prefix,
                ))
                if speech_transport == "audio_speech"
                else (lambda model_id: OpenAICompatibleChatSpeechModel(
                    provider=provider_name,
                    model_id=model_id,
                    api_key=resolved_key,
                    base_url=base,
                    fetch=requester,
                    auth_header=auth_header,
                    auth_prefix=auth_prefix,
                ))
            )
            if resolved_supports_speech
            else None
        ),
        grounded_language_model_factory=(
            (lambda model_id: OpenAICompatibleGroundedLanguageModel(
                provider=provider_name,
                model_id=model_id,
                api_key=resolved_key,
                base_url=responses_base,
                fetch=requester,
                auth_header=auth_header,
                auth_prefix=auth_prefix,
                default_web_search_tool=deepcopy(default_grounding_tool) if default_grounding_tool is not None else {"type": "web_search"},
                capabilities=grounded_capabilities,
            ))
            if supports_grounding
            else None
        ),
        realtime_model_factory=(
            (lambda model_id: OpenAICompatibleRealtimeModel(
                provider=provider_name,
                model_id=model_id,
                api_key=resolved_key,
                base_url=base,
                fetch=requester,
                auth_header=auth_header,
                auth_prefix=auth_prefix,
                realtime_url=realtime_url,
                browser_token_url=browser_token_url,
                connection_factory=realtime_connection_factory,
                capabilities=realtime_capabilities,
            ))
            if supports_realtime
            else None
        ),
        files_client_factory=files_client_factory,
        images_client_factory=images_client_factory,
        uploads_client_factory=uploads_client_factory,
        moderations_client_factory=moderations_client_factory,
        batches_client_factory=batches_client_factory,
        containers_client_factory=containers_client_factory,
        skills_client_factory=skills_client_factory,
        file_search_stores_client_factory=file_search_stores_client_factory,
        responses_client_factory=responses_client_factory,
        conversations_client_factory=conversations_client_factory,
    )
