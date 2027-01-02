from __future__ import annotations

import asyncio
import base64
import builtins
import json
from copy import deepcopy
from contextlib import aclosing
from datetime import datetime
import os
from collections.abc import AsyncIterable, AsyncGenerator
from dataclasses import dataclass, field
from dataclasses import replace
from typing import Any
from urllib.parse import urlencode, urlparse, urlunparse

from .._http import Fetcher, ResponseLike, default_fetch
from .._sse import decode_sse_json, truncated_stream_error
from ..errors import ConfigurationError, ProviderHTTPError, UnsupportedFeatureError, ValidationError, _response_headers
from ..messages import hosted_tool, is_callable_tool_definition
from ..messages import _resolve_finish_reason, validate_file_part, validate_message_parts
from ..realtime import (
    RealtimeConnectionFactory,
    RealtimeSessionCallbacks,
    encode_audio_frame,
    open_websocket_connection,
    tool_result_payload,
)
from ..runtime import _with_response_retry as with_retry
from ..schema import create_schema_adapter
from .._usage import add_tokens, token_count
from ..types import (
    AgentCapabilities,
    AudioFrame,
    AudioInput,
    BatchesClient,
    CachedContent,
    CachedContentListResult,
    CodeExecutionResultPart,
    ContentPart,
    CountTokensClient,
    CountTokensResult,
    EmbedResult,
    EmbeddingContent,
    EmbeddingModel,
    FilePart,
    FileSearchBatch,
    FileSearchDocument,
    FileSearchDocumentListResult,
    FileSearchOperation,
    FileSearchSearchResult,
    FileSearchStore,
    FileSearchStoreListResult,
    FileSearchStoresClient,
    FilesClient,
    FinishReason,
    GenerateResult,
    GeneratedCodePart,
    GeneratedMedia,
    GroundedGenerateResult,
    GroundedLanguageModel,
    GroundingSupport,
    GroundedModelGenerateInput,
    GroundingSource,
    HostedToolDefinition,
    ImagePart,
    ImagesClient,
    ImagesResult,
    InteractionsClient,
    LanguageModel,
    MediaClient,
    MediaResult,
    ModelCapabilities,
    ModelGenerateInput,
    ModelMessage,
    ProviderFile,
    ProviderImage,
    RealtimeAudioOutputEvent,
    RealtimeConnectOptions,
    RealtimeGoAwayEvent,
    RealtimeModel,
    RealtimeResponseCompletedEvent,
    RealtimeSession,
    RealtimeSessionConfig,
    RealtimeSessionEndedEvent,
    RealtimeSessionResumptionEvent,
    RealtimeTextDeltaEvent,
    RealtimeTokenResult,
    RealtimeToolCallEvent,
    RealtimeTranscriptEvent,
    RetryOptions,
    SpeechModel,
    SpeechOutput,
    StreamEvent,
    StreamFinishEvent,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    TextPart,
    TokenUsage,
    TokenCountDetail,
    ToolCall,
    ToolChoiceName,
    ToolCallPart,
    ToolExecutionResult,
    TranscriptionModel,
    TranscriptionOutput,
    VideoOperation,
    VideosClient,
    PortableSupport,
)
from . import _gemini_4 as g4
from ._model_families import is_later_gemini
from . import _gemini_duplex
from . import _gemini_media as gm
from ._gemini_media_families import is_omni, media_profile, uses_unified_voice
from ._media import MediaHTTP
from ._gemini_decisions import GeminiDecisionsClient
from ._gemini_store import with_store_default
from ._gemini_voices import GeminiVoicesClient
from .base import ProviderAdapter, ProviderBundle, create_provider_bundle
from ._decisions import decision_model_factory
from ._payload import drop_none
from ._url_security import validate_provider_url

GEMINI_CAPABILITIES = ModelCapabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    parallel_tool_calls=False,
    vision=True,
    files=True,
    audio_input=True,
    audio_output=False,
    embeddings=True,
    reasoning=True,
    web_search=False,
    agent_capabilities=AgentCapabilities(
        support_tier="tier-b",
        tool_choice_none=True,
        required_hosted_tool_choice=False,
        hosted_web_search=True,
        hosted_file_search=True,
        computer_use=True,
        code_execution=True,
    ),
)

GEMINI_GROUNDED_CAPABILITIES = ModelCapabilities(
    streaming=False,
    tools=False,
    structured_output=False,
    json_mode=False,
    tool_choice=False,
    parallel_tool_calls=False,
    vision=True,
    files=False,
    audio_input=False,
    audio_output=False,
    embeddings=False,
    reasoning=True,
    web_search=True,
    agent_capabilities=AgentCapabilities(
        support_tier="tier-b",
        tool_choice_none=True,
        required_hosted_tool_choice=False,
        hosted_web_search=True,
        hosted_file_search=True,
        computer_use=True,
        code_execution=True,
    ),
)

GEMINI_SPEECH_CAPABILITIES = ModelCapabilities(
    streaming=False,
    tools=False,
    structured_output=False,
    json_mode=False,
    tool_choice=False,
    parallel_tool_calls=False,
    vision=False,
    files=False,
    audio_input=False,
    audio_output=True,
    embeddings=False,
    reasoning=False,
    web_search=False,
    agent_capabilities=AgentCapabilities(),
)

GEMINI_TRANSCRIPTION_CAPABILITIES = replace(
    GEMINI_SPEECH_CAPABILITIES,
    audio_input=True,
    audio_output=False,
)

GEMINI_REALTIME_CAPABILITIES = ModelCapabilities(
    streaming=False,
    tools=False,
    structured_output=False,
    json_mode=False,
    tool_choice=False,
    parallel_tool_calls=False,
    vision=True,
    files=False,
    audio_input=True,
    audio_output=True,
    embeddings=False,
    reasoning=True,
    web_search=False,
    agent_capabilities=AgentCapabilities(
        support_tier="tier-b",
        tool_choice_none=True,
        required_hosted_tool_choice=False,
        hosted_web_search=True,
        hosted_file_search=True,
        computer_use=True,
        code_execution=True,
    ),
    realtime=True,
    realtime_audio_input=True,
    realtime_audio_output=True,
    realtime_tools=True,
    realtime_browser_tokens=True,
)

_RAW_TOOLS_PROVIDER_OPTION = "tools"
_BUILT_IN_TOOLS_PROVIDER_OPTIONS = {"built_in_tools", "builtInTools"}
_BUILT_IN_TOOL_NAME_MAP = {
    "google_search": "googleSearch",
    "googlesearch": "googleSearch",
    "google_maps": "googleMaps",
    "googlemaps": "googleMaps",
    "url_context": "urlContext",
    "urlcontext": "urlContext",
    "code_execution": "codeExecution",
    "codeexecution": "codeExecution",
    "file_search": "fileSearch",
    "filesearch": "fileSearch",
    "computer_use": "computerUse",
    "computeruse": "computerUse",
}


def gemini_hosted_tool(
    tool_type: str,
    /,
    *,
    name: str | None = None,
    tool_class: str | None = None,
    **config: Any,
) -> HostedToolDefinition:
    return hosted_tool(
        name=name or tool_type,
        provider="gemini",
        type=tool_type,
        tool_class=tool_class,  # type: ignore[arg-type]
        config=drop_none(deepcopy(config)) if config else {},
    )


def gemini_google_search_tool(*, exclude_domains: list[str] | None = None, **extra: Any) -> HostedToolDefinition:
    return gemini_hosted_tool(
        "google_search",
        name="google_search",
        tool_class="web-search",
        excludeDomains=list(exclude_domains or []) if exclude_domains else None,
        **extra,
    )


def gemini_google_maps_tool(**config: Any) -> HostedToolDefinition:
    return gemini_hosted_tool("google_maps", name="google_maps", **config)


def gemini_url_context_tool(**config: Any) -> HostedToolDefinition:
    return gemini_hosted_tool("url_context", name="url_context", **config)


def gemini_code_execution_tool(**config: Any) -> HostedToolDefinition:
    return gemini_hosted_tool("code_execution", name="code_execution", tool_class="code-execution", **config)


def gemini_computer_use_tool(**config: Any) -> HostedToolDefinition:
    return gemini_hosted_tool("computer_use", name="computer_use", tool_class="computer-use", **config)


def gemini_file_search_tool(
    *,
    file_search_store_names: list[str],
    filters: dict[str, Any] | None = None,
    **extra: Any,
) -> HostedToolDefinition:
    return gemini_hosted_tool(
        "file_search",
        name="file_search",
        tool_class="file-search",
        fileSearchStoreNames=list(file_search_store_names),
        filters=deepcopy(filters) if filters is not None else None,
        **extra,
    )


def _gemini_hosted_payload(tool: HostedToolDefinition) -> dict[str, Any]:
    canonical = _normalize_builtin_tool_name(tool.type) or tool.type
    config = deepcopy(tool.config) if isinstance(tool.config, dict) else {}
    return {canonical: config}


def _system_instruction(messages: list[ModelMessage]) -> dict[str, Any] | None:
    text = "\n".join(
        part.text for message in messages if message.role == "system" for part in message.parts if part.type == "text"
    )
    return {"parts": [{"text": text}]} if text else None


def _map_file_part(part: FilePart) -> dict[str, Any]:
    validate_file_part(part)
    if part.text is not None or part.document_content is not None:
        raise ValidationError('Provider "gemini" does not support FilePart "text" or "document_content".')
    if part.file_id is not None:
        raise ValidationError('Provider "gemini" does not support "file_id". Use "file_uri" instead.')
    if part.data is not None:
        data, media_type = part.data, part.media_type
        if data.startswith("data:"):
            header, separator, data = data[len("data:"):].partition(",")
            if not separator or not header.endswith(";base64"):
                raise ValidationError("Gemini inline files require base64 data URLs.")
            media_type = media_type or header.removesuffix(";base64").lower()
        return {"inlineData": {"mimeType": media_type or "application/octet-stream", "data": data}}
    file_uri = part.file_uri or part.url
    if file_uri is None:
        raise ValidationError('Provider "gemini" requires "file_uri" or "url" for remote file references.')
    payload = {"fileUri": file_uri}
    if part.media_type:
        payload["mimeType"] = part.media_type
    return {"fileData": payload}


_IMAGE_EXTENSION_TYPES = {
    "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp",
    "gif": "image/gif", "heic": "image/heic", "heif": "image/heif",
}


def _map_part(part: Any) -> dict[str, Any]:
    if part.type == "text":
        return {"text": part.text}
    if part.type == "image":
        data = part.image
        media_type = part.media_type or "image/jpeg"
        if data[:8].lower().startswith(("https://", "http://", "gs://")):
            if not part.media_type:
                extension = urlparse(data).path.rsplit(".", 1)[-1].lower()
                media_type = _IMAGE_EXTENSION_TYPES.get(extension, media_type)
            return {"fileData": {"mimeType": media_type, "fileUri": data}}
        if data.startswith("data:") and ";base64," in data:
            header, body = data[len("data:"):].split(";base64,", 1)
            media_type = part.media_type or header.lower()
            data = body
        return {"inlineData": {"mimeType": media_type, "data": data}}
    if part.type == "file":
        return _map_file_part(part)
    if part.type == "tool-call":
        function_call = {"name": part.tool_call.name, "args": part.tool_call.input}
        if part.tool_call.id:
            function_call["id"] = part.tool_call.id
        thought_signature = part.tool_call.provider_metadata.get("thought_signature")
        if thought_signature is None and part.tool_call.provider_metadata.get("gemini_realtime") is True:
            # Live calls have no GenerateContent reasoning state. Google's
            # documented migration marker permits replaying this foreign history.
            thought_signature = "skip_thought_signature_validator"
        payload = {"functionCall": function_call}
        if thought_signature is not None:
            payload["thoughtSignature"] = thought_signature
        return payload
    if part.type == "tool-result":
        function_response: dict[str, Any] = {
            "name": part.tool_result.tool_name,
            "response": {
                "name": part.tool_result.tool_name,
                "content": {"message": part.tool_result.error.message if part.tool_result.error else "Tool execution failed."}
                if part.tool_result.is_error else part.tool_result.output,
            },
        }
        if part.tool_result.tool_call_id:
            function_response["id"] = part.tool_result.tool_call_id
        response_parts = (
            part.tool_result.provider_metadata.get("gemini_function_response_parts")
            or part.tool_result.provider_metadata.get("function_response_parts")
        )
        if response_parts is not None:
            if not isinstance(response_parts, list):
                raise ValidationError('Gemini function response parts must be a list.')
            function_response["parts"] = deepcopy(response_parts)
        return {"functionResponse": function_response}
    if part.type == "generated-code":
        return {"executableCode": {"language": part.language or "python", "code": part.code}}
    if part.type == "code-result":
        payload = {"output": part.output}
        if part.outcome is not None:
            payload["outcome"] = part.outcome
        return {"codeExecutionResult": payload}
    return {"text": json.dumps(str(part))}


def _map_messages(messages: list[ModelMessage], model_id: str = "") -> list[dict[str, Any]]:
    if model_id in g4.LONG_DECODE:
        contents: list[dict[str, Any]] = []
        previous_role = None
        for message in messages:
            if message.role == "system":
                continue
            parts = []
            for part in message.parts:
                if part.type == "provider-data":
                    continue
                mapped = _map_part(part)
                if part.type == "text" and message.role == "assistant" and part.provider_metadata.get("thought_signature"):
                    mapped["thoughtSignature"] = part.provider_metadata["thought_signature"]
                parts.append(mapped)
            if parts:
                if message.role == "tool" and previous_role == "tool":
                    contents[-1]["parts"].extend(parts)
                else:
                    contents.append({"role": "model" if message.role == "assistant" else "user", "parts": parts})
                previous_role = message.role
        return contents
    mapped_messages: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "system":
            continue
        # Opaque provider data, such as history from another provider, has no Gemini form.
        parts = [_map_part(part) for part in message.parts if part.type != "provider-data"]
        if parts or not message.parts:
            mapped_messages.append({"role": "model" if message.role == "assistant" else "user", "parts": parts})
    return mapped_messages


def _google_search_tool() -> dict[str, Any]:
    return {"googleSearch": {}}


def _provider_option_value(options: Any, *names: str) -> Any:
    if options is None:
        return None
    if isinstance(options, dict):
        for name in names:
            if name in options:
                return options[name]
        return None
    for name in names:
        if hasattr(options, name):
            return getattr(options, name)
    return None


def _normalize_builtin_tool_name(name: str) -> str | None:
    normalized = "".join(char.lower() if char.isalnum() else "_" for char in name).strip("_")
    normalized = "_".join(part for part in normalized.split("_") if part)
    return _BUILT_IN_TOOL_NAME_MAP.get(normalized)


def _normalize_builtin_tool_config(value: Any) -> dict[str, Any] | None:
    if value in (None, False):
        return None
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ValidationError("Gemini built-in tool config values must be booleans or dictionaries.")
    return deepcopy(value)


def _extract_builtin_tools(provider_options: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not provider_options:
        return []

    normalized: dict[str, dict[str, Any]] = {}
    for key, value in provider_options.items():
        canonical = _normalize_builtin_tool_name(key)
        if canonical is None:
            continue
        config = _normalize_builtin_tool_config(value)
        if config is not None:
            normalized[canonical] = config

    built_in_tools = provider_options.get("built_in_tools") or provider_options.get("builtInTools")
    if built_in_tools is not None:
        if not isinstance(built_in_tools, list):
            raise ValidationError('Gemini provider_options["built_in_tools"] must be a list.')
        for item in built_in_tools:
            if isinstance(item, str):
                canonical = _normalize_builtin_tool_name(item)
                if canonical is None:
                    raise ValidationError(f'Unsupported Gemini built-in tool "{item}".')
                normalized[canonical] = {}
                continue
            if not isinstance(item, dict) or len(item) != 1:
                raise ValidationError('Each Gemini built-in tool entry must be a string or a single-key dictionary.')
            raw_name, raw_config = next(iter(item.items()))
            canonical = _normalize_builtin_tool_name(str(raw_name))
            if canonical is None:
                raise ValidationError(f'Unsupported Gemini built-in tool "{raw_name}".')
            config = _normalize_builtin_tool_config(raw_config)
            if config is not None:
                normalized[canonical] = config

    return [{name: config} for name, config in normalized.items()]


def _extract_raw_tools(provider_options: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not provider_options:
        return []
    raw = provider_options.get(_RAW_TOOLS_PROVIDER_OPTION)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValidationError('Gemini provider_options["tools"] must be a list when provided.')
    return [deepcopy(item) for item in raw]


def _validate_builtin_tool_combination(function_tools: dict[str, Any] | None, builtin_tools: list[dict[str, Any]]) -> None:
    names = [next(iter(tool.keys())) for tool in builtin_tools if isinstance(tool, dict) and tool]
    for singleton_name in ("fileSearch", "computerUse", "urlContext"):
        if names.count(singleton_name) > 1:
            raise UnsupportedFeatureError(
                f'Provider "gemini" does not support declaring "{singleton_name}" more than once in a single request.'
            )
    if "fileSearch" in names and (len(names) > 1 or bool(function_tools)):
        raise UnsupportedFeatureError('Provider "gemini" does not support combining "file_search" with other tools.')
    if "computerUse" in names and (len(names) > 1 or bool(function_tools)):
        raise UnsupportedFeatureError('Provider "gemini" does not support combining "computer_use" with other tools.')
    if "urlContext" in names and function_tools:
        raise UnsupportedFeatureError('Provider "gemini" does not support combining "url_context" with function calling.')


_GEMINI_SUPPORTED_SCHEMA_KEYS = {
    "type",
    "format",
    "description",
    "nullable",
    "enum",
    "properties",
    "required",
    "items",
    "anyOf",
    "oneOf",
    "minimum",
    "maximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "pattern",
}


def _normalize_gemini_tool_schema(schema: dict[str, Any]) -> dict[str, Any]:
    def visit(node: Any) -> Any:
        if isinstance(node, list):
            return [visit(item) for item in node]
        if not isinstance(node, dict):
            return node

        normalized: dict[str, Any] = {}
        for key, value in node.items():
            if key not in _GEMINI_SUPPORTED_SCHEMA_KEYS:
                continue
            if key == "properties" and isinstance(value, dict):
                normalized[key] = {str(name): visit(property_schema) for name, property_schema in value.items()}
                continue
            normalized[key] = visit(value)
        return normalized

    return visit(deepcopy(schema))


def _map_tools(
    tools: dict[str, Any] | None,
    provider_options: dict[str, Any] | None = None,
    *,
    force_google_search: bool = False,
) -> list[dict[str, Any]] | None:
    mapped: list[dict[str, Any]] = []
    callable_tools: dict[str, Any] = {}
    hosted_tools: list[dict[str, Any]] = []
    for tool in (tools or {}).values():
        if is_callable_tool_definition(tool):
            callable_tools[tool.name] = tool
        else:
            hosted_tools.append(_gemini_hosted_payload(tool))
    if callable_tools:
        mapped.append(
            {
                "functionDeclarations": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": _normalize_gemini_tool_schema(create_schema_adapter(tool.schema).json_schema()),
                    }
                    for tool in callable_tools.values()
                ]
            }
        )
    builtin_tools = _extract_builtin_tools(provider_options)
    builtin_tools = [*hosted_tools, *builtin_tools]
    if force_google_search and not any("googleSearch" in tool for tool in builtin_tools):
        builtin_tools.insert(0, _google_search_tool())
    _validate_builtin_tool_combination(callable_tools or None, builtin_tools)
    mapped.extend(builtin_tools)
    mapped.extend(_extract_raw_tools(provider_options))
    return mapped or None


def _map_tool_config(tools: dict[str, Any] | None, tool_choice: str | ToolChoiceName | None) -> dict[str, Any] | None:
    callable_tools = {name: tool for name, tool in (tools or {}).items() if is_callable_tool_definition(tool)}
    if not callable_tools or tool_choice is None or tool_choice == "auto":
        return None
    if tool_choice == "none":
        return {"functionCallingConfig": {"mode": "NONE"}}
    if tool_choice == "required":
        return {"functionCallingConfig": {"mode": "ANY"}}
    if not isinstance(tool_choice, ToolChoiceName):
        raise UnsupportedFeatureError(f'Provider "gemini" does not support tool_choice={tool_choice!r}.')
    return {
        "functionCallingConfig": {
            "mode": "ANY",
            "allowedFunctionNames": [tool_choice.tool_name],
        }
    }


def _provider_options_without_mapped_tools(provider_options: dict[str, Any] | None) -> dict[str, Any] | None:
    if not provider_options:
        return None
    stripped_keys = set(_BUILT_IN_TOOLS_PROVIDER_OPTIONS)
    stripped_keys.add(_RAW_TOOLS_PROVIDER_OPTION)
    stripped_keys.update(key for key in provider_options if _normalize_builtin_tool_name(key) is not None)
    remaining = {key: value for key, value in provider_options.items() if key not in stripped_keys}
    if "cached_content" in remaining and "cachedContent" not in remaining:
        remaining["cachedContent"] = remaining.pop("cached_content")
    else:
        remaining.pop("cached_content", None)
    return remaining or None


def _is_gemini_3_model(model_id: str) -> bool:
    return model_id.startswith("gemini-3")


def _is_gemini_3_pro_model(model_id: str) -> bool:
    return _is_gemini_3_model(model_id) and "pro" in model_id


_GEMINI_FIXED_SAMPLING_MODELS = frozenset({"gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"})
_GEMINI_DEPRECATED_SAMPLING_KEYS = frozenset(
    {"temperature", "top_p", "topP", "top_k", "topK", "candidate_count", "candidateCount"}
)


def _validate_latest_gemini_request(
    provider: str,
    model_id: str,
    input: ModelGenerateInput | GroundedModelGenerateInput,
) -> None:
    if model_id in g4.THINKING_LEVELS:
        g4.validate_settings(model_id, input.provider_options or {})
        if input.max_tokens is not None:
            g4.validate_settings(model_id, {"maxOutputTokens": input.max_tokens})
    elif model_id not in _GEMINI_FIXED_SAMPLING_MODELS:
        return
    if input.temperature is not None:
        raise UnsupportedFeatureError(
            f'Provider "{provider}" model "{model_id}" does not accept custom temperature, top_p, or top_k values.'
        )
    provider_options = dict(input.provider_options or {})
    generation_config = provider_options.get("generationConfig") or provider_options.get("generation_config") or {}
    if model_id == "gemini-3.8-flash" and isinstance(generation_config, dict):
        thinking = generation_config.get("thinkingConfig") or generation_config.get("thinking_config") or {}
        if isinstance(thinking, dict):
            level = thinking.get("thinkingLevel", thinking.get("thinking_level"))
            if (level is not None and str(level).lower() not in {"low", "medium", "high"}) or "thinkingBudget" in thinking or "thinking_budget" in thinking:
                raise UnsupportedFeatureError("Gemini 3.8 Flash requires low, medium, or high thinking level without a token budget.")
    configured_sampling = set(_GEMINI_DEPRECATED_SAMPLING_KEYS.intersection(provider_options))
    if isinstance(generation_config, dict):
        configured_sampling.update(_GEMINI_DEPRECATED_SAMPLING_KEYS.intersection(generation_config))
    if configured_sampling:
        names = ", ".join(sorted(configured_sampling))
        raise UnsupportedFeatureError(
            f'Provider "{provider}" model "{model_id}" does not accept custom sampling parameters: {names}.'
        )
    last_turn = next(
        (message for message in reversed(input.messages) if message.role != "system" and message.parts),
        None,
    )
    if last_turn is not None and last_turn.role == "assistant":
        raise UnsupportedFeatureError(
            f'Provider "{provider}" model "{model_id}" does not support a prefilled assistant/model turn.'
        )


def _map_reasoning(model_id: str, input: ModelGenerateInput) -> dict[str, Any] | None:
    if input.reasoning is None:
        return None
    if model_id in g4.THINKING_LEVELS:
        if input.reasoning.budget_tokens is not None:
            raise UnsupportedFeatureError(f"{model_id} uses thinking levels instead of token budgets.")
        effort = input.reasoning.effort
        if effort is None:
            return None
        g4.validate_settings(model_id, {"thinkingLevel": effort})
        return {"thinkingLevel": effort.upper() if model_id in g4.NEON_FAMILY else effort}
    if model_id in g4.CYBER_THINKING_LEVELS:
        if input.reasoning.budget_tokens is not None:
            raise UnsupportedFeatureError(f"{model_id} uses thinking levels instead of token budgets.")
        effort = input.reasoning.effort
        if effort is None:
            return None
        if effort not in g4.CYBER_THINKING_LEVELS[model_id]:
            raise UnsupportedFeatureError(f"{model_id} does not support thinking level {effort!r}.")
        return {"thinkingLevel": effort.upper()}
    if _is_gemini_3_model(model_id):
        if input.reasoning.budget_tokens is not None:
            raise UnsupportedFeatureError(
                'Provider "gemini" uses "reasoning.effort" for Gemini 3 models and does not support "reasoning.budgetTokens".'
            )
        if input.reasoning.effort == "none":
            raise UnsupportedFeatureError('Provider "gemini" does not support "reasoning.effort=none" for Gemini 3 models.')
        if input.reasoning.effort == "xhigh":
            raise UnsupportedFeatureError('Provider "gemini" does not support "reasoning.effort=xhigh".')
        if input.reasoning.effort == "max":
            raise UnsupportedFeatureError('Provider "gemini" does not support "reasoning.effort=max".')
        if input.reasoning.effort == "minimal" and (_is_gemini_3_pro_model(model_id) or model_id == "gemini-3.8-flash"):
            raise UnsupportedFeatureError(
                'Provider "gemini" does not support "reasoning.effort=minimal" for Gemini 3 Pro or Gemini 3.8 Flash models.'
            )
        return {"thinkingLevel": input.reasoning.effort} if input.reasoning.effort is not None else None
    if input.reasoning.effort is not None and is_later_gemini(model_id):
        # Unprofiled newer models use thinking levels; the provider validates the value.
        if input.reasoning.effort == "none":
            raise UnsupportedFeatureError(f'{model_id} does not support "reasoning.effort=none".')
        return {"thinkingLevel": input.reasoning.effort}
    if input.reasoning.effort is not None:
        raise UnsupportedFeatureError(
            'Provider "gemini" does not support "reasoning.effort" for models earlier than Gemini 3.'
        )
    return {"thinkingBudget": input.reasoning.budget_tokens} if input.reasoning.budget_tokens is not None else None


def _generation_config(model_id: str, input: ModelGenerateInput) -> dict[str, Any]:
    options = input.provider_options or {}
    raw = options.get("generationConfig") or options.get("generation_config") or {}
    if not isinstance(raw, dict):
        raise ValidationError("generationConfig must be an object.")
    config: dict[str, Any] = deepcopy(raw)
    config.update(drop_none({"temperature": input.temperature, "maxOutputTokens": input.max_tokens}))
    if input.reasoning is not None:
        config["thinkingConfig"] = _map_reasoning(model_id, input)
    if input.structured_output is not None and input.structured_output.mode == "native":
        config["responseMimeType"] = "application/json"
        config["responseJsonSchema"] = create_schema_adapter(input.structured_output.schema).json_schema()
    return drop_none(config)


def _gemini_speech_generation_config(
    *,
    provider: str,
    voice: str | None,
    provider_options: dict[str, Any] | None,
    unified_voice: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    remaining = deepcopy(provider_options or {})
    generation_config = deepcopy(dict(remaining.pop("generationConfig", {}) or {}))

    speech_config = deepcopy(dict(generation_config.get("speechConfig") or remaining.pop("speechConfig", {}) or {}))
    if voice:
        if "multiSpeakerVoiceConfig" in speech_config:
            raise ValidationError(
                f'Provider "{provider}" does not support passing both "voice" and provider_options["speechConfig"]["multiSpeakerVoiceConfig"].'
            )
        if unified_voice:
            voice_config = dict(speech_config.get("voiceConfig") or {})
            voice_config.pop("prebuiltVoiceConfig", None)
            voice_config["voice"] = voice
            speech_config["voiceConfig"] = voice_config
        else:
            speech_config["voiceConfig"] = {
                **dict(speech_config.get("voiceConfig") or {}),
                "prebuiltVoiceConfig": {
                    **dict((speech_config.get("voiceConfig") or {}).get("prebuiltVoiceConfig") or {}),
                    "voiceName": voice,
                },
            }
    if not speech_config:
        raise ValidationError(
            f'Provider "{provider}" requires a "voice" argument or provider_options["speechConfig"] for speech generation.'
        )

    generation_config["responseModalities"] = list(generation_config.get("responseModalities") or ["AUDIO"])
    if "AUDIO" not in generation_config["responseModalities"]:
        generation_config["responseModalities"].append("AUDIO")
    generation_config["speechConfig"] = speech_config
    return remaining, generation_config


def _extract_gemini_audio_part(
    payload: dict[str, Any],
    *,
    provider: str,
) -> tuple[bytes, str]:
    candidate = (payload.get("candidates") or [None])[0] or {}
    for part in ((candidate.get("content") or {}).get("parts") or []):
        inline = part.get("inlineData") or part.get("inline_data")
        if not isinstance(inline, dict) or not inline.get("data"):
            continue
        return (
            base64.b64decode(str(inline.get("data"))),
            str(inline.get("mimeType") or inline.get("mime_type") or "audio/pcm"),
        )
    raise ValidationError(f'Provider "{provider}" did not return audio data for speech generation.')


def _normalize_binary(data: bytes | bytearray | memoryview) -> bytes:
    if isinstance(data, memoryview):
        return data.tobytes()
    return bytes(data)


def _is_image_media_type(media_type: str | None) -> bool:
    return str(media_type or "").lower().startswith("image/")


def _is_audio_media_type(media_type: str | None) -> bool:
    return str(media_type or "").lower().startswith("audio/")


def _embedding_content_parts(value: EmbeddingContent) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"text": value}]
    if isinstance(value, list):
        return [_map_part(part) for part in value]
    return [_map_part(value)]


def _normalize_inline_media_part(part: dict[str, Any], *, provider: str) -> GeneratedMedia | None:
    inline = part.get("inlineData") or part.get("inline_data")
    if not isinstance(inline, dict) or not inline.get("data"):
        return None
    media_type = str(inline.get("mimeType") or inline.get("mime_type") or "application/octet-stream")
    return GeneratedMedia(
        provider=provider,
        b64_data=str(inline.get("data")),
        media_type=media_type,
        metadata=part,
    )


def _normalize_video_media(payload: dict[str, Any], *, provider: str) -> list[GeneratedMedia]:
    response = payload.get("response") if isinstance(payload.get("response"), dict) else payload
    generate_response: dict[str, Any] = {}
    if isinstance(response, dict):
        generate_response = response.get("generateVideoResponse") or response.get("generate_video_response") or response
    samples = (
        generate_response.get("generatedSamples")
        or generate_response.get("generated_samples")
        or generate_response.get("generatedVideos")
        or generate_response.get("generated_videos")
        or []
    )
    media: list[GeneratedMedia] = []
    for item in samples:
        if not isinstance(item, dict):
            continue
        video = item.get("video") if isinstance(item.get("video"), dict) else item
        uri = video.get("uri") or video.get("gcsUri") or video.get("fileUri") if isinstance(video, dict) else None
        b64_data = (
            video.get("bytesBase64Encoded")
            or video.get("videoBytes")
            or video.get("video_bytes")
            if isinstance(video, dict)
            else None
        )
        media.append(
            GeneratedMedia(
                provider=provider,
                b64_data=str(b64_data) if b64_data else None,
                url=str(uri) if uri else None,
                file_uri=str(uri) if isinstance(uri, str) and uri.startswith(("gs://", "files/")) else None,
                media_type=str(video.get("mimeType") or video.get("mime_type") or "video/mp4") if isinstance(video, dict) else "video/mp4",
                metadata=item,
            )
        )
    return media


def _part_thought_signature(part: dict[str, Any]) -> Any:
    return part.get("thoughtSignature") if part.get("thoughtSignature") is not None else part.get("thought_signature")


def _parse_timestamp_ms(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if not isinstance(value, str) or not value:
        return None
    try:
        normalized = value.replace("Z", "+00:00")
        return int(datetime.fromisoformat(normalized).timestamp() * 1000)
    except ValueError:
        return None


def _normalize_file_search_store(payload: dict[str, Any]) -> FileSearchStore:
    return FileSearchStore(
        name=str(payload.get("name") or ""),
        display_name=payload.get("displayName"),
        create_time=payload.get("createTime"),
        update_time=payload.get("updateTime"),
        metadata=dict(payload),
    )


def _normalize_file_search_document(payload: dict[str, Any]) -> FileSearchDocument:
    size_bytes = payload.get("sizeBytes")
    try:
        parsed_size = int(size_bytes) if size_bytes is not None else None
    except (TypeError, ValueError):
        parsed_size = None
    return FileSearchDocument(
        name=str(payload.get("name") or ""),
        display_name=payload.get("displayName"),
        custom_metadata=list(payload.get("customMetadata") or []),
        state=payload.get("state"),
        size_bytes=parsed_size,
        media_type=payload.get("mimeType"),
        create_time=payload.get("createTime"),
        update_time=payload.get("updateTime"),
        metadata=dict(payload),
    )


def _normalize_file_search_operation(payload: dict[str, Any]) -> FileSearchOperation:
    return FileSearchOperation(
        name=str(payload.get("name") or ""),
        done=bool(payload.get("done")),
        metadata=dict(payload.get("metadata") or {}),
        response=dict(payload.get("response") or {}) if isinstance(payload.get("response"), dict) else payload.get("response"),
        error=dict(payload.get("error") or {}) if isinstance(payload.get("error"), dict) else payload.get("error"),
        raw_response=payload,
    )


def _embedding_request_options(options: Any) -> dict[str, Any]:
    task_type = _provider_option_value(options, "task_type", "taskType")
    title = _provider_option_value(options, "title")
    output_dimensionality = _provider_option_value(options, "output_dimensionality", "outputDimensionality")
    auto_truncate = _provider_option_value(options, "auto_truncate", "autoTruncate")
    task_types = _provider_option_value(options, "task_types", "taskTypes")
    titles = _provider_option_value(options, "titles")
    return drop_none(
        {
            "task_type": task_type,
            "title": title,
            "output_dimensionality": output_dimensionality,
            "auto_truncate": auto_truncate,
            "task_types": task_types,
            "titles": titles,
        }
    )


def _build_messages_for_request(
    *,
    prompt: str | None = None,
    messages: list[ModelMessage] | None = None,
    system: str | None = None,
) -> list[ModelMessage]:
    if prompt is not None and messages is not None:
        raise ValidationError('Pass either "prompt" or "messages", but not both.')
    built = list(messages or [])
    if system:
        built.insert(0, ModelMessage(role="system", parts=[TextPart(text=system)]))
    if prompt:
        built.append(ModelMessage(role="user", parts=[TextPart(text=prompt)]))
    return built


def _normalize_gemini_file(payload: dict[str, Any], *, provider: str) -> ProviderFile:
    return ProviderFile(
        provider=provider,
        id=str(payload.get("name") or ""),
        filename=payload.get("displayName"),
        media_type=payload.get("mimeType"),
        size_bytes=payload.get("sizeBytes"),
        status=payload.get("state"),
        file_uri=payload.get("uri"),
        created_at=payload.get("createTime"),
        metadata=dict(payload),
    )


def _gemini_upload_allowed_suffixes(base_url: str) -> tuple[str, ...]:
    host = (urlparse(base_url).hostname or "").strip(".").lower()
    suffixes = ["googleapis.com"]
    if host and host != "googleapis.com" and not host.endswith(".googleapis.com"):
        suffixes.append(host)
    return tuple(suffixes)


def _gemini_auth_headers(client: Any) -> dict[str, str]:
    """Send the API key in a header so it stays out of URLs and access logs."""
    if not client.api_key or getattr(client, "provider", None) == "vertex" or getattr(client, "vertex", False):
        return {}
    return {"x-goog-api-key": client.api_key}


def _gemini_json_headers(client: Any) -> dict[str, str]:
    return {"content-type": "application/json", **_gemini_auth_headers(client)}


def _gemini_url_with_query(url: str, params: dict[str, Any] | None) -> str:
    query = urlencode(dict(params or {}))
    return f"{url}?{query}" if query else url


@dataclass(slots=True)
class GeminiFilesClient(FilesClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher

    def _json_url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _upload_url(self) -> str:
        return f"{self.base_url.replace('/v1beta', '')}/upload/v1beta/files"

    def _file_url(self, file_id: str) -> str:
        name = file_id.strip("/")
        path = f"/{name}" if name.startswith("files/") else f"/files/{name}"
        return self._json_url(path)

    async def upload(
        self,
        *,
        data: bytes | bytearray | memoryview,
        filename: str,
        media_type: str = "application/pdf",
        purpose: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderFile:
        del purpose
        raw = _normalize_binary(data)
        start_body: dict[str, Any] = {"file": {"display_name": filename}}
        if metadata:
            start_body["file"]["custom_metadata"] = metadata
        start = await self.fetch(
            self._upload_url(),
            headers={
                **_gemini_json_headers(self),
                "x-goog-upload-protocol": "resumable",
                "x-goog-upload-command": "start",
                "x-goog-upload-header-content-length": str(len(raw)),
                "x-goog-upload-header-content-type": media_type,
            },
            json_body=start_body,
            timeout_ms=None,
        )
        if start.status_code >= 400:
            raise ProviderHTTPError(
                f'Provider "{self.provider}" request failed with status {start.status_code}.',
                start.status_code,
                response_body=await start.text(),
                response_headers=_response_headers(start),
            )
        upload_url = start.headers.get("x-goog-upload-url") or start.headers.get("X-Goog-Upload-URL")
        if not upload_url:
            raise ValidationError('Provider "gemini" did not return an upload URL for the Files API.')
        safe_upload_url = validate_provider_url(
            str(upload_url),
            provider="gemini",
            purpose="upload",
            allowed_suffixes=_gemini_upload_allowed_suffixes(self.base_url),
        )
        finalize = await self.fetch(
            safe_upload_url,
            headers={
                "content-length": str(len(raw)),
                "x-goog-upload-offset": "0",
                "x-goog-upload-command": "upload, finalize",
            },
            json_body=None,
            body=raw,
            timeout_ms=None,
        )
        if finalize.status_code >= 400:
            raise ProviderHTTPError(
                f'Provider "{self.provider}" request failed with status {finalize.status_code}.',
                finalize.status_code,
                response_body=await finalize.text(),
                response_headers=_response_headers(finalize),
            )
        payload = await finalize.json()
        return _normalize_gemini_file(dict(payload.get("file") or payload), provider=self.provider)

    async def list(self) -> list[ProviderFile]:
        response = await self.fetch(
            self._json_url("/files"),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f'Provider "{self.provider}" request failed with status {response.status_code}.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        return [_normalize_gemini_file(dict(item), provider=self.provider) for item in payload.get("files") or []]

    async def get(self, file_id: str) -> ProviderFile:
        response = await self.fetch(
            self._file_url(file_id),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f'Provider "{self.provider}" request failed with status {response.status_code}.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_gemini_file(await response.json(), provider=self.provider)

    async def download(self, file_id: str) -> bytes:
        raise UnsupportedFeatureError(
            f'Provider "{self.provider}" does not support downloading uploaded files through the Files API.'
        )

    async def delete(self, file_id: str) -> bool:
        response = await self.fetch(
            self._file_url(file_id),
            method="DELETE",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f'Provider "{self.provider}" request failed with status {response.status_code}.',
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return True


@dataclass(slots=True)
class GeminiCountTokensClient(CountTokensClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher

    def _url(self, model_id: str) -> str:
        return f"{self.base_url}/models/{model_id}:countTokens"

    async def count(
        self,
        *,
        model_id: str,
        prompt: str | None = None,
        messages: list[ModelMessage] | None = None,
        system: str | None = None,
        tools: dict[str, Any] | None = None,
        provider_options: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> CountTokensResult:
        built_messages = _build_messages_for_request(prompt=prompt, messages=messages, system=system)
        request = drop_none(
            {
                "model": f"models/{model_id}",
                "contents": _map_messages(built_messages),
                "systemInstruction": _system_instruction(built_messages),
                "tools": _map_tools(tools, provider_options),
                **(_provider_options_without_mapped_tools(provider_options) or {}),
            }
        )
        response = await with_retry(
            lambda: self.fetch(
                self._url(model_id),
                method="POST",
                headers=_gemini_json_headers(self),
                json_body={"generateContentRequest": request},
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        return CountTokensResult(
            total_tokens=payload.get("totalTokens"),
            cached_content_token_count=payload.get("cachedContentTokenCount"),
            total_billable_characters=payload.get("totalBillableCharacters"),
            details=[
                TokenCountDetail(
                    modality=item.get("modality"),
                    token_count=item.get("tokenCount"),
                    billable_characters=item.get("billableCharacters"),
                    provider_metadata=dict(item),
                )
                for item in payload.get("promptTokensDetails") or []
                if isinstance(item, dict)
            ],
            raw_response=payload,
        )


@dataclass(slots=True)
class GeminiFileSearchStoresClient(FileSearchStoresClient):
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher

    def _json_url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _upload_url(self, store_name: str) -> str:
        return f"{self.base_url.replace('/v1beta', '')}/upload/v1beta/{store_name}:uploadToFileSearchStore"

    async def create(
        self,
        *,
        display_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FileSearchStore:
        body = dict(metadata or {})
        if display_name is not None:
            body["displayName"] = display_name
        response = await self.fetch(
            self._json_url("/fileSearchStores"),
            method="POST",
            headers=_gemini_json_headers(self),
            json_body=body or {},
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_file_search_store(await response.json())

    async def list(
        self,
        *,
        page_size: int | None = None,
        page_token: str | None = None,
    ) -> FileSearchStoreListResult:
        url = self._json_url("/fileSearchStores")
        params = []
        if page_size is not None:
            params.append(f"pageSize={page_size}")
        if page_token is not None:
            params.append(f"pageToken={page_token}")
        if params:
            url = f"{url}?{'&'.join(params)}"
        response = await self.fetch(
            url,
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        return FileSearchStoreListResult(
            stores=[_normalize_file_search_store(item) for item in payload.get("fileSearchStores") or []],
            next_page_token=payload.get("nextPageToken"),
            raw_response=payload,
        )

    async def get(self, name: str) -> FileSearchStore:
        response = await self.fetch(
            self._json_url(f"/{name}"),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_file_search_store(await response.json())

    async def update(
        self,
        name: str,
        *,
        display_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        expires_after: dict[str, Any] | None = None,
    ) -> FileSearchStore:
        del display_name, metadata, expires_after
        raise UnsupportedFeatureError('Provider "gemini" does not expose file search store update operations through this SDK.')

    async def delete(self, name: str, *, force: bool = False) -> bool:
        url = self._json_url(f"/{name}")
        if force:
            url = f"{url}?force=true"
        response = await self.fetch(
            url,
            method="DELETE",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return True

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
        raw = _normalize_binary(data)
        metadata_body = drop_none(
            {
                "displayName": display_name or filename,
                "customMetadata": deepcopy(custom_metadata),
                "chunkingConfig": deepcopy(chunking_config),
                "mimeType": media_type,
            }
        )
        start = await self.fetch(
            self._upload_url(file_search_store_name),
            method="POST",
            headers={
                **_gemini_json_headers(self),
                "x-goog-upload-protocol": "resumable",
                "x-goog-upload-command": "start",
                "x-goog-upload-header-content-length": str(len(raw)),
                **({"x-goog-upload-header-content-type": media_type} if media_type else {}),
            },
            json_body=metadata_body,
            timeout_ms=None,
        )
        if start.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {start.status_code}.",
                start.status_code,
                response_body=await start.text(),
                response_headers=_response_headers(start),
            )
        upload_url = start.headers.get("x-goog-upload-url") or start.headers.get("X-Goog-Upload-URL")
        if not upload_url:
            raise ValidationError('Provider "gemini" did not return an upload URL for File Search.')
        safe_upload_url = validate_provider_url(
            str(upload_url),
            provider="gemini",
            purpose="upload",
            allowed_suffixes=_gemini_upload_allowed_suffixes(self.base_url),
        )
        finalize = await self.fetch(
            safe_upload_url,
            method="POST",
            headers={
                "content-length": str(len(raw)),
                "x-goog-upload-offset": "0",
                "x-goog-upload-command": "upload, finalize",
            },
            json_body=None,
            body=raw,
            timeout_ms=None,
        )
        if finalize.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {finalize.status_code}.",
                finalize.status_code,
                response_body=await finalize.text(),
                response_headers=_response_headers(finalize),
            )
        return _normalize_file_search_operation(await finalize.json())

    async def import_file(
        self,
        *,
        file_search_store_name: str,
        file_name: str,
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchOperation:
        response = await self.fetch(
            self._json_url(f"/{file_search_store_name}:importFile"),
            method="POST",
            headers=_gemini_json_headers(self),
            json_body=drop_none(
                {
                    "fileName": file_name,
                    "customMetadata": deepcopy(custom_metadata),
                    "chunkingConfig": deepcopy(chunking_config),
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_file_search_operation(await response.json())

    async def list_documents(
        self,
        *,
        file_search_store_name: str,
        page_size: int | None = None,
        page_token: str | None = None,
    ) -> FileSearchDocumentListResult:
        url = self._json_url(f"/{file_search_store_name}/documents")
        params = []
        if page_size is not None:
            params.append(f"pageSize={page_size}")
        if page_token is not None:
            params.append(f"pageToken={page_token}")
        if params:
            url = f"{url}?{'&'.join(params)}"
        response = await self.fetch(
            url,
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        return FileSearchDocumentListResult(
            documents=[_normalize_file_search_document(item) for item in payload.get("documents") or []],
            next_page_token=payload.get("nextPageToken"),
            raw_response=payload,
        )

    async def get_document(self, name: str) -> FileSearchDocument:
        response = await self.fetch(
            self._json_url(f"/{name}"),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_file_search_document(await response.json())

    async def download_document(self, name: str) -> bytes:
        del name
        raise UnsupportedFeatureError('Provider "gemini" does not expose document download through the File Search API.')

    async def delete_document(self, name: str) -> bool:
        response = await self.fetch(
            self._json_url(f"/{name}"),
            method="DELETE",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return True

    async def update_document(
        self,
        name: str,
        *,
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchDocument:
        del name, custom_metadata, chunking_config
        raise UnsupportedFeatureError('Provider "gemini" does not expose file search document update operations through this SDK.')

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
        del file_search_store_name, query, filters, max_num_results, ranking_options, rewrite_query
        raise UnsupportedFeatureError('Provider "gemini" does not expose a standalone file search query endpoint through this SDK.')

    async def create_batch(
        self,
        *,
        file_search_store_name: str,
        file_names: builtins.list[str],
        custom_metadata: builtins.list[dict[str, Any]] | None = None,
        chunking_config: dict[str, Any] | None = None,
    ) -> FileSearchBatch:
        del file_search_store_name, file_names, custom_metadata, chunking_config
        raise UnsupportedFeatureError('Provider "gemini" does not expose OpenAI-style file search batch operations through this SDK.')

    async def get_batch(self, name: str) -> FileSearchBatch:
        del name
        raise UnsupportedFeatureError('Provider "gemini" does not expose OpenAI-style file search batch operations through this SDK.')

    async def cancel_batch(self, name: str) -> FileSearchBatch:
        del name
        raise UnsupportedFeatureError('Provider "gemini" does not expose OpenAI-style file search batch operations through this SDK.')

    async def list_batch_documents(
        self,
        *,
        name: str,
        page_size: int | None = None,
        page_token: str | None = None,
        state_filter: str | None = None,
    ) -> FileSearchDocumentListResult:
        del name, page_size, page_token, state_filter
        raise UnsupportedFeatureError('Provider "gemini" does not expose OpenAI-style file search batch operations through this SDK.')

    async def wait_batch(
        self,
        name: str,
        *,
        poll_interval_ms: int = 500,
        timeout_ms: int | None = None,
    ) -> FileSearchBatch:
        del name, poll_interval_ms, timeout_ms
        raise UnsupportedFeatureError('Provider "gemini" does not expose OpenAI-style file search batch operations through this SDK.')

    async def get_operation(self, name: str) -> FileSearchOperation:
        response = await self.fetch(
            self._json_url(f"/{name}"),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_file_search_operation(await response.json())

    async def wait_operation(
        self,
        name: str,
        *,
        poll_interval_ms: int = 500,
        timeout_ms: int | None = None,
    ) -> FileSearchOperation:
        deadline = None if timeout_ms is None else (asyncio.get_running_loop().time() + timeout_ms / 1000)
        while True:
            operation = await self.get_operation(name)
            if operation.done:
                return operation
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f'Waiting for file search operation "{name}" timed out.')
            await asyncio.sleep(max(poll_interval_ms, 1) / 1000)


def _gemini_realtime_url(base_url: str, provider_options: dict[str, Any] | None = None) -> str:
    override = (provider_options or {}).get("realtime_url")
    if isinstance(override, str) and override:
        return override
    parsed = urlparse(base_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    query = dict((provider_options or {}).get("realtime_query") or {})
    access_token = (provider_options or {}).get("access_token") or (provider_options or {}).get("accessToken")
    if access_token:
        query.setdefault("access_token", str(access_token))
    return urlunparse((scheme, parsed.netloc, "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent", "", urlencode(query), ""))


def _gemini_realtime_headers(provider_options: dict[str, Any] | None = None, api_key: str | None = None) -> dict[str, str]:
    options = provider_options or {}
    headers = dict(options.get("headers") or {})
    override = options.get("realtime_url")
    if (
        api_key
        and not (isinstance(override, str) and override)
        and not (options.get("access_token") or options.get("accessToken"))
        and "key" not in (options.get("realtime_query") or {})
        and not any(name.lower() == "x-goog-api-key" for name in headers)
    ):
        headers["x-goog-api-key"] = api_key
    return headers


def _gemini_realtime_tools(config: RealtimeSessionConfig) -> list[dict[str, Any]] | None:
    return _map_tools(config.tools, config.provider_options)


def _is_gemini_live_translate_model(model_id: str) -> bool:
    return model_id == g4.LIVE_TRANSLATE or model_id.strip().lower().startswith("gemini-3.5-live-translate")


def _gemini_realtime_provider_options(provider_options: dict[str, Any] | None) -> dict[str, Any] | None:
    remaining = _provider_options_without_mapped_tools(provider_options) or {}
    cleaned = {
        key: value
        for key, value in remaining.items()
        if key not in {"headers", "realtime_url", "realtime_query", "access_token", "accessToken"}
    }
    return cleaned or None


def _pop_gemini_generation_config(provider_options: dict[str, Any]) -> dict[str, Any]:
    raw = provider_options.pop("generationConfig", None)
    raw_snake = provider_options.pop("generation_config", None)
    if raw is not None and raw_snake is not None and raw != raw_snake:
        raise ValidationError('Provider "gemini" received conflicting generationConfig values.')
    generation_config = raw if raw is not None else raw_snake
    if generation_config is None:
        return {}
    if not isinstance(generation_config, dict):
        raise ValidationError('Provider "gemini" expects realtime generationConfig to be a dict.')
    return deepcopy(generation_config)


def _merge_gemini_translation_config(config: RealtimeSessionConfig, generation_config: dict[str, Any], model_id: str) -> None:
    raw = generation_config.pop("translation_config", None)
    raw_camel = generation_config.get("translationConfig")
    if raw is not None and raw_camel is not None and raw != raw_camel:
        raise ValidationError('Provider "gemini" received conflicting translationConfig values.')
    translation_config = raw_camel if raw_camel is not None else raw
    if translation_config is None:
        translation_config = {} if _is_gemini_live_translate_model(model_id) else None
    if translation_config is not None and not isinstance(translation_config, dict):
        raise ValidationError('Provider "gemini" expects realtime translationConfig to be a dict.')
    if translation_config is None:
        return
    translated = deepcopy(translation_config)
    typed_values = {
        "targetLanguageCode": config.translation_target_language_code,
        "echoTargetLanguage": config.translation_echo_target_language,
    }
    for key, value in typed_values.items():
        if value is None:
            continue
        existing = translated.get(key)
        if existing is not None and existing != value:
            raise ValidationError(f'Provider "gemini" received conflicting translationConfig.{key} values.')
        translated[key] = value
    generation_config["translationConfig"] = translated


def _validate_gemini_realtime_config(config: RealtimeSessionConfig, model_id: str) -> None:
    if model_id in g4.BIDI_LIVE:
        if config.tool_choice not in (None, "auto", "none"):
            raise UnsupportedFeatureError("Gemini 4 Live supports only auto and none tool choice.")
        if "tools" in (config.provider_options or {}):
            raise UnsupportedFeatureError("Use the session tools field for Gemini 4 Live.")
    if not _is_gemini_live_translate_model(model_id):
        if config.translation_target_language_code is not None or config.translation_echo_target_language is not None:
            raise UnsupportedFeatureError('Provider "gemini" only supports translation config for Live Translate models.')
        return
    if model_id == g4.LIVE_TRANSLATE:
        options = config.provider_options or {}
        if not config.translation_target_language_code:
            raise UnsupportedFeatureError("Gemini 4 Live Translate requires a target language.")
        if any(key in options for key in ("tools", "generationConfig", "generation_config")):
            raise UnsupportedFeatureError("Use translation session fields for Gemini 4 Live Translate.")
        translation = options.get("translationConfig", {})
        if not isinstance(translation, dict) or "sourceLanguageCode" in translation:
            raise UnsupportedFeatureError("Gemini 4 Live Translate detects the source language automatically.")
    elif config.instructions:
        raise UnsupportedFeatureError('Provider "gemini" does not support instructions for Live Translate models.')
    if config.tool_choice is not None:
        raise UnsupportedFeatureError('Provider "gemini" does not support tool_choice for Live Translate models.')
    if _gemini_realtime_tools(config):
        raise UnsupportedFeatureError('Provider "gemini" does not support tools for Live Translate models.')


def _gemini_realtime_generation_config(config: RealtimeSessionConfig, model_id: str) -> dict[str, Any]:
    provider_options = _gemini_realtime_provider_options(config.provider_options) or {}
    generation_config = _pop_gemini_generation_config(provider_options)
    if config.voice:
        generation_config.setdefault("speechConfig", {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": config.voice}}})
    response_modalities = generation_config.get("responseModalities")
    if model_id in g4.BIDI_LIVE:
        if response_modalities not in (None, ["AUDIO"]):
            raise UnsupportedFeatureError("Gemini 4 Live requires AUDIO response modality.")
        generation_config["responseModalities"] = ["AUDIO"]
        thinking = generation_config.get("thinkingConfig", generation_config.pop("thinking_config", {}))
        if not isinstance(thinking, dict) or {"thinkingBudget", "thinking_budget"}.intersection(thinking):
            raise UnsupportedFeatureError("Gemini 4 Live accepts thinking levels only.")
        level = thinking.get("thinkingLevel", thinking.pop("thinking_level", None))
        if level is not None:
            if str(level).lower() not in {"minimal", "low", "medium", "high"}:
                raise UnsupportedFeatureError("Unsupported Gemini 4 Live thinking level.")
            thinking["thinkingLevel"] = str(level).upper()
        if thinking.pop("include_thoughts", False):
            thinking["includeThoughts"] = True
        if thinking.get("includeThoughts") and thinking.get("thinkingLevel") not in {"LOW", "MEDIUM", "HIGH"}:
            raise UnsupportedFeatureError("Gemini 4 Live thought summaries require background thinking.")
        if thinking:
            generation_config["thinkingConfig"] = thinking
    if model_id == g4.LIVE_TRANSLATE and "translationConfig" in provider_options:
        generation_config["translationConfig"] = deepcopy(provider_options["translationConfig"])
    if model_id in {"gemini-3.8-live", "gemini-3.8-live-extended-thinking"}:
        if response_modalities is not None and response_modalities != ["AUDIO"]:
            raise ValidationError("Gemini 3.8 Live requires AUDIO response modality.")
        generation_config["responseModalities"] = ["AUDIO"]
        thinking = generation_config.get("thinkingConfig", generation_config.get("thinking_config", {}))
        if not isinstance(thinking, dict):
            raise ValidationError("Gemini Live thinkingConfig must be a dict.")
        level = thinking.get("thinkingLevel", thinking.get("thinking_level"))
        if level is not None and (model_id == "gemini-3.8-live" or str(level).lower() not in {"low", "medium", "high"}):
            raise UnsupportedFeatureError("Gemini 3.8 Live has no thinkingLevel; Extended Thinking accepts low, medium, high.")
    if _is_gemini_live_translate_model(model_id):
        if response_modalities is not None and response_modalities != ["AUDIO"]:
            raise ValidationError('Provider "gemini" Live Translate requires generationConfig.responseModalities=["AUDIO"].')
        generation_config["responseModalities"] = ["AUDIO"]
    else:
        generation_config.setdefault("responseModalities", ["AUDIO"] if config.output_audio_media_type else ["TEXT"])
    _merge_gemini_translation_config(config, generation_config, model_id)
    return generation_config


def _gemini_realtime_extra_provider_options(provider_options: dict[str, Any] | None) -> dict[str, Any]:
    remaining = _gemini_realtime_provider_options(provider_options) or {}
    remaining.pop("generationConfig", None)
    remaining.pop("generation_config", None)
    return remaining


def _gemini_realtime_setup(config: RealtimeSessionConfig, model_id: str) -> dict[str, Any]:
    _validate_gemini_realtime_config(config, model_id)
    payload: dict[str, Any] = {
        "model": f"models/{model_id}",
        "generationConfig": drop_none(_gemini_realtime_generation_config(config, model_id)),
        "tools": None if model_id in g4.BIDI_LIVE and config.tool_choice == "none" else _gemini_realtime_tools(config),
        "systemInstruction": {"parts": [{"text": config.instructions}]} if config.instructions else None,
        **_gemini_realtime_extra_provider_options(config.provider_options),
    }
    if model_id == g4.LIVE_TRANSCRIBE:
        if payload.get("systemInstruction") or payload.get("tools") or config.voice or config.tool_choice:
            raise UnsupportedFeatureError("Live Transcribe accepts audio without instructions, tools or a voice.")
        if payload["generationConfig"].get("responseModalities") != ["TEXT"]:
            raise ValidationError("Live Transcribe requires TEXT output.")
        payload.setdefault("inputAudioTranscription", {})
    if model_id == g4.LIVE_TRANSLATE:
        payload.pop("translationConfig", None)
    background = (payload["generationConfig"].get("thinkingConfig") or {}).get("thinkingLevel") in {"LOW", "MEDIUM", "HIGH"}
    if model_id == "gemini-3.8-live-extended-thinking" or (model_id in g4.BIDI_LIVE and background):
        for tool_group in payload.get("tools") or []:
            for declaration in tool_group.get("functionDeclarations", []):
                if declaration.get("behavior") not in {None, "NON_BLOCKING"}:
                    raise UnsupportedFeatureError("Gemini 3.8 Live Extended Thinking only supports NON_BLOCKING tools.")
                declaration["behavior"] = "NON_BLOCKING"
    if _is_gemini_live_translate_model(model_id) and model_id != g4.LIVE_TRANSLATE:
        payload.setdefault("inputAudioTranscription", {})
        payload.setdefault("outputAudioTranscription", {})
    return {"setup": drop_none(payload)}


def _gemini_realtime_build_audio(frame: AudioFrame, _config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = [
        {
            "realtimeInput": {
                "audio": {
                    "mimeType": frame.media_type,
                    "data": encode_audio_frame(frame),
                }
            }
        }
    ]
    if frame.is_final:
        payloads.append({"realtimeInput": {"audioStreamEnd": True}})
    return payloads


def _gemini_realtime_build_text(text: str, _config: RealtimeSessionConfig, model_id: str) -> list[dict[str, Any]]:
    if model_id == g4.LIVE_TRANSCRIBE:
        raise UnsupportedFeatureError("Live Transcribe accepts audio input only.")
    if _is_gemini_live_translate_model(model_id):
        raise UnsupportedFeatureError('Provider "gemini" Live Translate only supports audio input; text input is not supported.')
    return [
        {
            "clientContent": {
                "turns": [{"role": "user", "parts": [{"text": text}]}],
                "turnComplete": True,
            }
        }
    ]


def _gemini_realtime_build_tool_result(result: ToolExecutionResult, _config: RealtimeSessionConfig) -> list[dict[str, Any]]:
    return [
        {
            "toolResponse": {
                "functionResponses": [
                    {
                        "id": result.tool_call_id,
                        "name": result.tool_name,
                        "response": tool_result_payload(result),
                    }
                ]
            }
        }
    ]


def _gemini_realtime_build_update(config: RealtimeSessionConfig, model_id: str) -> list[dict[str, Any]]:
    if model_id in g4.BIDI_LIVE:
        return [_gemini_realtime_setup(config, model_id)]
    raise UnsupportedFeatureError(
        "Gemini realtime configuration cannot change on an open connection; create a new session."
    )


def _gemini_realtime_live_connect_constraints(config: RealtimeSessionConfig, model_id: str) -> dict[str, Any] | None:
    provider_options = config.provider_options or {}
    raw = provider_options.get("liveConnectConstraints") or provider_options.get("live_connect_constraints")
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValidationError('Provider "gemini" expects liveConnectConstraints to be a dict.')
        return deepcopy(raw)
    if not _is_gemini_live_translate_model(model_id):
        return None
    _validate_gemini_realtime_config(config, model_id)
    live_config = drop_none(_gemini_realtime_generation_config(config, model_id))
    live_config.setdefault("inputAudioTranscription", {})
    live_config.setdefault("outputAudioTranscription", {})
    return {
        "model": model_id,
        "config": live_config,
    }


def _gemini_realtime_parse_event(payload: dict[str, Any], *, background: bool = False) -> list[Any]:
    if "setupComplete" in payload or "setup_complete" in payload:
        return []
    if background and not (payload.get("serverContent") or payload.get("server_content")) and (
        payload.get("interactionStatus") or payload.get("interaction_status")
    ) == "IDLE":
        remaining = {key: value for key, value in payload.items() if key not in {"interactionStatus", "interaction_status"}}
        return [*_gemini_realtime_parse_event(remaining), RealtimeResponseCompletedEvent(reason="interaction-idle", provider_metadata=payload)]
    if isinstance(payload.get("serverContent") or payload.get("server_content"), dict):
        content = payload.get("serverContent") or payload.get("server_content") or {}
        model_turn = dict(content.get("modelTurn") or content.get("model_turn") or {})
        parts = list(model_turn.get("parts") or [])
        events: list[Any] = []
        for part in parts:
            if isinstance(part, dict) and part.get("text"):
                events.append(
                    RealtimeTextDeltaEvent(
                        text_delta=str(part.get("text") or ""),
                        provider_metadata=payload,
                    )
                )
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                audio = base64.b64decode(str(inline.get("data")))
                events.append(
                    RealtimeAudioOutputEvent(
                        audio=audio,
                        media_type=str(inline.get("mimeType") or inline.get("mime_type") or "audio/pcm"),
                        provider_metadata=payload,
                    )
                )
            if isinstance(part, dict) and part.get("functionCall"):
                call = dict(part.get("functionCall") or {})
                events.append(
                    RealtimeToolCallEvent(
                        tool_call=ToolCall(
                            id=str(call.get("id") or f'{call.get("name", "")}-0'),
                            name=str(call.get("name") or ""),
                            input=call.get("args") or {},
                        )
                    )
                )
        input_transcription = content.get("inputTranscription") or content.get("input_transcription")
        if isinstance(input_transcription, dict) and input_transcription.get("text"):
            events.append(
                RealtimeTranscriptEvent(
                    text=str(input_transcription.get("text") or ""),
                    role="user",
                    is_final=bool(content.get("turnComplete") or content.get("turn_complete")),
                    provider_metadata=payload,
                )
            )
        output_transcription = content.get("outputTranscription") or content.get("output_transcription")
        if isinstance(output_transcription, dict) and output_transcription.get("text"):
            events.append(
                RealtimeTranscriptEvent(
                    text=str(output_transcription.get("text") or ""),
                    role="assistant",
                    is_final=bool(content.get("turnComplete") or content.get("turn_complete")),
                    provider_metadata=payload,
                )
            )
        status = content.get("interactionStatus") or content.get("interaction_status") or payload.get("interactionStatus") or payload.get("interaction_status")
        if background and status == "IDLE":
            events.append(RealtimeResponseCompletedEvent(reason="interaction-idle", provider_metadata=payload))
        if not background and status != "IN_PROGRESS" and (content.get("generationComplete") or content.get("generation_complete")):
            events.append(RealtimeResponseCompletedEvent(reason="generation-complete", provider_metadata=payload))
        if not background and status != "IN_PROGRESS" and (content.get("turnComplete") or content.get("turn_complete") or status == "IDLE"):
            events.append(RealtimeResponseCompletedEvent(reason="turn-complete", provider_metadata=payload))
        remaining = {key: value for key, value in payload.items() if key not in {"serverContent", "server_content"}}
        events.extend(_gemini_realtime_parse_event(remaining))
        return events
    tool_call = payload.get("toolCall") or payload.get("tool_call")
    if isinstance(tool_call, dict):
        calls = tool_call.get("functionCalls") or tool_call.get("function_calls") or [tool_call]
        return [
            RealtimeToolCallEvent(
                tool_call=ToolCall(
                    id=str(call.get("id") or f'{call.get("name", "")}-0'),
                    name=str(call.get("name") or ""),
                    input=call.get("args") or {},
                    provider_metadata={
                        "gemini_realtime": True,
                        **({"thought_signature": _part_thought_signature(call)}
                           if _part_thought_signature(call) is not None else {}),
                    },
                )
            )
            for call in calls
            if isinstance(call, dict)
        ]
    session_resumption = payload.get("sessionResumptionUpdate") or payload.get("session_resumption_update")
    if isinstance(session_resumption, dict):
        return [
            RealtimeSessionResumptionEvent(
                new_handle=session_resumption.get("newHandle") or session_resumption.get("new_handle"),
                resumable=session_resumption.get("resumable"),
                provider_metadata=payload,
            )
        ]
    go_away = payload.get("goAway") or payload.get("go_away")
    if isinstance(go_away, dict):
        return [
            RealtimeGoAwayEvent(
                time_left_ms=go_away.get("timeLeftMs") or go_away.get("time_left_ms"),
                provider_metadata=payload,
            )
        ]
    if isinstance(payload.get("error"), dict):
        return [RealtimeSessionEndedEvent(reason="error", provider_metadata=payload)]
    return []


def _parse_assistant_message(candidate: dict[str, Any] | None, *, long_decode: bool = False) -> ModelMessage:
    parts: list[ContentPart] = []
    for index, part in enumerate(((candidate or {}).get("content") or {}).get("parts", [])):
        if part.get("thought") is True:
            continue
        if part.get("text"):
            signature = _part_thought_signature(part) if long_decode else None
            parts.append(TextPart(text=part["text"], provider_metadata={"thought_signature": signature} if signature else {}))
        elif part.get("executableCode") or part.get("executable_code"):
            code = part.get("executableCode") or part.get("executable_code") or {}
            parts.append(
                GeneratedCodePart(
                    code=str(code.get("code") or ""),
                    language=code.get("language"),
                )
            )
        elif part.get("codeExecutionResult") or part.get("code_execution_result"):
            result = part.get("codeExecutionResult") or part.get("code_execution_result") or {}
            parts.append(
                CodeExecutionResultPart(
                    output=str(result.get("output") or ""),
                    outcome=result.get("outcome"),
                )
            )
        elif part.get("inlineData") or part.get("inline_data"):
            media = _normalize_inline_media_part(part, provider="gemini")
            if media is None:
                continue
            if _is_image_media_type(media.media_type):
                parts.append(
                    ImagePart(
                        image=media.b64_data or "",
                        media_type=media.media_type,
                        provider_metadata=dict(part),
                    )
                )
            else:
                parts.append(
                    FilePart(
                        data=media.b64_data,
                        media_type=media.media_type,
                        provider_metadata=dict(part),
                    )
                )
        elif part.get("functionCall"):
            call = part["functionCall"]
            provider_metadata: dict[str, Any] = {}
            thought_signature = _part_thought_signature(part)
            if thought_signature is not None:
                provider_metadata["thought_signature"] = thought_signature
            parts.append(
                ToolCallPart(
                    tool_call=ToolCall(
                        id=str(call.get("id") or f'{call["name"]}-{index}'),
                        name=call["name"],
                        input=call.get("args") or {},
                        provider_metadata=provider_metadata,
                    )
                )
            )
    return ModelMessage(role="assistant", parts=parts)


@dataclass(slots=True)
class _Grounding:
    sources: list[GroundingSource] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    supports: list[GroundingSupport] = field(default_factory=list)
    search_entry_point: dict[str, Any] | None = None


def _grounding_source(chunk: dict[str, Any]) -> GroundingSource | None:
    for kind in ("web", "retrievedContext", "maps"):
        data = chunk.get(kind)
        if not isinstance(data, dict):
            continue
        url = data.get("uri") or data.get("url") or data.get("fileUri")
        if isinstance(url, str) and url:
            return GroundingSource(
                url=url,
                title=data.get("title") or data.get("displayName"),
                snippet=data.get("text") or data.get("snippet"),
                kind=kind,
                provider_metadata=data,
            )
    return None


def _extract_grounding(candidates: list[dict[str, Any]]) -> _Grounding:
    result = _Grounding()
    source_by_url: dict[str, int] = {}
    offset = 0
    for candidate in candidates:
        metadata = candidate.get("groundingMetadata") or {}
        queries = metadata.get("webSearchQueries") or metadata.get("searchQueries") or []
        result.queries.extend(query for query in queries if isinstance(query, str) and query)
        entry_point = metadata.get("searchEntryPoint")
        if isinstance(entry_point, dict):
            result.search_entry_point = dict(entry_point)

        # Chunk indices restart for each generateContent request. A missing URL or
        # a duplicate chunk must not shift subsequent citations to another source.
        chunk_indices: dict[int, int] = {}
        for index, chunk in enumerate(metadata.get("groundingChunks") or []):
            source = _grounding_source(chunk) if isinstance(chunk, dict) else None
            if source is None:
                continue
            if source.url not in source_by_url:
                source_by_url[source.url] = len(result.sources)
                result.sources.append(source)
            chunk_indices[index] = source_by_url[source.url]

        # Gemini offsets are byte positions within a part. The SDK exposes the
        # concatenated visible text and retains original positions in provider_metadata.
        part_offsets: dict[int, int] = {}
        for index, part in enumerate((candidate.get("content") or {}).get("parts") or []):
            if part.get("thought") is True:
                continue
            part_offsets[index] = offset
            offset += len((part.get("text") or "").encode("utf-8"))

        for item in metadata.get("groundingSupports") or []:
            if not isinstance(item, dict):
                continue
            segment = item.get("segment") or {}
            base = part_offsets.get(segment.get("partIndex", 0))
            start, end = segment.get("startIndex"), segment.get("endIndex")
            indices = [
                chunk_indices[i] for i in item.get("groundingChunkIndices") or []
                if isinstance(i, int) and i in chunk_indices
            ]
            result.supports.append(GroundingSupport(
                start_index=base + start if base is not None and isinstance(start, int) else None,
                end_index=base + end if base is not None and isinstance(end, int) else None,
                segment_text=segment.get("text"),
                source_indices=list(dict.fromkeys(indices)),
                provider_metadata=item,
            ))
    return result


def _content_sender(self: Any, input: ModelGenerateInput | GroundedModelGenerateInput, body: dict[str, Any], *, stream: bool):
    url = self._url("streamGenerateContent?alt=sse" if stream else "generateContent")

    async def send(continuation: str | None = None) -> ResponseLike:
        if self.provider == "vertex" and self.model_id in g4.NEON_FAMILY and urlparse(url).path.startswith("/v1/"):
            limit = (body.get("generationConfig") or {}).get("maxOutputTokens", 0)
            if limit > g4.MAX_SEGMENT_TOKENS or continuation is not None or "continuationToken" in body:
                name = "Gemini 4 Neon" if self.model_id == g4.NEON else "Gemini Helium"
                raise ConfigurationError(f"Vertex {name} long decodes require API version v1beta1.")
        response = await with_retry(
            lambda: self.fetch(
                url, headers=_gemini_json_headers(self),
                json_body={**body, "continuationToken": continuation} if continuation else body,
                timeout_ms=input.timeout_ms, stream=stream,
            ),
            max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms or 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.",
                                    response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return response

    return send


def _gemini_finish_reason(
    payload: dict[str, Any], candidate: dict[str, Any] | None, *, has_tool_calls: bool,
) -> tuple[FinishReason | None, str | None]:
    reason = candidate.get("finishReason") if candidate else None
    if not reason:
        feedback = payload.get("promptFeedback") or payload.get("prompt_feedback") or {}
        blocked = feedback.get("blockReason") or feedback.get("block_reason")
        if blocked and blocked != "BLOCK_REASON_UNSPECIFIED":
            return "content-filter", blocked
        return None, reason
    return _resolve_finish_reason(reason, has_tool_calls=has_tool_calls), reason


def _content_usage(usage: dict[str, Any] | None) -> TokenUsage | None:
    if not usage:
        return None
    # Gemini counts thinking and tool-use prompt tokens only in the total.
    reasoning = token_count(usage.get("thoughtsTokenCount"))
    input_tokens = add_tokens(usage.get("promptTokenCount"), token_count(usage.get("toolUsePromptTokenCount")))
    output_tokens = add_tokens(usage.get("candidatesTokenCount"), reasoning)
    return TokenUsage(
        input_tokens=input_tokens, output_tokens=output_tokens,
        total_tokens=usage.get("totalTokenCount", (input_tokens or 0) + (output_tokens or 0)),
        cached_input_tokens=token_count(usage.get("cachedContentTokenCount")),
        reasoning_tokens=reasoning,
    )


def _result_usage(usage: dict[str, Any]) -> TokenUsage | None:
    result = _content_usage(usage)
    if result is not None and not result.total_tokens:
        result.total_tokens = (result.input_tokens or 0) + (result.output_tokens or 0)
    return result


@dataclass(slots=True)
class GeminiLanguageModel(LanguageModel):
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    capabilities: ModelCapabilities = field(default_factory=lambda: GEMINI_CAPABILITIES)

    def _url(self, action: str) -> str:
        return f"{self.base_url}/models/{self.model_id}:{action}"

    def __post_init__(self) -> None:
        if media_profile(self.model_id, self.provider) in g4.REALTIME_ONLY:
            raise UnsupportedFeatureError(f"{self.model_id} requires a realtime model.")
        if self.model_id in g4.THINKING_LEVELS:
            self.capabilities = replace(self.capabilities, embeddings=False, parallel_tool_calls=self.model_id in g4.NEON_FAMILY)

    def _body(self, input: ModelGenerateInput) -> dict[str, Any]:
        validate_message_parts(self, input.messages)
        _validate_latest_gemini_request(self.provider, self.model_id, input)
        options = _provider_options_without_mapped_tools(input.provider_options) or {}
        options.pop("generation_config", None)
        return drop_none({
            "contents": _map_messages(input.messages, self.model_id),
            "systemInstruction": _system_instruction(input.messages),
            "tools": _map_tools(input.tools, input.provider_options),
            "toolConfig": _map_tool_config(input.tools, input.tool_choice),
            **options,
            "generationConfig": _generation_config(self.model_id, input) or None,
        })

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        send = _content_sender(self, input, self._body(input), stream=False)
        payload = await g4.generate_content(send, model_id=self.model_id) if self.model_id in g4.LONG_DECODE else await (await send()).json()
        candidate = (payload.get("candidates") or [None])[0]
        assistant_message = _parse_assistant_message(candidate, long_decode=self.model_id in g4.LONG_DECODE)
        usage = payload.get("usageMetadata") or {}
        finish_reason, provider_finish_reason = _gemini_finish_reason(
            payload, candidate, has_tool_calls=any(isinstance(part, ToolCallPart) for part in assistant_message.parts),
        )
        return GenerateResult(
            messages=[assistant_message],
            text="".join(part.text for part in assistant_message.parts if part.type == "text"),
            finish_reason=finish_reason,
            provider_finish_reason=provider_finish_reason,
            usage=_result_usage(usage),
            raw_response=payload,
        )

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        send = _content_sender(self, input, self._body(input), stream=True)
        response = await send()

        async def json_chunks() -> AsyncGenerator[dict[str, Any], None]:
            async with g4.response_events(response) as frames:
                async for event in frames:
                    yield decode_sse_json(event.data)

        async def generator() -> AsyncIterable[StreamEvent]:
            chunks = g4.stream_content(response, send) if self.model_id in g4.LONG_DECODE else json_chunks()
            part_offset = 0
            finished = has_tool_calls = False
            async with aclosing(chunks) as source:
                async for payload in source:
                    if "segmentContinuationToken" in payload:
                        yield StreamProviderDataEvent(provider=self.provider, data={
                            "type": "generate-content-continuation", "continuationToken": payload["segmentContinuationToken"],
                        })
                        continue
                    candidate = (payload.get("candidates") or [None])[0]
                    parts = ((candidate or {}).get("content") or {}).get("parts", [])
                    for part_index, part in enumerate(parts, start=part_offset):
                        if part.get("thought") is True:
                            continue
                        if part.get("text"):
                            signature = _part_thought_signature(part) if self.model_id in g4.LONG_DECODE else None
                            yield StreamTextDeltaEvent(text_delta=part["text"], provider_metadata={"thought_signature": signature} if signature else {})
                        if part.get("functionCall"):
                            call = part["functionCall"]
                            has_tool_calls = True
                            provider_metadata: dict[str, Any] = {}
                            thought_signature = _part_thought_signature(part)
                            if thought_signature is not None:
                                provider_metadata["thought_signature"] = thought_signature
                            yield StreamToolCallEvent(
                                tool_call=ToolCall(
                                    id=str(call.get("id") or f'{call["name"]}-{part_index}'),
                                    name=call["name"],
                                    input=call.get("args") or {},
                                    provider_metadata=provider_metadata,
                                )
                            )
                    part_offset += len(parts)
                    finish_reason, provider_finish_reason = _gemini_finish_reason(payload, candidate, has_tool_calls=has_tool_calls)
                    if provider_finish_reason:
                        finished = True
                        yield StreamFinishEvent(
                            finish_reason=finish_reason,
                            provider_finish_reason=provider_finish_reason,
                            usage=_content_usage(payload.get("usageMetadata")),
                        )
            if not finished:
                raise truncated_stream_error(self.provider)

        return generator()


@dataclass(slots=True)
class GeminiSpeechModel(SpeechModel):
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    capabilities: ModelCapabilities = field(default_factory=lambda: GEMINI_SPEECH_CAPABILITIES)

    def __post_init__(self) -> None:
        if media_profile(self.model_id, self.provider) in {*g4.THINKING_LEVELS, *g4.REALTIME_ONLY}:
            raise UnsupportedFeatureError(f"{self.model_id} has no dedicated speech or transcription route.")

    def _url(self, action: str) -> str:
        return f"{self.base_url}/models/{self.model_id}:{action}"

    async def generate_speech(
        self,
        *,
        input: str,
        voice: str | None = None,
        provider_options: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> SpeechOutput:
        remaining_options, generation_config = _gemini_speech_generation_config(
            provider=self.provider,
            voice=voice or "Kore",
            provider_options=provider_options,
            unified_voice=self.provider == "gemini" and uses_unified_voice(self.model_id),
        )
        response = await with_retry(
            lambda: self.fetch(
                self._url("generateContent"),
                headers=_gemini_json_headers(self),
                json_body=drop_none({
                    "contents": [{"role": "user", "parts": [{"text": input}]}],
                    "generationConfig": generation_config,
                    **remaining_options,
                }),
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        audio, media_type = _extract_gemini_audio_part(payload, provider=self.provider)
        return SpeechOutput(audio=audio, media_type=media_type, raw_response=payload)


def _transcribe_body(audio: AudioInput, prompt: str | None, language: str | None,
                     provider_options: dict[str, Any] | None) -> dict[str, Any]:
    if prompt is not None:
        raise ValidationError("Transcribe accepts audio only; use customVocabulary for speech biasing.")
    body = deepcopy(provider_options or {})
    if any(key in body for key in ("contents", "systemInstruction", "tools", "toolConfig")):
        raise ValidationError("Transcribe does not accept content overrides, system instructions or tools.")
    config = body.setdefault("generationConfig", {})
    if not isinstance(config, dict):
        raise ValidationError("generationConfig must be an object.")
    transcription = config.setdefault("audioTranscriptionConfig", {})
    if not isinstance(transcription, dict):
        raise ValidationError("audioTranscriptionConfig must be an object.")
    if language:
        transcription["languageCodes"] = [language]
    encoded = audio.data if isinstance(audio.data, str) else base64.b64encode(bytes(audio.data)).decode("ascii")
    body["contents"] = [{"role": "user", "parts": [
        {"inlineData": {"mimeType": audio.media_type, "data": encoded}},
    ]}]
    return body


def _transcribe_output(payload: dict[str, Any]) -> TranscriptionOutput:
    candidate = (payload.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(
        str(part.get("text") or (part.get("audioTranscription") or {}).get("text") or "")
        for part in parts if isinstance(part, dict) and not part.get("thought")
    )
    if not text.strip():
        raise ValidationError("Transcribe returned no transcript.")
    return TranscriptionOutput(text=text, raw_response=payload)

def _live_transcripts(payload: dict[str, Any], events: list[Any]) -> list[Any]:
    content = payload.get("serverContent") or payload.get("server_content") or {}
    # Transcribe finalizes utterances independently of conversation turns.
    for event in events:
        if isinstance(event, RealtimeTranscriptEvent) and event.role == "user":
            event.is_final = True
    interim = content.get("interimInputTranscription") or content.get("interim_input_transcription")
    if isinstance(interim, dict) and interim.get("text"):
        events.insert(0, RealtimeTranscriptEvent(text=str(interim["text"]), role="user", is_final=False, provider_metadata=payload))
    return events

@dataclass(slots=True)
class GeminiTranscriptionModel(TranscriptionModel):
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    capabilities: ModelCapabilities = field(default_factory=lambda: GEMINI_TRANSCRIPTION_CAPABILITIES)

    def __post_init__(self) -> None:
        if media_profile(self.model_id, self.provider) in {*g4.THINKING_LEVELS, *g4.REALTIME_ONLY}:
            raise UnsupportedFeatureError(f"{self.model_id} has no dedicated speech or transcription route.")

    def _url(self, action: str) -> str:
        return f"{self.base_url}/models/{self.model_id}:{action}"

    async def transcribe(
        self,
        *,
        audio: AudioInput,
        prompt: str | None = None,
        language: str | None = None,
        provider_options: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> TranscriptionOutput:
        if media_profile(self.model_id, self.provider) == g4.TRANSCRIBE:
            body = _transcribe_body(audio, prompt, language, provider_options)
        else:
            prompt_text = prompt or "Transcribe the provided audio."
            if language:
                prompt_text = f"{prompt_text} Use language code {language}."
            audio_data = audio.data
            if isinstance(audio_data, str):
                encoded_audio = audio_data
            elif isinstance(audio_data, memoryview):
                encoded_audio = base64.b64encode(audio_data.tobytes()).decode("ascii")
            else:
                encoded_audio = base64.b64encode(bytes(audio_data)).decode("ascii")
            body = drop_none(
                {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {"text": prompt_text},
                                {"inlineData": {"mimeType": audio.media_type, "data": encoded_audio}},
                            ],
                        }
                    ],
                    **dict(provider_options or {}),
                }
            )
        response = await with_retry(
            lambda: self.fetch(
                self._url("generateContent"),
                headers=_gemini_json_headers(self),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        if media_profile(self.model_id, self.provider) == g4.TRANSCRIBE:
            return _transcribe_output(payload)
        candidate = (payload.get("candidates") or [None])[0] or {}
        parts = ((candidate.get("content") or {}).get("parts") or [])
        text = "".join(str(part.get("text") or "") for part in parts if isinstance(part, dict))
        return TranscriptionOutput(text=text, raw_response=payload)


@dataclass(slots=True)
class GeminiGroundedLanguageModel(GroundedLanguageModel):
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    capabilities: ModelCapabilities = field(default_factory=lambda: GEMINI_GROUNDED_CAPABILITIES)

    def __post_init__(self) -> None:
        if media_profile(self.model_id, self.provider) in g4.REALTIME_ONLY:
            raise UnsupportedFeatureError(f"{self.model_id} requires a realtime model.")

    def _url(self, action: str) -> str:
        return f"{self.base_url}/models/{self.model_id}:{action}"

    def _grounding_options(self, options: dict[str, Any] | None) -> tuple[dict[str, Any] | None, bool]:
        return options, True

    async def generate(self, input: GroundedModelGenerateInput) -> GroundedGenerateResult:
        _validate_latest_gemini_request(self.provider, self.model_id, input)
        options, default_search = self._grounding_options(input.provider_options)
        model_input = ModelGenerateInput(
            messages=input.messages, temperature=input.temperature, reasoning=input.reasoning,
            max_tokens=input.max_tokens, provider_options=options,
        )
        remaining = _provider_options_without_mapped_tools(options) or {}
        remaining.pop("generation_config", None)
        body = drop_none({
            "contents": _map_messages(input.messages, self.model_id),
            "systemInstruction": _system_instruction(input.messages),
            "tools": _map_tools(None, options, force_google_search=default_search),
            **remaining,
            "generationConfig": _generation_config(self.model_id, model_input),
        })
        send = _content_sender(self, input, body, stream=False)
        long_decode = self.model_id in g4.LONG_DECODE
        grounding_candidates: list[dict[str, Any]] = []
        payload = await g4.generate_content(send, model_id=self.model_id, grounding_candidates=grounding_candidates) if long_decode else await (await send()).json()
        candidate = (payload.get("candidates") or [None])[0]
        assistant_message = _parse_assistant_message(candidate, long_decode=long_decode)
        grounding = _extract_grounding(grounding_candidates or [candidate or {}])
        usage = payload.get("usageMetadata") or {}
        finish_reason, provider_finish_reason = _gemini_finish_reason(
            payload, candidate, has_tool_calls=any(isinstance(part, ToolCallPart) for part in assistant_message.parts),
        )
        return GroundedGenerateResult(
            messages=[assistant_message],
            text="".join(part.text for part in assistant_message.parts if part.type == "text"),
            finish_reason=finish_reason,
            provider_finish_reason=provider_finish_reason,
            usage=_result_usage(usage),
            raw_response=payload,
            sources=grounding.sources,
            queries=grounding.queries,
            supports=grounding.supports,
            search_entry_point=grounding.search_entry_point,
        )


@dataclass(slots=True)
class GeminiEmbeddingModel(EmbeddingModel):
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    capabilities: ModelCapabilities = field(default_factory=lambda: GEMINI_CAPABILITIES)

    def __post_init__(self) -> None:
        if media_profile(self.model_id, self.provider) in {*g4.THINKING_LEVELS, *g4.REALTIME_ONLY}:
            raise UnsupportedFeatureError(f"{self.model_id} has no embedding route.")

    async def embed(self, values: list[EmbeddingContent], options: Any = None) -> EmbedResult:
        config = _embedding_request_options(options)
        task_type = config.get("task_type")
        title = config.get("title")
        output_dimensionality = config.get("output_dimensionality")
        task_types = config.get("task_types")
        titles = config.get("titles")

        if len(values) == 1:
            response = await with_retry(
                lambda: self.fetch(
                    f"{self.base_url}/models/{self.model_id}:embedContent",
                    headers=_gemini_json_headers(self),
                    json_body=drop_none(
                        {
                            "content": {"parts": _embedding_content_parts(values[0])},
                            "taskType": task_type,
                            "title": title,
                            "outputDimensionality": output_dimensionality,
                        }
                    ),
                    timeout_ms=_provider_option_value(options, "timeout_ms", "timeoutMs"),
                ),
                max_retries=_provider_option_value(options, "max_retries", "maxRetries") or 0,
                retry_backoff_ms=_provider_option_value(options, "retry_backoff_ms", "retryBackoffMs") or 250,
            )
            if response.status_code >= 400:
                raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
            payload = await response.json()
            return EmbedResult(embeddings=[payload["embedding"]["values"]], raw_response=payload)

        requests = []
        for index, value in enumerate(values):
            requests.append(
                drop_none(
                    {
                        "model": f"models/{self.model_id}",
                        "content": {"parts": _embedding_content_parts(value)},
                        "taskType": task_types[index] if isinstance(task_types, list) and index < len(task_types) else task_type,
                        "title": titles[index] if isinstance(titles, list) and index < len(titles) else title,
                        "outputDimensionality": output_dimensionality,
                    }
                )
            )
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/models/{self.model_id}:batchEmbedContents",
                headers=_gemini_json_headers(self),
                json_body={"requests": requests},
                timeout_ms=_provider_option_value(options, "timeout_ms", "timeoutMs"),
            ),
            max_retries=_provider_option_value(options, "max_retries", "maxRetries") or 0,
            retry_backoff_ms=_provider_option_value(options, "retry_backoff_ms", "retryBackoffMs") or 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        payload = await response.json()
        return EmbedResult(embeddings=[item["values"] for item in payload.get("embeddings") or []], raw_response=payload)


def _reject_imagen(model_id: str) -> None:
    raise UnsupportedFeatureError(
        f'Imagen model "{model_id}" is retired upstream. Use a Gemini image model such as '
        '"gemini-3.1-flash-lite-image" or "gemini-nano-banana-3".'
    )


@dataclass(slots=True)
class GeminiImagesClient(ImagesClient):
    provider: str
    api_key: str | None = field(repr=False)
    base_url: str
    fetch: Fetcher
    vertex: bool = False

    def _url(self, model: str, action: str) -> str:
        if self.vertex:
            return f"{self.base_url}/publishers/google/models/{model}:{action}"
        return f"{self.base_url}/models/{model}:{action}"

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
        del quality, output_format, moderation, user
        model_id = model or "gemini-3.1-flash-lite-image"
        if model_id.startswith("imagen-"):
            _reject_imagen(model_id)
        generation_config = deepcopy((extra_body or {}).get("generationConfig") or {})
        if media_profile(model_id, self.provider) == "gemini-nano-banana-3" and background:
            generation_config.setdefault("imageConfig", {})["background"] = background.upper()
        generation_config.setdefault("responseModalities", ["IMAGE"])
        if size:
            generation_config.setdefault("imageConfig", {})["imageSize"] = size
        response = await self.fetch(
            self._url(model_id, "generateContent"),
            headers=_gemini_json_headers(self),
            json_body=drop_none(
                {
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": generation_config,
                    **{key: value for key, value in dict(extra_body or {}).items() if key not in {"generationConfig", "parameters", "instance"}},
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"{self.provider} request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return self._normalize_images(await response.json())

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
        del image_filenames, mask_filename, quality, output_format, moderation, user
        model_id = model or "gemini-3.1-flash-lite-image"
        if model_id.startswith("imagen-"):
            _reject_imagen(model_id)
        images = image if isinstance(image, list) else [image]
        media_types = image_media_type if isinstance(image_media_type, list) else [image_media_type] * len(images)
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for index, item in enumerate(images):
            parts.append(
                {
                    "inlineData": {
                        "mimeType": media_types[index] or "image/png",
                        "data": base64.b64encode(_normalize_binary(item)).decode("ascii"),
                    }
                }
            )
        if mask is not None:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": mask_media_type or "image/png",
                        "data": base64.b64encode(_normalize_binary(mask)).decode("ascii"),
                    }
                }
            )
        generation_config = deepcopy((extra_body or {}).get("generationConfig") or {})
        if media_profile(model_id, self.provider) == "gemini-nano-banana-3":
            if background:
                generation_config.setdefault("imageConfig", {})["background"] = background.upper()
            if mask is not None:
                if len(images) != 1:
                    raise ValidationError("Nano Banana masked editing requires a single base image.")
                parts[1]["imageMetadata"] = {"referenceType": "BASE_IMAGE"}
                parts[2]["imageMetadata"] = {"referenceType": "MASK"}
        generation_config.setdefault("responseModalities", ["IMAGE"])
        if size:
            generation_config.setdefault("imageConfig", {})["imageSize"] = size
        response = await self.fetch(
            self._url(model_id, "generateContent"),
            headers=_gemini_json_headers(self),
            json_body=drop_none(
                {
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": generation_config,
                    **{key: value for key, value in dict(extra_body or {}).items() if key != "generationConfig"},
                }
            ),
            timeout_ms=None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"{self.provider} request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return self._normalize_images(await response.json())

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
        del image_filename
        prompt = str((extra_body or {}).get("prompt") or "Create a variation of this image.")
        return await self.edit(
            prompt=prompt,
            image=image,
            image_media_type=image_media_type,
            model=model,
            size=size,
            quality=quality,
            background=background,
            output_format=output_format,
            user=user,
            extra_body={key: value for key, value in dict(extra_body or {}).items() if key != "prompt"},
        )

    def _normalize_images(self, payload: dict[str, Any]) -> ImagesResult:
        images: list[ProviderImage] = []
        for candidate in payload.get("candidates") or []:
            for part in ((candidate.get("content") or {}).get("parts") or []):
                if part.get("thought") is True:
                    continue
                media = _normalize_inline_media_part(part, provider=self.provider)
                if media and _is_image_media_type(media.media_type):
                    images.append(
                        ProviderImage(
                            provider=self.provider,
                            b64_json=media.b64_data,
                            media_type=media.media_type,
                            metadata=dict(part),
                        )
                    )
        return ImagesResult(images=images, raw_response=payload)


@dataclass(slots=True)
class GeminiVideosClient(VideosClient):
    provider: str
    api_key: str | None = field(repr=False)
    base_url: str
    fetch: Fetcher
    vertex: bool = False

    def _url(self, model: str, action: str) -> str:
        if self.vertex:
            return f"{self.base_url}/publishers/google/models/{model}:{action}"
        return f"{self.base_url}/models/{model}:{action}"

    def _operation_url(self, name: str) -> str:
        if name.startswith("http://") or name.startswith("https://"):
            return name
        return f"{self.base_url}/{name}"

    async def generate(
        self,
        *,
        prompt: str,
        model: str,
        config: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> VideoOperation:
        if is_omni(model):
            return await gm.generate_video(self._interactions(), _map_part, prompt=prompt, model=model,
                                           config=config, extra_body=extra_body, options=options)
        response = await self.fetch(
            self._url(model, "predictLongRunning"),
            headers=_gemini_json_headers(self),
            json_body={
                "instances": [{"prompt": prompt, **dict((extra_body or {}).get("instance") or {})}],
                "parameters": dict(config or {}),
                **{key: value for key, value in dict(extra_body or {}).items() if key != "instance"},
            },
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"{self.provider} request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return self._normalize_operation(await response.json())

    def _interactions(self) -> MediaHTTP:
        return MediaHTTP(self.provider, self.base_url, _gemini_auth_headers(self), self.fetch)

    async def get_operation(self, name: str, options: RetryOptions | None = None) -> VideoOperation:
        if name.startswith(gm.OPERATION_PREFIX):
            return await gm.get_video(self._interactions(), name, options)
        response = await self.fetch(
            self._operation_url(name),
            method="GET",
            headers={"content-type": "application/json"} if name.startswith(("http://", "https://")) else _gemini_json_headers(self),
            json_body=None,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"{self.provider} request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return self._normalize_operation(await response.json())

    async def wait_operation(
        self,
        name: str,
        *,
        poll_interval_ms: int = 10_000,
        timeout_ms: int | None = None,
    ) -> VideoOperation:
        deadline = None if timeout_ms is None else (asyncio.get_running_loop().time() + timeout_ms / 1000)
        while True:
            operation = await self.get_operation(name)
            if operation.done:
                return operation
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f'Waiting for video operation "{name}" timed out.')
            await asyncio.sleep(max(poll_interval_ms, 1) / 1000)

    async def download(self, uri: str, options: RetryOptions | None = None) -> bytes:
        if not self.vertex and gm.handles_download(uri):
            return await gm.download_video(self._interactions(), uri, options)
        response = await self.fetch(
            uri if uri.startswith("http") else self._operation_url(uri),
            method="GET",
            headers={"content-type": "application/octet-stream", **({} if uri.startswith("http") else _gemini_auth_headers(self))},
            json_body=None,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"{self.provider} request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        if hasattr(response, "content"):
            content = response.content
            if isinstance(content, bytes):
                return content
        return await response.read() if hasattr(response, "read") else (await response.text()).encode("utf-8")

    def _normalize_operation(self, payload: dict[str, Any]) -> VideoOperation:
        return VideoOperation(
            name=str(payload.get("name") or ""),
            done=bool(payload.get("done")),
            response=dict(payload.get("response") or {}) if isinstance(payload.get("response"), dict) else payload.get("response"),
            error=dict(payload.get("error") or {}) if isinstance(payload.get("error"), dict) else payload.get("error"),
            raw_response={**payload, "generated_media": _normalize_video_media(payload, provider=self.provider)},
        )


@dataclass(slots=True)
class GeminiMediaClient(MediaClient):
    provider: str
    api_key: str | None = field(repr=False)
    base_url: str
    fetch: Fetcher
    vertex: bool = False

    def _url(self, model: str) -> str:
        if self.vertex:
            return f"{self.base_url}/publishers/google/models/{model}:generateContent"
        return f"{self.base_url}/models/{model}:generateContent"

    async def generate_music(
        self,
        *,
        prompt: str,
        model: str = "lyria-3-clip-preview",
        parts: list[Any] | None = None,
        provider_options: dict[str, Any] | None = None,
        options: RetryOptions | None = None,
    ) -> MediaResult:
        if not self.vertex and gm.uses_music_interactions(provider_options):
            return await gm.generate_music(
                MediaHTTP(self.provider, self.base_url, _gemini_auth_headers(self), self.fetch), _map_part,
                prompt=prompt, model=model, parts=parts, provider_options=provider_options, options=options,
                lyria_4=media_profile(model) == "lyria-4")
        request_parts = [{"text": prompt}, *[_map_part(part) for part in (parts or [])]]
        response = await self.fetch(
            self._url(model),
            headers=_gemini_json_headers(self),
            json_body=drop_none(
                {
                    "contents": [{"role": "user", "parts": request_parts}],
                    **dict(provider_options or {}),
                }
            ),
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"{self.provider} request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        payload = await response.json()
        media: list[GeneratedMedia] = []
        text_parts: list[str] = []
        for candidate in payload.get("candidates") or []:
            for part in ((candidate.get("content") or {}).get("parts") or []):
                if part.get("text"):
                    text_parts.append(str(part["text"]))
                item = _normalize_inline_media_part(part, provider=self.provider)
                if item and _is_audio_media_type(item.media_type):
                    media.append(item)
        return MediaResult(media=media, text="".join(text_parts) or None, raw_response=payload)


@dataclass(slots=True)
class GeminiBatchesClient(BatchesClient):
    provider: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        model = str(body.get("model") or body.get("model_id") or "gemini-3.5-flash-lite")
        payload = {key: value for key, value in body.items() if key not in {"model", "model_id"}}
        response = await self.fetch(
            self._url(f"models/{model}:batchGenerateContent"),
            headers=_gemini_json_headers(self),
            json_body=payload,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return await response.json()

    async def create_embeddings(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        model = str(body.get("model") or body.get("model_id") or "gemini-embedding-001")
        payload = {key: value for key, value in body.items() if key not in {"model", "model_id"}}
        response = await self.fetch(
            self._url(f"models/{model}:batchEmbedContents"),
            headers=_gemini_json_headers(self),
            json_body=payload,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return await response.json()

    async def retrieve(self, batch_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await self.fetch(
            self._url(batch_id),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return await response.json()

    async def list(
        self,
        *,
        after: str | None = None,
        limit: int | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        query = urlencode(drop_none({"pageToken": after, "pageSize": limit}))
        response = await self.fetch(
            self._url(f"batches{('?' + query) if query else ''}"),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return await response.json()

    async def cancel(self, batch_id: str, options: RetryOptions | None = None) -> dict[str, Any]:
        response = await self.fetch(
            self._url(f"{batch_id}:cancel"),
            headers=_gemini_json_headers(self),
            json_body={},
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return await response.json()

    async def wait(
        self,
        batch_id: str,
        *,
        poll_interval_ms: int = 10_000,
        timeout_ms: int | None = None,
    ) -> dict[str, Any]:
        deadline = None if timeout_ms is None else (asyncio.get_running_loop().time() + timeout_ms / 1000)
        while True:
            batch = await self.retrieve(batch_id)
            state = str((batch.get("metadata") or {}).get("state") or batch.get("state") or "").lower()
            if batch.get("done") or state in {"job_state_succeeded", "job_state_failed", "job_state_cancelled", "job_state_expired"}:
                return batch
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f'Waiting for Gemini batch "{batch_id}" timed out.')
            await asyncio.sleep(max(poll_interval_ms, 1) / 1000)


@dataclass(slots=True)
class GeminiInteractionsClient(InteractionsClient):
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher

    def _url(self, path: str, params: dict[str, Any] | None = None) -> str:
        return _gemini_url_with_query(f"{self.base_url}/{path.lstrip('/')}", params)

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> dict[str, Any]:
        payload = deepcopy(body)
        g4.validate_interaction(payload)
        if media_profile(payload.get("model")) in g4.REALTIME_ONLY:
            raise UnsupportedFeatureError(f"{payload['model']} requires a realtime model.")
        legacy_fields: list[str] = []
        if "response_mime_type" in payload or "responseMimeType" in payload:
            legacy_fields.append("response_mime_type")
        generation_config = payload.get("generation_config") or payload.get("generationConfig")
        if isinstance(generation_config, dict):
            if media_profile(payload.get("model")) != "gemini-nano-banana-3" and ("image_config" in generation_config or "imageConfig" in generation_config):
                legacy_fields.append("generation_config.image_config")
            if "response_modalities" in generation_config or "responseModalities" in generation_config:
                legacy_fields.append("generation_config.response_modalities")
        if legacy_fields:
            names = ", ".join(legacy_fields)
            raise ValidationError(
                f"Gemini Interactions no longer accepts legacy fields ({names}); use the current polymorphic response_format contract."
            )
        agent = str(payload.get("agent") or "")
        if agent.startswith("deep-research"):
            payload.setdefault("background", True)
            payload.setdefault("store", True)
        return await self._create_interaction(payload, options)

    async def _create_interaction(self, payload: dict[str, Any], options: RetryOptions | None) -> dict[str, Any]:
        async def send(body: dict[str, Any]) -> ResponseLike:
            response = await self.fetch(
                self._url("interactions", {"alt": "sse"} if body.get("stream") else None),
                headers=_gemini_json_headers(self),
                json_body=body,
                timeout_ms=options.timeout_ms if options else None,
                stream=bool(body.get("stream")),
            )
            if response.status_code >= 400:
                raise ProviderHTTPError(f"Interactions request failed with status {response.status_code}.",
                                        response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
            return response

        return await g4.create_interaction(payload, send)

    async def retrieve(
        self,
        interaction_id: str,
        *,
        stream: bool | None = None,
        last_event_id: str | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        response = await self.fetch(
            self._url(
                f"interactions/{interaction_id}",
                drop_none({"stream": stream, "last_event_id": last_event_id, "alt": "sse" if stream else None}),
            ),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=options.timeout_ms if options else None,
            stream=bool(stream),
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(f"Gemini request failed with status {response.status_code}.", response.status_code, response_body=await response.text(), response_headers=_response_headers(response))
        return {"stream": response} if stream else await response.json()

    async def stream(
        self,
        interaction_id: str,
        *,
        last_event_id: str | None = None,
        options: RetryOptions | None = None,
    ) -> dict[str, Any]:
        return await self.retrieve(interaction_id, stream=True, last_event_id=last_event_id, options=options)

    async def wait(
        self,
        interaction_id: str,
        *,
        poll_interval_ms: int = 10_000,
        timeout_ms: int | None = None,
    ) -> dict[str, Any]:
        deadline = None if timeout_ms is None else (asyncio.get_running_loop().time() + timeout_ms / 1000)
        while True:
            interaction = await self.retrieve(interaction_id)
            status = str(interaction.get("status") or "").lower()
            if status in {"completed", "failed", "cancelled", "expired"}:
                return interaction
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f'Waiting for Gemini interaction "{interaction_id}" timed out.')
            await asyncio.sleep(max(poll_interval_ms, 1) / 1000)


def _normalize_cached_content(payload: dict[str, Any]) -> CachedContent:
    return CachedContent(
        name=str(payload.get("name") or ""),
        model=payload.get("model"),
        display_name=payload.get("displayName"),
        create_time=payload.get("createTime"),
        update_time=payload.get("updateTime"),
        expire_time=payload.get("expireTime"),
        usage_metadata=dict(payload.get("usageMetadata") or {}),
        metadata=dict(payload),
        raw_response=payload,
    )


@dataclass(slots=True)
class GeminiCachedContentsClient:
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher

    def _url(self, path: str, params: dict[str, Any] | None = None) -> str:
        return _gemini_url_with_query(f"{self.base_url}/{path.lstrip('/')}", drop_none(dict(params or {})))

    async def create(self, body: dict[str, Any], options: RetryOptions | None = None) -> CachedContent:
        model_id = str(body.get("model") or "").rsplit("/", 1)[-1]
        if model_id in g4.IMPLICIT_CACHE_ONLY:
            raise UnsupportedFeatureError(f"{model_id} supports implicit caching only.")
        response = await self.fetch(
            self._url("cachedContents"),
            headers=_gemini_json_headers(self),
            json_body=deepcopy(body),
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_cached_content(await response.json())

    async def get(self, name: str, options: RetryOptions | None = None) -> CachedContent:
        response = await self.fetch(
            self._url(name),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_cached_content(await response.json())

    async def list(
        self,
        *,
        page_size: int | None = None,
        page_token: str | None = None,
        options: RetryOptions | None = None,
    ) -> CachedContentListResult:
        response = await self.fetch(
            self._url("cachedContents", {"pageSize": page_size, "pageToken": page_token}),
            method="GET",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        return CachedContentListResult(
            cached_contents=[_normalize_cached_content(item) for item in payload.get("cachedContents") or []],
            next_page_token=payload.get("nextPageToken"),
            raw_response=payload,
        )

    async def update(
        self,
        name: str,
        body: dict[str, Any],
        options: RetryOptions | None = None,
    ) -> CachedContent:
        response = await self.fetch(
            self._url(name),
            method="PATCH",
            headers=_gemini_json_headers(self),
            json_body=deepcopy(body),
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return _normalize_cached_content(await response.json())

    async def delete(self, name: str, options: RetryOptions | None = None) -> bool:
        response = await self.fetch(
            self._url(name),
            method="DELETE",
            headers=_gemini_json_headers(self),
            json_body=None,
            timeout_ms=options.timeout_ms if options else None,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        return True


@dataclass(slots=True)
class GeminiRealtimeModel(RealtimeModel):
    provider: str
    model_id: str
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    realtime_url: str | None = None
    auth_token_url: str | None = None
    connection_factory: RealtimeConnectionFactory | None = None
    capabilities: ModelCapabilities = field(default_factory=lambda: GEMINI_REALTIME_CAPABILITIES)

    @property
    def _profile(self) -> str:
        return media_profile(self.model_id)

    def __post_init__(self) -> None:
        if self._profile in g4.THINKING_LEVELS or self._profile == g4.TRANSCRIBE:
            raise UnsupportedFeatureError(f"{self.model_id} is not a realtime model.")
        if self._profile == g4.DUPLEX:
            self.capabilities = replace(self.capabilities, tools=True, web_search=True, vision=True,
                                        realtime_browser_tokens=False, agent_capabilities=AgentCapabilities())
        if self._profile in g4.BIDI_LIVE:
            self.capabilities = replace(self.capabilities, tools=True, web_search=True)
        if self._profile == g4.LIVE_TRANSCRIBE:
            self.capabilities = replace(self.capabilities, audio_output=False, realtime_audio_output=False,
                                        realtime_tools=False, vision=False, reasoning=False,
                                        agent_capabilities=AgentCapabilities())
        if self._profile == g4.LIVE_TRANSLATE:
            self.capabilities = replace(self.capabilities, tools=False, realtime_tools=False, vision=False, reasoning=False,
                                        agent_capabilities=AgentCapabilities())

    async def connect(
        self,
        config: RealtimeSessionConfig | None = None,
        options: RealtimeConnectOptions | None = None,
    ) -> RealtimeSession:
        resolved_config = config or RealtimeSessionConfig()
        if self._profile == g4.DUPLEX:
            return await _gemini_duplex.connect(self, resolved_config, options, _gemini_realtime_tools(resolved_config))
        setup = _gemini_realtime_setup(resolved_config, self._profile)["setup"]
        if self._profile != self.model_id:
            setup["model"] = f"models/{self.model_id}"
        def parse_event(payload: dict[str, Any]) -> list[Any]:
            background = False
            if self._profile in g4.BIDI_LIVE:
                thinking = (_gemini_realtime_generation_config(session.config, self._profile).get("thinkingConfig") or {})
                background = thinking.get("thinkingLevel") in {"LOW", "MEDIUM", "HIGH"}
            events = _gemini_realtime_parse_event(payload, background=background)
            return _live_transcripts(payload, events) if self._profile == g4.LIVE_TRANSCRIBE else events

        url = self.realtime_url or _gemini_realtime_url(self.base_url, resolved_config.provider_options)
        headers = _gemini_realtime_headers(resolved_config.provider_options, None if self.realtime_url else self.api_key)
        factory = self.connection_factory or (lambda u, h, o: open_websocket_connection(u, headers=h, options=o))
        connection = await factory(url, headers, options)

        def tool_result(value: ToolExecutionResult, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
            if self._profile in (g4.LIVE_TRANSLATE, g4.LIVE_TRANSCRIBE):
                raise UnsupportedFeatureError(f"{self.model_id} does not support realtime tools.")
            return _gemini_realtime_build_tool_result(value, config)

        session = gm.GeminiLiveSession(
            provider=self.provider,
            model_id=self.model_id,
            capabilities=self.capabilities,
            config=resolved_config,
            connection=connection,
            callbacks=RealtimeSessionCallbacks(
                parse_event=parse_event,
                build_audio_payloads=_gemini_realtime_build_audio,
                build_text_payloads=lambda text, session_config: _gemini_realtime_build_text(text, session_config, self._profile),
                build_tool_result_payloads=tool_result,
                build_update_payloads=lambda session_config: self._update(session_config),
                build_initial_payloads=lambda session_config: [{"setup": setup}],
            ),
        )
        await session.initialize(ready_event="setupComplete", timeout_ms=options.timeout_ms if options and options.timeout_ms is not None else 10_000)
        return session

    def _update(self, config: RealtimeSessionConfig) -> list[dict[str, Any]]:
        payloads = _gemini_realtime_build_update(config, self._profile)
        if self._profile != self.model_id:
            payloads[0]["setup"]["model"] = f"models/{self.model_id}"
        return payloads

    async def create_browser_token(
        self,
        config: RealtimeSessionConfig | None = None,
        options: RealtimeConnectOptions | None = None,
    ) -> RealtimeTokenResult:
        resolved_config = config or RealtimeSessionConfig()
        if self._profile == g4.DUPLEX:
            raise UnsupportedFeatureError("Duplex requires Live Interactions authentication.")
        url = self.auth_token_url or f"{self.base_url.replace('/v1beta', '')}/v1alpha/authTokens"
        provider_options = resolved_config.provider_options or {}
        live_connect_constraints = _gemini_realtime_live_connect_constraints(resolved_config, self._profile)
        if live_connect_constraints and live_connect_constraints.get("model") == self._profile:
            live_connect_constraints["model"] = self.model_id
        payload = drop_none(
            {
                "authToken": drop_none(
                    {
                        "expireTime": provider_options.get("expireTime") or provider_options.get("expire_time"),
                        "newSessionExpireTime": provider_options.get("newSessionExpireTime") or provider_options.get("new_session_expire_time"),
                        "uses": provider_options.get("uses"),
                        "liveConnectConstraints": live_connect_constraints,
                        "lockAdditionalFields": provider_options.get("lockAdditionalFields") or provider_options.get("lock_additional_fields"),
                    }
                )
            }
        )
        response = await with_retry(
            lambda: self.fetch(
                url,
                method="POST",
                headers={"content-type": "application/json"} if self.auth_token_url else _gemini_json_headers(self),
                json_body=payload,
                timeout_ms=options.timeout_ms if options else None,
            ),
            max_retries=options.max_retries if options and options.max_retries is not None else 0,
            retry_backoff_ms=options.retry_backoff_ms if options and options.retry_backoff_ms is not None else 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini request failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        body = await response.json()
        auth_token = dict(body.get("authToken") or body)
        token_value = auth_token.get("name") or auth_token.get("token") or auth_token.get("accessToken")
        if not isinstance(token_value, str) or not token_value:
            raise ValidationError('Provider "gemini" did not return a valid ephemeral token.')
        return RealtimeTokenResult(
            value=token_value,
            expires_at_ms=_parse_timestamp_ms(auth_token.get("expireTime") or auth_token.get("expire_time")),
            raw_response=body,
        )


def create_gemini(
    *,
    api_key: str | None = None,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    fetch: Fetcher | None = None,
    realtime_url: str | None = None,
    auth_token_url: str | None = None,
    realtime_connection_factory: RealtimeConnectionFactory | None = None,
    store: bool | None = False,
) -> ProviderBundle:
    """Create a Gemini provider.

    ``store`` controls Generate Content request logging. ``None`` keeps the project setting.
    """
    resolved_key = (
        api_key
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_GENERATIVE_AI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )
    if not resolved_key:
        raise ConfigurationError("Missing Gemini API key.")
    requester = with_store_default(fetch or default_fetch, store)
    base = base_url.rstrip("/")
    native = ProviderAdapter(
        name="gemini",
        language_model_factory=lambda model_id: GeminiLanguageModel(
            provider="gemini", model_id=model_id, api_key=resolved_key, base_url=base, fetch=requester
        ),
        embedding_model_factory=lambda model_id: GeminiEmbeddingModel(
            provider="gemini", model_id=model_id, api_key=resolved_key, base_url=base, fetch=requester
        ),
        transcription_model_factory=lambda model_id: GeminiTranscriptionModel(
            provider="gemini", model_id=model_id, api_key=resolved_key, base_url=base, fetch=requester
        ),
        grounded_language_model_factory=lambda model_id: GeminiGroundedLanguageModel(
            provider="gemini", model_id=model_id, api_key=resolved_key, base_url=base, fetch=requester
        ),
        speech_model_factory=lambda model_id: GeminiSpeechModel(
            provider="gemini", model_id=model_id, api_key=resolved_key, base_url=base, fetch=requester
        ),
        realtime_model_factory=lambda model_id: GeminiRealtimeModel(
            provider="gemini",
            model_id=model_id,
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
            realtime_url=realtime_url,
            auth_token_url=auth_token_url,
            connection_factory=realtime_connection_factory,
        ),
        files_client_factory=lambda: GeminiFilesClient(
            provider="gemini",
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
        count_tokens_client_factory=lambda: GeminiCountTokensClient(
            provider="gemini",
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
        file_search_stores_client_factory=lambda: GeminiFileSearchStoresClient(
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
        images_client_factory=lambda: GeminiImagesClient(
            provider="gemini",
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
        videos_client_factory=lambda: GeminiVideosClient(
            provider="gemini",
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
        media_client_factory=lambda: GeminiMediaClient(
            provider="gemini",
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
        batches_client_factory=lambda: GeminiBatchesClient(
            provider="gemini",
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
        decisions_client_factory=lambda: GeminiDecisionsClient(api_key=resolved_key, base_url=base, fetch=requester),
        voices_client_factory=lambda: GeminiVoicesClient(api_key=resolved_key, base_url=base, fetch=requester),
        interactions_client_factory=lambda: GeminiInteractionsClient(
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
        caches_client_factory=lambda: GeminiCachedContentsClient(
            api_key=resolved_key,
            base_url=base,
            fetch=requester,
        ),
    )
    native._decision_model_factory = decision_model_factory("gemini", base, requester, api_key=resolved_key)
    return create_provider_bundle(
        name="gemini",
        native=native,
        agent_capabilities=GEMINI_CAPABILITIES.agent_capabilities or AgentCapabilities(),
        portable_support=PortableSupport(
            text_generation=True,
            streaming=True,
            structured_output=True,
            tools=True,
            embeddings=True,
            grounding=True,
            retrieval=True,
            transcription=True,
            speech=True,
            portable_badge=True,
            tier="portable",
        ),
    )
