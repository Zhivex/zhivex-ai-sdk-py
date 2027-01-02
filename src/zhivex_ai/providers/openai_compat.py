from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import AsyncIterable, Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

from .._http import Fetcher, default_fetch
from .._sse import decode_sse_json, mark_truncated, parse_sse, truncated_stream_error
from .._usage import with_openai_usage_details
from ..errors import (
    ConfigurationError,
    UnsupportedFeatureError,
    ValidationError,
    ZhivexAIError,
)
from ..messages import validate_message_parts
from ..realtime import (
    CallbackRealtimeSession,
    RealtimeConnectionFactory,
    RealtimeSessionCallbacks,
    open_websocket_connection,
)
from ..runtime import _with_response_retry as with_retry
from ..types import (
    AgentCapabilities,
    AudioInput,
    BatchesClient,
    ContainersClient,
    ConversationsClient,
    EmbeddingContent,
    EmbeddingModel,
    EmbedResult,
    FilesClient,
    FileSearchStoresClient,
    GenerateResult,
    GroundedGenerateResult,
    GroundedLanguageModel,
    GroundedModelGenerateInput,
    ImagesClient,
    LanguageModel,
    ModelCapabilities,
    ModelGenerateInput,
    ModerationsClient,
    ProviderDataPart,
    RealtimeConnectOptions,
    RealtimeModel,
    RealtimeSession,
    RealtimeSessionConfig,
    RealtimeTokenResult,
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
    TranscriptionModel,
    TranscriptionOutput,
    UploadsClient,
)
from ._model_families import gpt6_kind, is_gpt6_family
from ._openai_compat_http import (
    _parse_json_error as _parse_json_error,
)
from ._openai_compat_http import (
    _request_url as _request_url,
)
from ._openai_compat_realtime import (
    _openai_realtime_audio_format as _openai_realtime_audio_format,
)
from ._openai_compat_realtime import (
    _openai_realtime_build_audio as _openai_realtime_build_audio,
)
from ._openai_compat_realtime import (
    _openai_realtime_build_text as _openai_realtime_build_text,
)
from ._openai_compat_realtime import (
    _openai_realtime_build_tool_result as _openai_realtime_build_tool_result,
)
from ._openai_compat_realtime import (
    _openai_realtime_build_update as _openai_realtime_build_update,
)
from ._openai_compat_realtime import (
    _openai_realtime_headers as _openai_realtime_headers,
)
from ._openai_compat_realtime import (
    _openai_realtime_parse_event as _openai_realtime_parse_event,
)
from ._openai_compat_realtime import (
    _openai_realtime_provider_options as _openai_realtime_provider_options,
)
from ._openai_compat_realtime import (
    _openai_realtime_session_config as _openai_realtime_session_config,
)
from ._openai_compat_realtime import (
    _openai_realtime_session_payload as _openai_realtime_session_payload,
)
from ._openai_compat_realtime import (
    _openai_realtime_tools as _openai_realtime_tools,
)
from ._openai_compat_realtime import (
    _openai_realtime_url as _openai_realtime_url,
)
from ._openai_compat_requests import (
    _AZURE_GPT6_PROFILES as _AZURE_GPT6_PROFILES,
)
from ._openai_compat_requests import (
    _extract_sources as _extract_sources,
)
from ._openai_compat_requests import (
    _gpt6_responses_options as _gpt6_responses_options,
)
from ._openai_compat_requests import (
    _is_object_schema as _is_object_schema,
)
from ._openai_compat_requests import (
    _make_schema_nullable as _make_schema_nullable,
)
from ._openai_compat_requests import (
    _map_file_part as _map_file_part,
)
from ._openai_compat_requests import (
    _map_hosted_tool as _map_hosted_tool,
)
from ._openai_compat_requests import (
    _map_message_content as _map_message_content,
)
from ._openai_compat_requests import (
    _map_qwen_responses_message_content as _map_qwen_responses_message_content,
)
from ._openai_compat_requests import (
    _map_reasoning as _map_reasoning,
)
from ._openai_compat_requests import (
    _map_structured_output as _map_structured_output,
)
from ._openai_compat_requests import (
    _map_tool_choice as _map_tool_choice,
)
from ._openai_compat_requests import (
    _map_tools as _map_tools,
)
from ._openai_compat_requests import (
    _normalize_openai_strict_tool_schema as _normalize_openai_strict_tool_schema,
)
from ._openai_compat_requests import (
    _qwen_reasoning_options as _qwen_reasoning_options,
)
from ._openai_compat_requests import (
    _resolve_json_schema_ref as _resolve_json_schema_ref,
)
from ._openai_compat_requests import (
    _responses_body as _responses_body,
)
from ._openai_compat_requests import (
    _responses_call_item as _responses_call_item,
)
from ._openai_compat_requests import (
    _schema_allows_null as _schema_allows_null,
)
from ._openai_compat_requests import (
    _serialize_provider_data_input as _serialize_provider_data_input,
)
from ._openai_compat_requests import (
    _serialize_tool_output as _serialize_tool_output,
)
from ._openai_compat_requests import (
    _system_instructions as _system_instructions,
)
from ._openai_compat_requests import (
    _to_qwen_responses_input as _to_qwen_responses_input,
)
from ._openai_compat_requests import (
    _to_responses_input as _to_responses_input,
)
from ._openai_compat_requests import (
    _validate_azure_gpt6 as _validate_azure_gpt6,
)
from ._openai_compat_requests import (
    _validate_openai_response_body as _validate_openai_response_body,
)
from ._openai_compat_requests import (
    _validate_openai_strict_tool_schema as _validate_openai_strict_tool_schema,
)
from ._openai_compat_requests import (
    _validate_qwen_responses_tools as _validate_qwen_responses_tools,
)
from ._openai_compat_requests import (
    _visit_json_schema_nodes as _visit_json_schema_nodes,
)
from ._openai_compat_resources import (
    OpenAICompatibleBatchesClient as OpenAICompatibleBatchesClient,
)
from ._openai_compat_resources import (
    OpenAICompatibleContainersClient as OpenAICompatibleContainersClient,
)
from ._openai_compat_resources import (
    OpenAICompatibleFilesClient as OpenAICompatibleFilesClient,
)
from ._openai_compat_resources import (
    OpenAICompatibleFileSearchStoresClient as OpenAICompatibleFileSearchStoresClient,
)
from ._openai_compat_resources import (
    OpenAICompatibleImagesClient as OpenAICompatibleImagesClient,
)
from ._openai_compat_resources import (
    OpenAICompatibleModerationsClient as OpenAICompatibleModerationsClient,
)
from ._openai_compat_resources import (
    OpenAICompatibleSkillsClient as OpenAICompatibleSkillsClient,
)
from ._openai_compat_resources import (
    OpenAICompatibleUploadsClient as OpenAICompatibleUploadsClient,
)
from ._openai_compat_resources import (
    _normalize_binary as _normalize_binary,
)
from ._openai_compat_resources import (
    _normalize_openai_file as _normalize_openai_file,
)
from ._openai_compat_resources import (
    _normalize_openai_image as _normalize_openai_image,
)
from ._openai_compat_resources import (
    _normalize_openai_timestamp as _normalize_openai_timestamp,
)
from ._openai_compat_resources import (
    _normalize_openai_upload as _normalize_openai_upload,
)
from ._openai_compat_resources import (
    _normalize_openai_upload_part as _normalize_openai_upload_part,
)
from ._openai_compat_resources import (
    _normalize_openai_vector_store as _normalize_openai_vector_store,
)
from ._openai_compat_resources import (
    _normalize_openai_vector_store_attributes as _normalize_openai_vector_store_attributes,
)
from ._openai_compat_resources import (
    _normalize_openai_vector_store_batch as _normalize_openai_vector_store_batch,
)
from ._openai_compat_resources import (
    _normalize_openai_vector_store_file as _normalize_openai_vector_store_file,
)
from ._openai_compat_resources import (
    _normalize_openai_vector_store_operation as _normalize_openai_vector_store_operation,
)
from ._openai_compat_resources import (
    _openai_vector_store_file_batch_name as _openai_vector_store_file_batch_name,
)
from ._openai_compat_resources import (
    _openai_vector_store_file_name as _openai_vector_store_file_name,
)
from ._openai_compat_resources import (
    _parse_openai_vector_store_file_batch_name as _parse_openai_vector_store_file_batch_name,
)
from ._openai_compat_resources import (
    _parse_openai_vector_store_file_name as _parse_openai_vector_store_file_name,
)
from ._openai_responses_normalization import (
    _is_openai_attributed_item,
    _is_openai_final_message,
    _is_provider_managed_output_item,
    _normalize_tool_call_input,
    _parse_output_item,
    _parse_provider_data_output_item,
    _parse_response_finish_reason,
    _parse_responses_message,
    _parse_responses_usage,
    _provider_managed_tool_call,
    _response_reference_part,
)
from ._openai_responses_normalization import (
    _parse_provider_data_value as _parse_provider_data_value,
)
from ._payload import drop_none
from ._qwen4 import is_qwen4
from ._responses_replay import (
    StreamReplay,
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
