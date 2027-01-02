"""Responses request mapping for OpenAI-compatible providers."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict
from typing import Any

from ..errors import UnsupportedFeatureError, ValidationError
from ..messages import is_hosted_tool_definition, validate_file_part
from ..schema import create_schema_adapter
from ..types import (
    FilePart,
    GroundedModelGenerateInput,
    GroundingSource,
    ModelGenerateInput,
    ModelMessage,
    ToolCallPart,
    ToolChoiceName,
    ToolExecutionResult,
    ToolResultPart,
)
from ._gpt6_limits import (
    AZURE_EARLY_GPT6,
    validate_azure_early_gpt6,
    validate_gpt6_output_limit,
    with_encrypted_reasoning,
)
from ._model_families import GPT6_CYBER, gpt6_base, gpt6_kind
from ._openai_astra63 import ASTRA_63, astra_media_input, validate_astra_options
from ._openai_responses_normalization import _parse_provider_data_value
from ._payload import drop_none
from ._qwen4 import is_qwen4, qwen4_part_options, qwen4_video_content
from ._qwen_omni import is_qwen_omni, omni_file_content, validate_omni_input
from ._responses_replay import (
    needs_ordered_replay,
    ordered_items,
    uses_developer_instructions,
    with_developer_instructions,
)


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


# Keep historical pickle paths and module identity.
for _moved in (
    _system_instructions,
    _map_file_part,
    _map_message_content,
    _map_qwen_responses_message_content,
    _serialize_tool_output,
    _serialize_provider_data_input,
    _responses_call_item,
    _to_responses_input,
    _to_qwen_responses_input,
    _map_hosted_tool,
    _map_tools,
    _resolve_json_schema_ref,
    _visit_json_schema_nodes,
    _is_object_schema,
    _schema_allows_null,
    _make_schema_nullable,
    _normalize_openai_strict_tool_schema,
    _validate_openai_strict_tool_schema,
    _map_tool_choice,
    _map_structured_output,
    _map_reasoning,
    _qwen_reasoning_options,
    _validate_qwen_responses_tools,
    _gpt6_responses_options,
    _validate_azure_gpt6,
    _validate_openai_response_body,
    _responses_body,
    _extract_sources,
):
    _moved.__module__ = "zhivex_ai.providers.openai_compat"
del _moved
