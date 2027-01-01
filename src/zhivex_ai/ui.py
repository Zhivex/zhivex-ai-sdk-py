from __future__ import annotations

import inspect
import json
import random
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, is_dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

from ._streaming import OwnedStream
from ._usage import usage_details
from .errors import ParseError, ValidationError
from .types import (
    CodeExecutionResultPart,
    FilePart,
    GeneratedCodePart,
    ImagePart,
    MessageRole,
    ModelMessage,
    ProviderDataPart,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolExecutionError,
    ToolExecutionResult,
    ToolResultPart,
    TokenUsage,
    UIMessage,
    UIMessageChunk,
    UIMessageErrorChunk,
    UIMessageFinishChunk,
    UIMessageProviderDataChunk,
    UIMessageTextChunk,
    UIMessageToolApprovalChunk,
    UIMessageToolCallChunk,
    UIMessageToolResultChunk,
)


_KNOWN_ROLES = frozenset({"system", "user", "assistant", "tool"})
# UI messages usually arrive from clients, so system instructions need an opt-in.
_DEFAULT_ALLOWED_ROLES = frozenset({"user", "assistant", "tool"})
_DEFAULT_STREAM_ERROR = "An error occurred while generating the response."


def _random_id() -> str:
    return f"msg_{random.randrange(36**8):08x}"


def _to_plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _to_plain(item) for key, item in asdict(cast("DataclassInstance", value)).items()}
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    return value


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ParseError(f'UI message field "{label}" must be an object.')
    return value


def _required(value: dict[str, Any], key: str) -> Any:
    if key not in value:
        raise ParseError(f'UI message is missing required field "{key}".')
    return value[key]


def _required_str(value: dict[str, Any], key: str) -> str:
    item = _required(value, key)
    if not isinstance(item, str):
        raise ParseError(f'UI message field "{key}" must be a string.')
    return item


def _str(value: dict[str, Any], key: str, default: str = "") -> str:
    item = value.get(key, default)
    if not isinstance(item, str):
        raise ParseError(f'UI message field "{key}" must be a string.')
    return item


def _optional_str(value: dict[str, Any], key: str) -> str | None:
    item = value.get(key)
    if item is not None and not isinstance(item, str):
        raise ParseError(f'UI message field "{key}" must be a string or null.')
    return item


def _metadata(value: dict[str, Any], key: str = "provider_metadata") -> dict[str, Any]:
    item = value.get(key)
    return {} if item is None else _object(item, key)


def _bool(value: dict[str, Any], key: str) -> bool:
    item = value.get(key, False)
    if not isinstance(item, bool):
        raise ParseError(f'UI message field "{key}" must be a boolean.')
    return item


def _resolve_allowed_roles(allowed_roles: Iterable[str] | None) -> frozenset[str]:
    if allowed_roles is None:
        return _DEFAULT_ALLOWED_ROLES
    if isinstance(allowed_roles, str):
        raise ValidationError('"allowed_roles" must be a collection of roles, such as ["user"].')
    resolved = frozenset(allowed_roles)
    unknown = resolved - _KNOWN_ROLES
    if unknown:
        raise ValidationError(f'Unknown roles in "allowed_roles": {", ".join(sorted(map(str, unknown)))}.')
    return resolved


def _check_role(role: Any, allowed_roles: frozenset[str], error: type[Exception]) -> MessageRole:
    if not isinstance(role, str) or role not in _KNOWN_ROLES:
        raise error('UI message "role" must be one of: system, user, assistant, tool.')
    if role not in allowed_roles:
        raise error(
            f'UI message role "{role}" is not allowed. '
            'Pass "allowed_roles" to accept this role from a trusted source.'
        )
    return cast(MessageRole, role)


def _load_object(value: str | bytes, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except (TypeError, ValueError, RecursionError) as error:
        raise ParseError(f"{label} is not valid JSON.") from error
    if not isinstance(payload, dict):
        raise ParseError(f"{label} must be a JSON object.")
    return payload


def _tool_call_from_dict(value: Any) -> ToolCall:
    value = _object(value, "tool_call")
    return ToolCall(
        id=_required_str(value, "id"),
        name=_required_str(value, "name"),
        input=value.get("input") or {},
        provider_metadata=_metadata(value),
    )


def _tool_result_from_dict(value: Any) -> ToolExecutionResult:
    value = _object(value, "tool_result")
    error = value.get("error")
    return ToolExecutionResult(
        tool_call_id=_required_str(value, "tool_call_id"),
        tool_name=_required_str(value, "tool_name"),
        output=value.get("output"),
        error=ToolExecutionError(message=_required_str(_object(error, "error"), "message")) if error else None,
        is_error=_bool(value, "is_error"),
    )


def _part_from_dict(
    value: Any,
) -> TextPart | ImagePart | FilePart | ProviderDataPart | ToolCallPart | ToolResultPart | GeneratedCodePart | CodeExecutionResultPart:
    value = _object(value, "parts[]")
    part_type = _required_str(value, "type")
    if part_type == "text":
        return TextPart(text=_str(value, "text"), provider_metadata=_metadata(value))
    if part_type == "image":
        return ImagePart(
            image=_str(value, "image"),
            media_type=_optional_str(value, "media_type"),
            provider_metadata=_metadata(value),
        )
    if part_type == "file":
        document_content = value.get("document_content")
        if document_content is not None and not isinstance(document_content, list):
            raise ParseError('UI message field "document_content" must be a list or null.')
        cache_control = value.get("cache_control")
        return FilePart(
            data=_optional_str(value, "data"),
            text=_optional_str(value, "text"),
            document_content=document_content,
            media_type=_optional_str(value, "media_type"),
            filename=_optional_str(value, "filename"),
            file_id=_optional_str(value, "file_id"),
            file_uri=_optional_str(value, "file_uri"),
            url=_optional_str(value, "url"),
            title=_optional_str(value, "title"),
            context=_optional_str(value, "context"),
            citations_enabled=None if value.get("citations_enabled") is None else _bool(value, "citations_enabled"),
            cache_control=None if cache_control is None else _object(cache_control, "cache_control"),
            provider_metadata=_metadata(value),
        )
    if part_type == "provider-data":
        return ProviderDataPart(provider=_str(value, "provider"), data=value.get("data"))
    if part_type == "tool-call":
        return ToolCallPart(tool_call=_tool_call_from_dict(_required(value, "tool_call")))
    if part_type == "tool-result":
        return ToolResultPart(tool_result=_tool_result_from_dict(_required(value, "tool_result")))
    if part_type == "generated-code":
        return GeneratedCodePart(code=_str(value, "code"), language=_optional_str(value, "language"))
    if part_type == "code-result":
        return CodeExecutionResultPart(
            output=_str(value, "output"),
            outcome=_optional_str(value, "outcome"),
            provider_metadata=_metadata(value),
        )
    raise ParseError(f"Unsupported content part type: {part_type[:64]}")


def _usage_from_dict(value: dict[str, Any] | None) -> TokenUsage | None:
    if value is None:
        return None
    value = _object(value, "usage")
    return TokenUsage(
        input_tokens=value.get("input_tokens"),
        output_tokens=value.get("output_tokens"),
        total_tokens=value.get("total_tokens"),
        **usage_details(value),
    )


def to_ui_message(message: ModelMessage, id: str | None = None) -> UIMessage:
    return UIMessage(id=id or _random_id(), role=message.role, parts=message.parts)


def to_ui_messages(messages: list[ModelMessage]) -> list[UIMessage]:
    return [to_ui_message(message) for message in messages]


def from_ui_message(message: UIMessage, *, allowed_roles: Iterable[MessageRole] | None = None) -> ModelMessage:
    """Convert a UI message, rejecting ``system`` unless ``allowed_roles`` includes it."""
    role = _check_role(getattr(message, "role", None), _resolve_allowed_roles(allowed_roles), ValidationError)
    return ModelMessage(role=role, parts=message.parts)


def from_ui_messages(
    messages: list[UIMessage], *, allowed_roles: Iterable[MessageRole] | None = None
) -> list[ModelMessage]:
    resolved = cast(frozenset[MessageRole], _resolve_allowed_roles(allowed_roles))
    return [from_ui_message(message, allowed_roles=resolved) for message in messages]


def serialize_ui_message(message: UIMessage) -> str:
    return json.dumps(_to_plain(message))


def _ui_message_from_payload(payload: Any, allowed_roles: frozenset[str]) -> UIMessage:
    if not isinstance(payload, dict):
        raise ParseError("UI message must be a JSON object.")
    message_id = _required_str(payload, "id")
    role = _check_role(_required(payload, "role"), allowed_roles, ParseError)
    parts = payload.get("parts", [])
    if not isinstance(parts, list):
        raise ParseError('UI message field "parts" must be a list.')
    return UIMessage(id=message_id, role=role, parts=[_part_from_dict(part) for part in parts])


def deserialize_ui_message(value: str, *, allowed_roles: Iterable[MessageRole] | None = None) -> UIMessage:
    """Parse a UI message, rejecting ``system`` unless ``allowed_roles`` includes it."""
    resolved = _resolve_allowed_roles(allowed_roles)
    return _ui_message_from_payload(_load_object(value, "UI message"), resolved)


def serialize_ui_message_chunk(chunk: UIMessageChunk) -> str:
    return json.dumps(_to_plain(chunk))


def deserialize_ui_message_chunk(value: str) -> UIMessageChunk:
    payload = _load_object(value, "UI message chunk")
    try:
        return _chunk_from_payload(payload)
    except KeyError as error:
        raise ParseError(f'UI message chunk is missing required field "{error.args[0]}".') from error
    except (AttributeError, TypeError) as error:
        raise ParseError("UI message chunk is malformed.") from error


def _chunk_role(payload: dict[str, Any], expected: str) -> Any:
    role = payload.get("role", expected)
    if role != expected:
        raise ParseError(f'UI message chunk "role" must be "{expected}".')
    return role


def _chunk_from_payload(payload: dict[str, Any]) -> UIMessageChunk:
    chunk_type = payload["type"]
    if chunk_type == "text-delta":
        return UIMessageTextChunk(
            message_id=payload["message_id"],
            role=_chunk_role(payload, "assistant"),
            text_delta=payload.get("text_delta", ""),
        )
    if chunk_type == "tool-call":
        return UIMessageToolCallChunk(
            message_id=payload["message_id"],
            role=_chunk_role(payload, "assistant"),
            tool_call=_tool_call_from_dict(payload["tool_call"]),
        )
    if chunk_type == "tool-result":
        return UIMessageToolResultChunk(
            message_id=payload["message_id"],
            role=_chunk_role(payload, "tool"),
            tool_result=_tool_result_from_dict(payload["tool_result"]),
        )
    if chunk_type == "provider-data":
        return UIMessageProviderDataChunk(
            message_id=payload["message_id"],
            role=_chunk_role(payload, "assistant"),
            provider=payload.get("provider", ""),
            data=payload.get("data"),
        )
    if chunk_type == "tool-approval":
        return UIMessageToolApprovalChunk(
            message_id=payload["message_id"],
            role=_chunk_role(payload, "assistant"),
            tool_name=payload.get("tool_name", ""),
            tool_input=payload.get("tool_input"),
            approved=bool(payload.get("approved", False)),
            reason=payload.get("reason"),
            approval_request_id=payload.get("approval_request_id"),
            provider=payload.get("provider"),
            provider_managed=bool(payload.get("provider_managed", False)),
            tool_source=payload.get("tool_source"),
            metadata=payload.get("metadata") or {},
        )
    if chunk_type == "finish":
        return UIMessageFinishChunk(
            message_id=payload["message_id"],
            finish_reason=payload.get("finish_reason"),
            provider_finish_reason=payload.get("provider_finish_reason"),
            usage=_usage_from_dict(payload.get("usage")),
        )
    if chunk_type == "error":
        return UIMessageErrorChunk(
            message_id=payload["message_id"],
            error=ToolExecutionError(message=((payload.get("error") or {}).get("message") or "")),
        )
    raise ParseError(f"Unsupported UI message chunk type: {str(chunk_type)[:64]}")


async def _client_error_message(
    error: Any, error_mapper: Callable[[Any], str | Awaitable[str]] | None
) -> str:
    if error_mapper is None:
        return _DEFAULT_STREAM_ERROR
    try:
        mapped = error_mapper(error)
        if inspect.isawaitable(mapped):
            mapped = await mapped
    except Exception:
        return _DEFAULT_STREAM_ERROR
    return mapped if isinstance(mapped, str) else _DEFAULT_STREAM_ERROR


def to_ui_message_stream(
    source: Any,
    message_id: str | None = None,
    *,
    error_mapper: Callable[[Any], str | Awaitable[str]] | None = None,
):
    """Map stream events to UI chunks.

    Error chunks carry a generic message unless ``error_mapper`` returns one.
    """
    event_stream = source.event_stream() if hasattr(source, "event_stream") else source
    resolved_id = message_id or _random_id()

    async def generator():
        reported = False
        async for event in event_stream:
            if event.type == "text-delta":
                yield UIMessageTextChunk(message_id=resolved_id, text_delta=event.text_delta)
            elif event.type == "tool-call":
                yield UIMessageToolCallChunk(message_id=resolved_id, tool_call=event.tool_call)
            elif event.type == "tool-result":
                yield UIMessageToolResultChunk(message_id=resolved_id, tool_result=event.tool_result)
            elif event.type == "provider-data":
                yield UIMessageProviderDataChunk(
                    message_id=resolved_id,
                    provider=event.provider,
                    data=event.data,
                )
            elif event.type == "tool-approval":
                yield UIMessageToolApprovalChunk(
                    message_id=resolved_id,
                    tool_name=event.tool_name,
                    tool_input=event.tool_input,
                    approved=event.approved,
                    reason=event.reason,
                    approval_request_id=event.approval_request_id,
                    provider=event.provider,
                    provider_managed=event.provider_managed,
                    tool_source=event.tool_source,
                    metadata=dict(event.metadata),
                )
            elif event.type == "finish":
                yield UIMessageFinishChunk(
                    message_id=resolved_id,
                    finish_reason=event.finish_reason,
                    provider_finish_reason=getattr(event, "provider_finish_reason", None),
                    usage=getattr(event, "usage", None),
                )
            elif event.type == "error":
                reported = True
                message = await _client_error_message(event.error, error_mapper)
                yield UIMessageErrorChunk(message_id=resolved_id, error=ToolExecutionError(message=message))
        # Object streams report parse and validation failures only through collect().
        if not reported and isinstance(source, OwnedStream):
            try:
                await source._raise_for_failure()
            except Exception as error:
                message = await _client_error_message(error, error_mapper)
                yield UIMessageErrorChunk(message_id=resolved_id, error=ToolExecutionError(message=message))

    return generator()


def collect_ui_message(result: Any, message_id: str | None = None) -> UIMessage:
    """Return the latest assistant message of the current turn."""
    for message in reversed(getattr(result, "messages", None) or []):
        if message.role == "assistant":
            return to_ui_message(message, message_id)
        if message.role != "tool":
            break
    return UIMessage(id=message_id or _random_id(), role="assistant", parts=[])
