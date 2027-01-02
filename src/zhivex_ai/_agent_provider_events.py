"""Parsing of provider-managed approvals and tool traces."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from typing import TYPE_CHECKING, Any, cast

from .types import ModelMessage, ToolCall

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


@dataclass(slots=True)
class _ProviderManagedApproval:
    provider: str
    approval_request_id: str
    tool_name: str
    tool_input: Any
    server_label: str | None
    raw_payload: Any


@dataclass(slots=True)
class _ProviderManagedToolTraceEvent:
    provider: str
    event_key: str
    tool_call: ToolCall
    raw_payload: Any


def _decode_provider_managed_arguments(arguments: Any) -> Any:
    if not isinstance(arguments, str):
        return arguments
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return arguments


def _parse_provider_managed_approval_part(part: Any) -> _ProviderManagedApproval | None:
    if getattr(part, "type", None) != "provider-data":
        return None
    provider = str(getattr(part, "provider", "") or "")
    parsed: Any
    if provider == "openai":
        from .providers.openai import parse_openai_provider_data_part

        parsed = parse_openai_provider_data_part(part)
    elif provider == "azure-openai":
        from .providers.azure_openai import parse_azure_openai_provider_data_part

        parsed = parse_azure_openai_provider_data_part(part)
    else:
        return None
    if parsed is None or getattr(parsed, "type", None) != "mcp_approval_request":
        return None
    return _ProviderManagedApproval(
        provider=provider,
        approval_request_id=str(getattr(parsed, "id", "") or ""),
        tool_name=str(getattr(parsed, "name", "") or ""),
        tool_input=_decode_provider_managed_arguments(getattr(parsed, "arguments", "")),
        server_label=str(getattr(parsed, "server_label", "") or "") or None,
        raw_payload=parsed,
    )


def _provider_managed_event_key(provider: str, payload: Any) -> str:
    event_type = str(getattr(payload, "type", "") or payload.__class__.__name__)
    identifier = getattr(payload, "id", None) or getattr(payload, "approval_request_id", None) or getattr(payload, "response_id", None)
    if identifier:
        return f"{provider}:{event_type}:{identifier}"
    try:
        stable_payload = json.dumps(
            asdict(cast("DataclassInstance", payload)) if is_dataclass(payload) and not isinstance(payload, type) else payload,
            sort_keys=True,
            default=str,
        )
    except TypeError:
        stable_payload = repr(payload)
    return f"{provider}:{event_type}:{stable_payload}"


def _parse_provider_managed_tool_trace_part(part: Any) -> _ProviderManagedToolTraceEvent | None:
    if getattr(part, "type", None) != "provider-data":
        return None
    provider = str(getattr(part, "provider", "") or "")
    parsed: Any
    tool_call: ToolCall | None
    if provider == "openai":
        from .providers.openai import (
            openai_provider_data_tool_call,
            parse_openai_provider_data_part,
        )

        parsed = parse_openai_provider_data_part(part)
        tool_call = openai_provider_data_tool_call(parsed) if parsed is not None else None
    elif provider == "azure-openai":
        from .providers.azure_openai import (
            azure_openai_provider_data_tool_call,
            parse_azure_openai_provider_data_part,
        )

        parsed = parse_azure_openai_provider_data_part(part)
        tool_call = azure_openai_provider_data_tool_call(parsed) if parsed is not None else None
    else:
        return None
    if parsed is None or tool_call is None:
        return None
    return _ProviderManagedToolTraceEvent(
        provider=provider,
        event_key=_provider_managed_event_key(provider, parsed),
        tool_call=tool_call,
        raw_payload=parsed,
    )


def _provider_managed_approval_response_message(
    approval: _ProviderManagedApproval,
    *,
    approved: bool,
    reason: str | None = None,
) -> ModelMessage:
    if approval.provider == "openai":
        from .providers.openai import openai_mcp_approval_response

        part = openai_mcp_approval_response(
            approval_request_id=approval.approval_request_id,
            approve=approved,
            reason=reason,
        )
    else:
        from .providers.azure_openai import azure_openai_mcp_approval_response

        part = azure_openai_mcp_approval_response(
            approval_request_id=approval.approval_request_id,
            approve=approved,
            reason=reason,
        )
    return ModelMessage(role="assistant", parts=[part])


# Keep historical pickle paths and module identity.
for _moved in (
    _ProviderManagedApproval,
    _ProviderManagedToolTraceEvent,
    _decode_provider_managed_arguments,
    _parse_provider_managed_approval_part,
    _provider_managed_event_key,
    _parse_provider_managed_tool_trace_part,
    _provider_managed_approval_response_message,
):
    _moved.__module__ = "zhivex_ai.agent"
del _moved
