"""Claude on Vertex: the Anthropic Messages adapter over rawPredict."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterable
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast

from .._http import Fetcher, ResponseLike
from ..errors import ProviderHTTPError, UnsupportedFeatureError, ValidationError
from ..types import (
    AgentCapabilities,
    CountTokensResult,
    GenerateResult,
    GroundedGenerateResult,
    GroundedModelGenerateInput,
    HostedToolDefinition,
    ImagePart,
    ModelCapabilities,
    ModelGenerateInput,
    ModelMessage,
    ProviderDataPart,
    StreamEvent,
    StreamProviderDataEvent,
)
from . import anthropic as _anthropic
from ._chat_completions import _image_url
from ._vertex_native import resource_url

_VERSIONS = ("vertex-2023-10-16", "2026-10-21")
_WEB_SEARCH = "web_search_20250305"
_MAX_BODY_BYTES = 30 * 1024 * 1024
_UNSUPPORTED_OPTIONS = ("fallbacks", "mcp_servers", "anthropic_mcp_beta", "container")
_UNSUPPORTED_TOOLS = ("code_execution", "web_fetch", "advisor", "mcp_")
_VERSION = re.compile(r"claude-([a-z]+)-(\d+)(?:-(\d{1,2}))?(?:[-@]|$)")
_DATA_KEY = "anthropic"

_Input = TypeVar("_Input", ModelGenerateInput, GroundedModelGenerateInput)
_Result = TypeVar("_Result", bound=GenerateResult)


def claude_version(model: str) -> tuple[int, int] | None:
    match = _VERSION.match(model)
    return (int(match[2]), int(match[3] or 0)) if match else None


def claude_locations(model: str) -> tuple[str, ...]:
    """Regional endpoints serve Claude 4.6 and earlier only."""
    version = claude_version(model)
    return ("global", "us", "eu") if version is not None and version > (4, 6) else ()


def _agent_capabilities() -> AgentCapabilities:
    return AgentCapabilities(
        support_tier="tier-b", tool_choice_none=True, named_hosted_tool_choice=True,
        hosted_web_search=True, toolsets=True, hosted_tool_provider_aliases=("anthropic",),
    )


def claude_capabilities(model: str) -> ModelCapabilities:
    version = claude_version(model)
    structured = version is None or version >= (4, 5)
    return replace(
        _anthropic.ANTHROPIC_CAPABILITIES, structured_output=structured, json_mode=structured,
        agent_capabilities=_agent_capabilities(),
    )


def _check_tool(kind: Any) -> None:
    if isinstance(kind, str) and kind.startswith(_UNSUPPORTED_TOOLS):
        raise UnsupportedFeatureError(f'Claude on Vertex does not support the "{kind}" tool.')


def _check_blocks(blocks: Any) -> None:
    for block in blocks if isinstance(blocks, list) else []:
        if not isinstance(block, dict):
            continue
        source = block.get("source")
        if block.get("type") in ("image", "document") and isinstance(source, dict):
            if source.get("type") in ("url", "file"):
                raise UnsupportedFeatureError(
                    "Claude on Vertex requires inline image and document content; URL and Files API sources are unsupported."
                )
            _check_blocks(source.get("content"))
        _check_blocks(block.get("content"))


def _transport(base_url: str, model: str, fetch: Fetcher) -> Fetcher:
    async def send(url: str, *, headers: dict[str, str], json_body: dict[str, Any] | None = None,
                   timeout_ms: int | None, stream: bool = False, **_: Any) -> ResponseLike:
        body = dict(json_body or {})
        version = body.pop("anthropic_version", None)
        for tool in body.get("tools") or []:
            if isinstance(tool, dict):
                _check_tool(tool.get("type"))
                if any(caller != "direct" for caller in tool.get("allowed_callers") or []):
                    raise UnsupportedFeatureError("Claude on Vertex does not support programmatic tool calling.")
        for message in body.get("messages") or []:
            _check_blocks(message.get("content"))
        if body.get("system") == "":
            body.pop("system")
        if url.endswith("/count_tokens"):
            target, action = "count-tokens", "rawPredict"
            body["model"] = model
        else:
            target, action = model, "streamRawPredict" if stream else "rawPredict"
            body.pop("model", None)
            body["stream"] = stream
            body["anthropic_version"] = version or _VERSIONS[0]
        if len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()) > _MAX_BODY_BYTES:
            raise ValidationError("Claude on Vertex request exceeds the 30 MB payload limit.")
        outgoing = {"content-type": "application/json"}
        betas = [beta for beta in headers.get("anthropic-beta", "").split(",")
                 if beta and beta != _anthropic._ANTHROPIC_FAST_MODE_BETA]
        if betas:
            outgoing["anthropic-beta"] = ",".join(betas)
        response = await fetch(
            resource_url(base_url, f"publishers/anthropic/models/{target}:{action}"),
            headers=outgoing, json_body=body, timeout_ms=timeout_ms, stream=stream,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Vertex request failed with status {response.status_code}.", response.status_code,
                response_body=await response.text(), response_headers=dict(getattr(response, "headers", None) or {}),
            )
        return response

    return cast(Fetcher, send)


def _delegate(cls: Any, base_url: str, model: str, fetch: Fetcher, version: str | None) -> Any:
    return cls(
        provider="vertex", model_id=model, api_key="", base_url="https://vertex.invalid",
        anthropic_version=version if version == _VERSIONS[1] else "2023-06-01",
        fetch=_transport(base_url, model, fetch),
    )


def _remap(value: Any, convert: Any) -> Any:
    """Apply ``convert`` to the provider metadata carried by a part or event."""
    for name in ("tool_call", "tool_result"):
        inner = getattr(value, name, None)
        if inner is not None:
            return replace(value, **{name: _remap(inner, convert)})
    metadata = getattr(value, "provider_metadata", None)
    return replace(value, provider_metadata=convert(metadata)) if metadata else value


def _to_vertex(metadata: dict[str, Any]) -> dict[str, Any]:
    return {f"vertex_{key}" if key.startswith("anthropic_") else key: value for key, value in metadata.items()}


def _from_vertex(metadata: dict[str, Any]) -> dict[str, Any]:
    # Signed blocks from the direct Anthropic API are not replayed on Vertex.
    return {key.removeprefix("vertex_"): value for key, value in metadata.items() if not key.startswith("anthropic_")}


def _inbound(messages: list[ModelMessage]) -> list[ModelMessage]:
    def convert(part: Any) -> Any:
        if isinstance(part, ProviderDataPart):
            if part.provider == "vertex" and isinstance(part.data, dict) and isinstance(part.data.get(_DATA_KEY), dict):
                return ProviderDataPart(provider="anthropic", data=part.data[_DATA_KEY])
            return None if part.provider == "anthropic" else part
        part = _remap(part, _from_vertex)
        if isinstance(part, ImagePart) and not part.image.startswith(("http://", "https://", "data:")):
            return replace(part, image=_image_url(part))
        return part

    return [ModelMessage(role=message.role, parts=[p for p in map(convert, message.parts) if p is not None])
            for message in messages]


def _outbound(result: _Result) -> _Result:
    messages = [
        ModelMessage(role=message.role, parts=[
            ProviderDataPart(provider="vertex", data={_DATA_KEY: part.data}) if isinstance(part, ProviderDataPart)
            else _remap(part, _to_vertex)
            for part in message.parts
        ])
        for message in result.messages or []
    ]
    return replace(result, messages=messages)


def _options(options: dict[str, Any] | None) -> dict[str, Any]:
    options = dict(options or {})
    for key in _UNSUPPORTED_OPTIONS:
        if options.get(key) is not None:
            raise UnsupportedFeatureError(f'Claude on Vertex does not support provider_options["{key}"].')
    if options.get("anthropic_version", _VERSIONS[0]) not in _VERSIONS:
        raise ValidationError(f'anthropic_version must be one of: {", ".join(_VERSIONS)}.')
    return options


def _tools(tools: dict[str, Any] | None) -> dict[str, Any] | None:
    if not tools:
        return tools
    mapped: dict[str, Any] = {}
    for key, tool in tools.items():
        if isinstance(tool, HostedToolDefinition):
            _check_tool(tool.type)
            if tool.provider == "vertex":
                tool = replace(tool, provider="anthropic")
            if tool.type == _anthropic._ANTHROPIC_DEFAULT_WEB_SEARCH_TYPE:
                tool = replace(tool, type=_WEB_SEARCH)
        mapped[key] = tool
    return mapped


def _prepare(input: _Input) -> _Input:
    return replace(input, messages=_inbound(input.messages), provider_options=_options(input.provider_options))


@dataclass
class VertexClaudeLanguageModel:
    model_id: str
    wire_model: str
    base_url: str
    fetch: Fetcher
    capabilities: ModelCapabilities
    provider: str = "vertex"

    def _call(self, input: ModelGenerateInput) -> tuple[Any, ModelGenerateInput]:
        prepared = _prepare(input)
        output = prepared.provider_options.get("output_config") if prepared.provider_options else None
        native = prepared.structured_output is not None and prepared.structured_output.mode == "native"
        if not self.capabilities.structured_output and (native or (isinstance(output, dict) and output.get("format"))):
            raise UnsupportedFeatureError(f"Claude on Vertex supports structured output from Claude 4.5; got {self.wire_model}.")
        prepared = replace(prepared, tools=_tools(prepared.tools))
        version = (prepared.provider_options or {}).get("anthropic_version")
        delegate = _delegate(_anthropic.AnthropicLanguageModel, self.base_url, self.wire_model, self.fetch, version)
        delegate.capabilities = self.capabilities
        return delegate, prepared

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        delegate, prepared = self._call(input)
        return _outbound(await delegate.generate(prepared))

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        delegate, prepared = self._call(input)
        events = aiter(await delegate.stream(prepared))

        async def generator() -> AsyncIterable[StreamEvent]:
            try:
                async for event in events:
                    if isinstance(event, StreamProviderDataEvent):
                        yield StreamProviderDataEvent(provider="vertex", data={_DATA_KEY: event.data})
                    else:
                        yield _remap(event, _to_vertex)
            finally:
                close = getattr(events, "aclose", None)
                if close is not None:
                    await close()

        return generator()


@dataclass
class VertexClaudeGroundedModel:
    model_id: str
    wire_model: str
    base_url: str
    fetch: Fetcher
    capabilities: ModelCapabilities
    provider: str = "vertex"

    async def generate(self, input: GroundedModelGenerateInput) -> GroundedGenerateResult:
        prepared = _prepare(input)
        options = dict(prepared.provider_options or {})
        search = options.get("web_search")
        if search is None or search is True or isinstance(search, dict):
            options["web_search"] = {"type": _WEB_SEARCH, **(search if isinstance(search, dict) else {})}
        delegate = _delegate(
            _anthropic.AnthropicGroundedLanguageModel, self.base_url, self.wire_model, self.fetch,
            options.get("anthropic_version"),
        )
        return _outbound(await delegate.generate(replace(prepared, provider_options=options)))


def claude_grounded_model(model_id: str, model: str, base_url: str, fetch: Fetcher) -> VertexClaudeGroundedModel:
    capabilities = replace(_anthropic.ANTHROPIC_GROUNDED_CAPABILITIES, agent_capabilities=_agent_capabilities())
    return VertexClaudeGroundedModel(model_id, model, base_url, fetch, capabilities)


async def count_claude_tokens(base_url: str, model: str, fetch: Fetcher, **kwargs: Any) -> CountTokensResult:
    kwargs.pop("model_id", None)
    options = _options(kwargs.pop("provider_options", None))
    messages = kwargs.pop("messages", None)
    client = _delegate(_anthropic.AnthropicCountTokensClient, base_url, model, fetch, options.get("anthropic_version"))
    return await client.count(
        model_id=model, messages=_inbound(messages) if messages is not None else None,
        tools=_tools(kwargs.pop("tools", None)), provider_options=options, **kwargs,
    )
