"""OpenAI-compatible Bedrock routes and API selection."""

from __future__ import annotations

import inspect
import os
import re
from collections.abc import AsyncIterable, Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, cast
from urllib.parse import urlparse

from .._http import Fetcher, ResponseLike, default_fetch
from ..errors import ConfigurationError, ProviderHTTPError, UnsupportedFeatureError, ValidationError, _response_headers
from ..messages import is_callable_tool_definition, serialize_json_value, validate_message_parts
from ..runtime import with_retry
from ..schema import create_schema_adapter
from ..types import (
    GenerateResult,
    ImagePart,
    ModelCapabilities,
    ModelGenerateInput,
    ModelMessage,
    ProviderDataPart,
    StreamEvent,
    StreamProviderDataEvent,
    TextPart,
    ToolCallPart,
    ToolChoiceName,
    ToolResultPart,
)
from ._bedrock_converse import BedrockConverseModel, _schema, buffered_events, cache_marker, is_native
from ._bedrock_profiles import ALL_EFFORTS, API_MODES, BedrockProfile, bedrock_capabilities, bedrock_profile, check_effort, effort_only
from ._chat_completions import ChatCompletionsResultMixin, _image_url, chat_messages
from ._payload import drop_none
from ._stateless_responses import ResponsesProfile, StatelessResponsesModel
from ._url_security import validate_provider_url

ApiKey = str | Callable[[], str | Awaitable[str]]
_CHAT_ROUTE = "bedrock:chat-completions"
_REGION = re.compile(r"[a-z]{2}(-[a-z]+)+-\d+")


def _authorized(fetch: Fetcher, api_key: ApiKey | None) -> Fetcher:
    if api_key is None:
        return fetch

    async def send(url: str, *, headers: dict[str, str], **kwargs: Any) -> ResponseLike:
        key = api_key() if callable(api_key) else api_key
        if inspect.isawaitable(key):
            key = await key
        return await fetch(url, headers={**headers, "authorization": f"Bearer {key}"}, **kwargs)

    return cast(Fetcher, send)


@dataclass
class BedrockResponsesModel(StatelessResponsesModel):
    streams_structured: bool = True

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        if is_native(input) and not self.streams_structured:
            return buffered_events(await self.generate(input))
        return await super().stream(input)


def _responses_profile(profile: BedrockProfile) -> ResponsesProfile:
    gpt, kimi = profile.family == "gpt", profile.family == "kimi"
    known = profile.family != "generic"

    def validate(body: dict[str, Any]) -> None:
        if kimi and (body.get("reasoning") or {}).get("summary") not in (None, "auto"):
            raise UnsupportedFeatureError(f'{profile.label} accepts reasoning.summary "auto" only.')

    return ResponsesProfile(
        f"bedrock:{profile.model}", profile.label, efforts=profile.efforts or ALL_EFFORTS,
        developer_role=gpt, commentary_phase=gpt and profile.later,
        replay_reasoning=not kimi, request_encrypted_reasoning=gpt, validate=validate,
        cache_breakpoints=gpt or kimi, schema=(lambda schema: _schema(profile, schema)) if known and not gpt else None,
    )


def _chat_messages(messages: list[ModelMessage], profile: BedrockProfile) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for message in messages:
        parts: list[Any] = []
        for part in message.parts:
            if isinstance(part, ProviderDataPart) and (
                profile.family != "kimi" or not isinstance(part.data, dict)
                or part.data.get("route_id") != _CHAT_ROUTE or part.data.get("model_id") != profile.model
            ):
                continue
            if isinstance(part, ToolCallPart):
                part = ToolCallPart(tool_call=replace(part.tool_call, input=serialize_json_value(part.tool_call.input)))
            elif isinstance(part, ToolResultPart):
                part = ToolResultPart(tool_result=replace(
                    part.tool_result, output=serialize_json_value(part.tool_result.output)))
            parts.append(part)
        mapped = chat_messages([ModelMessage(role=message.role, parts=parts)], "bedrock")
        if profile.family in ("gpt", "kimi") and message.role in ("user", "system") and any(map(cache_marker, parts)):
            content: list[dict[str, Any]] = []
            for part in parts:
                if isinstance(part, TextPart):
                    block: dict[str, Any] = {"type": "text", "text": part.text}
                    if cache_marker(part):
                        block["prompt_cache_breakpoint"] = {"mode": "explicit"}
                    content.append(block)
                elif isinstance(part, ImagePart):
                    content.append({"type": "image_url", "image_url": {"url": _image_url(part)}})
            mapped[-1]["content"] = content
        result.extend(mapped)
    return result


@dataclass
class BedrockChatModel(ChatCompletionsResultMixin):
    model_id: str
    url: str
    fetch: Fetcher
    profile: BedrockProfile
    capabilities: ModelCapabilities
    provider: str = "bedrock"

    def _body(self, input: ModelGenerateInput, stream: bool) -> dict[str, Any]:
        profile = self.profile
        body = deepcopy(input.provider_options or {})
        for key in ("model", "messages", "stream"):
            if key in body:
                raise UnsupportedFeatureError(f'{profile.label} does not accept provider_options["{key}"].')
        tools = []
        for definition in (input.tools or {}).values():
            if not is_callable_tool_definition(definition):
                raise UnsupportedFeatureError(f"{profile.label} accepts client function tools only.")
            parameters = (_schema(profile, definition.schema) if definition.strict
                          else create_schema_adapter(definition.schema).json_schema())
            tools.append({"type": "function", "function": drop_none({
                "name": definition.name, "description": definition.description,
                "parameters": parameters, "strict": definition.strict,
            })})
        choice: Any = input.tool_choice
        if isinstance(choice, ToolChoiceName):
            choice = {"type": "function", "function": {"name": choice.tool_name}}
        config = input.structured_output
        response_format = None
        if config is not None and config.mode == "native":
            response_format = {"type": "json_schema", "json_schema": drop_none({
                "name": config.name or "response", "description": config.description, "strict": True,
                "schema": _schema(profile, config.schema),
            })}
        limit = "max_completion_tokens" if profile.family in ("gpt", "ergo") else "max_tokens"
        body.update(drop_none({
            "reasoning_effort": effort_only(profile, input.reasoning),
            "temperature": input.temperature, limit: input.max_tokens,
            "tools": [*tools, *(body.get("tools") or [])] or None,
            "tool_choice": choice, "response_format": response_format,
        }))
        check_effort(profile, body.get("reasoning_effort"))
        body.update(model=self.model_id, messages=_chat_messages(input.messages, profile))
        if stream:
            body["stream"] = True
            body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
        return body

    async def _send(self, input: ModelGenerateInput, stream: bool) -> ResponseLike:
        validate_message_parts(self, input.messages)
        body = self._body(input, stream)

        async def request() -> ResponseLike:
            response = await self.fetch(self.url, headers={"content-type": "application/json"}, json_body=body,
                                        timeout_ms=input.timeout_ms, stream=stream)
            if response.status_code >= 400:
                raise ProviderHTTPError(
                    f"{self.profile.label} request failed with status {response.status_code}.", response.status_code,
                    response_body=await response.text(), response_headers=_response_headers(response),
                )
            return response

        return await with_retry(request, max_retries=input.max_retries or 0,
                                retry_backoff_ms=250 if input.retry_backoff_ms is None else input.retry_backoff_ms)

    def _tag(self, data: dict[str, Any]) -> dict[str, Any]:
        return {**data, "route_id": _CHAT_ROUTE, "model_id": self.profile.model}

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        result = await super().generate(input)
        for message in result.messages or []:
            for part in message.parts:
                if isinstance(part, ProviderDataPart):
                    part.data = self._tag(part.data)
        return result

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        if is_native(input) and not self.profile.streams_structured:
            return buffered_events(await self.generate(input))
        events = await super().stream(input)

        async def tagged() -> AsyncIterable[StreamEvent]:
            try:
                async for event in events:
                    if isinstance(event, StreamProviderDataEvent):
                        event = replace(event, data=self._tag(event.data))
                    yield event
            finally:
                close = getattr(events, "aclose", None)
                if close is not None:
                    await close()

        return tagged()


@dataclass
class BedrockRouter:
    client: Any
    injected: bool
    region: str | None
    api_mode: str = "auto"
    api_key: ApiKey | None = field(default=None, repr=False)
    base_url: str | None = None
    fetch: Fetcher | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.api_mode not in API_MODES:
            raise ValidationError(f"api_mode must be one of: {', '.join(API_MODES)}.")
        if self.base_url is not None:
            parsed = urlparse(self.base_url)
            if not parsed.hostname or parsed.query or parsed.fragment:
                raise ValidationError("Bedrock base_url must be an HTTPS URL without query or fragment.")
            self.base_url = validate_provider_url(self.base_url.rstrip("/"), provider="bedrock", purpose="API base",
                                                  allowed_suffixes=(parsed.hostname,))
        self.api_key = self.api_key or os.getenv("AWS_BEARER_TOKEN_BEDROCK") or None

    def _url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        region = self.region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        if not region:
            raise ConfigurationError("Missing AWS region for Bedrock.")
        if not _REGION.fullmatch(region):
            raise ConfigurationError(f'Invalid AWS region "{region}".')
        return f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"

    def model(self, model_id: str, fallback: Callable[[str], Any]) -> Any:
        profile = bedrock_profile(model_id)
        authenticated = self.api_key is not None or self.fetch is not None
        api = self.api_mode
        if api == "auto":
            api = profile.recommended_api if authenticated and not self.injected else "converse"
        if api == "converse":
            if profile.family == "generic":
                return fallback(model_id)
            return BedrockConverseModel(model_id, self.client, profile, bedrock_capabilities(profile))
        if profile.family in ("claude", "nova"):
            raise UnsupportedFeatureError(f'{profile.label} is served through api_mode="converse".')
        if not authenticated:
            raise ConfigurationError(
                f'Bedrock api_mode="{api}" requires api_key, AWS_BEARER_TOKEN_BEDROCK, or a signing fetch.')
        url, fetch = self._url(), _authorized(self.fetch or default_fetch, self.api_key)
        capabilities = bedrock_capabilities(profile, api)
        if api == "chat-completions":
            return BedrockChatModel(model_id, f"{url}/chat/completions", fetch, profile, capabilities)
        return BedrockResponsesModel(
            provider="bedrock", model_id=model_id, wire_model=model_id, url=f"{url}/responses", fetch=fetch,
            capabilities=capabilities, profile=_responses_profile(profile),
            streams_structured=profile.streams_structured,
        )
