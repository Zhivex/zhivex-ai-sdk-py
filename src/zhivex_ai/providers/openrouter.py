from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
import os
from typing import Any, TypeVar

from .._http import Fetcher, ResponseLike, default_fetch
from ..errors import ProviderHTTPError, UnsupportedFeatureError, ValidationError, _response_headers
from ..messages import validate_message_parts
from ..runtime import with_retry
from ..schema import create_schema_adapter
from ..types import (
    AgentCapabilities,
    HostedToolDefinition,
    LanguageModel,
    ModelCapabilities,
    ModelGenerateInput,
    PortableSupport,
    ToolChoiceName,
)
from ._chat_completions import ChatCompletionsResultMixin, chat_messages
from ._openrouter_media import install_openrouter_media
from .base import create_provider_bundle
from .openai_compat import create_openai_compatible_provider


_SOL_ROUTE = "openai/gpt-6.2-sol"
_SOL_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _sol_capabilities() -> ModelCapabilities:
    return ModelCapabilities(
        streaming=True,
        tools=True,
        structured_output=True,
        json_mode=True,
        tool_choice=True,
        parallel_tool_calls=False,
        vision=True,
        files=False,
        audio_input=False,
        audio_output=False,
        embeddings=False,
        reasoning=True,
        web_search=True,
        agent_capabilities=AgentCapabilities(
            support_tier="tier-c",
            tool_choice_none=True,
            hosted_web_search=True,
        ),
    )


@dataclass
class _OpenRouterSol(ChatCompletionsResultMixin):
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher
    model_id: str = _SOL_ROUTE
    provider: str = "openrouter"
    capabilities: ModelCapabilities = field(default_factory=_sol_capabilities)

    def _body(self, input: ModelGenerateInput, stream: bool) -> dict[str, Any]:
        validate_message_parts(self, input.messages)
        body = deepcopy(input.provider_options or {})
        structured = input.structured_output
        if structured and structured.mode == "native":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": structured.name or "response",
                    "strict": True,
                    "schema": create_schema_adapter(structured.schema).json_schema(),
                },
            }
        fmt = body.get("response_format")
        if isinstance(fmt, dict) and fmt.get("type") in {"json_schema", "json_object"}:
            # Not every upstream endpoint enforces JSON output for this model.
            routing = body.get("provider") or {}
            if not isinstance(routing, dict):
                raise ValidationError("OpenRouter provider routing must be an object.")
            body["provider"] = {"require_parameters": True, **routing}
        if body.get("parallel_tool_calls"):
            raise UnsupportedFeatureError(
                f"{_SOL_ROUTE} does not support parallel_tool_calls."
            )
        reasoning = body.get("reasoning", {})
        if not isinstance(reasoning, dict):
            raise ValidationError("OpenRouter reasoning must be an object.")
        if input.reasoning:
            if input.reasoning.effort is not None:
                reasoning["effort"] = input.reasoning.effort
            if input.reasoning.budget_tokens is not None:
                reasoning["max_tokens"] = input.reasoning.budget_tokens
        if (
            "effort" in reasoning and reasoning["effort"] not in _SOL_EFFORTS
        ) or reasoning.get("enabled") is False:
            raise UnsupportedFeatureError(
                f"{_SOL_ROUTE} requires reasoning with a supported effort."
            )
        if reasoning:
            body["reasoning"] = reasoning
        if input.tools:
            tools: list[dict[str, Any]] = []
            for tool in input.tools.values():
                if isinstance(tool, HostedToolDefinition):
                    if tool.provider not in {None, self.provider}:
                        raise UnsupportedFeatureError(
                            f"OpenRouter cannot run a hosted tool for {tool.provider}."
                        )
                    if tool.config is not None and not isinstance(tool.config, dict):
                        raise ValidationError(
                            "OpenRouter hosted tool config must be an object."
                        )
                    tools.append({**(tool.config or {}), "type": tool.type})
                else:
                    function: dict[str, Any] = {
                        "name": tool.name,
                        "parameters": create_schema_adapter(tool.schema).json_schema(),
                    }
                    if tool.description is not None:
                        function["description"] = tool.description
                    tools.append({"type": "function", "function": function})
            body["tools"] = tools
        if isinstance(input.tool_choice, ToolChoiceName):
            body["tool_choice"] = {
                "type": "function",
                "function": {"name": input.tool_choice.tool_name},
            }
        elif input.tool_choice is not None:
            body["tool_choice"] = input.tool_choice
        if input.temperature is not None:
            body["temperature"] = input.temperature
        if input.max_tokens is not None:
            body["max_tokens"] = input.max_tokens
        body.update(
            model=self.model_id,
            messages=chat_messages(input.messages, self.provider),
            stream=stream,
        )
        if stream:
            body["stream_options"] = {
                **body.get("stream_options", {}),
                "include_usage": True,
            }
        return body

    async def _send(self, input: ModelGenerateInput, stream: bool) -> ResponseLike:
        body = self._body(input, stream)

        async def request() -> ResponseLike:
            response = await self.fetch(
                f"{self.base_url}/chat/completions",
                headers={
                    "authorization": f"Bearer {self.api_key}",
                    "content-type": "application/json",
                },
                json_body=body,
                stream=stream,
                timeout_ms=input.timeout_ms,
            )
            if response.status_code >= 400:
                raise ProviderHTTPError(
                    f"OpenRouter request failed with status {response.status_code}.",
                    response.status_code,
                    response_body=await response.text(),
                    response_headers=_response_headers(response),
                )
            return response

        return await with_retry(
            request,
            max_retries=input.max_retries or 0,
            retry_backoff_ms=250
            if input.retry_backoff_ms is None
            else input.retry_backoff_ms,
        )


_Model = TypeVar("_Model")


def _exclude_sol(
    factory: Callable[[str], _Model] | None,
) -> Callable[[str], _Model] | None:
    if factory is None:
        return None

    def select(model_id: str) -> _Model:
        if model_id == _SOL_ROUTE:
            raise UnsupportedFeatureError(f"{_SOL_ROUTE} is a language model.")
        return factory(model_id)

    return select


def create_openrouter(
    *,
    api_key: str | None = None,
    base_url: str = "https://openrouter.ai/api/v1",
    fetch: Fetcher | None = None,
):
    resolved_key = api_key or os.getenv("OPENROUTER_API_KEY")
    native = create_openai_compatible_provider(
        provider_name="openrouter",
        env_var="OPENROUTER_API_KEY",
        api_key=resolved_key,
        base_url=base_url,
        fetch=fetch,
        supports_speech=True,
        speech_transport="chat_audio",
    )
    assert resolved_key is not None  # Validated during provider construction.
    default_language_model = native.language_model_factory

    def language_model(model_id: str) -> LanguageModel:
        if model_id == _SOL_ROUTE:
            return _OpenRouterSol(
                resolved_key, base_url.rstrip("/"), fetch or default_fetch
            )
        return default_language_model(model_id)

    native.language_model_factory = language_model
    native.embedding_model_factory = _exclude_sol(native.embedding_model_factory)
    install_openrouter_media(native, api_key=resolved_key, base_url=base_url, fetch=fetch or default_fetch)
    native.speech_model_factory = _exclude_sol(native.speech_model_factory)
    native.transcription_model_factory = _exclude_sol(native.transcription_model_factory)
    return create_provider_bundle(
        name="openrouter",
        native=native,
        agent_capabilities=native.language_model("").capabilities.agent_capabilities
        or AgentCapabilities(),
        portable_support=PortableSupport(
            text_generation=True,
            streaming=True,
            structured_output=True,
            tools=True,
            embeddings=True,
            grounding=False,
            retrieval=True,
            transcription=True,
            speech=True,
            portable_badge=False,
            tier="native-only",
        ),
    )
