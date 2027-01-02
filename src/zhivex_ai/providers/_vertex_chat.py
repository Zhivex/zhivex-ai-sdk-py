"""Vertex OpenAI-compatible inference, separate from Gemini generateContent."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, cast

from .._http import Fetcher
from ..errors import ProviderHTTPError, UnsupportedFeatureError, _response_headers
from ..messages import validate_message_parts
from ..runtime import with_retry
from ..schema import create_schema_adapter
from ..types import (
    AgentCapabilities,
    ModelCapabilities,
    ModelGenerateInput,
)
from ._chat_completions import ChatCompletionsResultMixin, chat_messages
from ._payload import drop_none

GEMMA_MAAS_MODEL = "google/gemma-4-26b-a4b-it-maas"
MISTRAL_VERTEX_MODELS = frozenset({
    "mistralai/mistral-medium-3", "mistralai/mistral-small-2503", "mistralai/codestral-2",
})
VERTEX_MAAS_TEXT_MODELS = frozenset({
    "openai/gpt-oss-120b-maas",
    "deepseek-ai/deepseek-v3.2-maas",
    "moonshotai/kimi-k2-thinking-maas",
    "zai-org/glm-5-maas",
    "zai-org/glm-5.2-maas",
    "qwen/qwen3-next-80b-a3b-instruct-maas",
    "minimaxai/minimax-m2-maas",
})
VERTEX_MAAS_TEXT_CAPABILITIES = ModelCapabilities(
    streaming=True, tools=False, structured_output=False, json_mode=False,
    tool_choice=False, parallel_tool_calls=False, vision=False, files=False,
    audio_input=False, audio_output=False, embeddings=False, reasoning=False,
    web_search=False,
)


def resolve_maas_model(model_id: str) -> str:
    for model in VERTEX_MAAS_TEXT_MODELS | MISTRAL_VERTEX_MODELS | {GEMMA_MAAS_MODEL}:
        if model_id in {model, model.split("/", 1)[1]}:
            return model
    return model_id


GEMMA_MAAS_CAPABILITIES = ModelCapabilities(
    streaming=True,
    tools=True,
    structured_output=True,
    json_mode=True,
    tool_choice=True,
    vision=True,
    parallel_tool_calls=False,
    files=False,
    audio_input=False,
    audio_output=False,
    embeddings=False,
    reasoning=False,
    web_search=False,
    agent_capabilities=AgentCapabilities(support_tier="tier-b", tool_choice_none=True),
)

GLM_52_MAAS_MODEL = "zai-org/glm-5.2-maas"
GLM_52_MAAS_CAPABILITIES = replace(GEMMA_MAAS_CAPABILITIES, vision=False)


def maas_capabilities(model_id: str) -> ModelCapabilities:
    if model_id == "mistralai/mistral-medium-3":
        return replace(GEMMA_MAAS_CAPABILITIES, structured_output=False, json_mode=False)
    if model_id == "mistralai/mistral-small-2503":
        return replace(VERTEX_MAAS_TEXT_CAPABILITIES, vision=True)
    if model_id == GEMMA_MAAS_MODEL:
        return GEMMA_MAAS_CAPABILITIES
    if model_id == GLM_52_MAAS_MODEL:
        return GLM_52_MAAS_CAPABILITIES
    if model_id == "openai/gpt-oss-120b-maas":
        return replace(GEMMA_MAAS_CAPABILITIES, vision=False)
    return VERTEX_MAAS_TEXT_CAPABILITIES


def _body(model_id: str, input: ModelGenerateInput, stream: bool) -> dict[str, Any]:
    if input.reasoning is not None:
        raise UnsupportedFeatureError(
            "Use the model's native reasoning options for Vertex Chat Completions."
        )
    mapped_tools = []
    for definition in (input.tools or {}).values():
        if getattr(definition, "kind", None) == "hosted":
            raise UnsupportedFeatureError(
                "Vertex Chat Completions accepts client function tools, not Gemini hosted tools."
            )
        definition = cast(Any, definition)
        mapped_tools.append(
            {
                "type": "function",
                "function": drop_none(
                    {
                        "name": definition.name,
                        "description": definition.description,
                        "parameters": create_schema_adapter(
                            definition.schema
                        ).json_schema(),
                        "strict": definition.strict,
                    }
                ),
            }
        )
    choice = input.tool_choice
    response_format = None
    if input.structured_output and input.structured_output.mode == "native":
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": input.structured_output.name or "response",
                "strict": True,
                "schema": create_schema_adapter(
                    input.structured_output.schema
                ).json_schema(),
            },
        }
    body = deepcopy(input.provider_options or {})
    # SDK-owned fields cannot be redirected through native options.
    body.update(
        drop_none(
            {
                "model": model_id,
                "messages": chat_messages(input.messages, "vertex", encode_inline_images=False),
                "stream": stream,
                "max_tokens": input.max_tokens,
                "temperature": input.temperature,
                "tools": mapped_tools or None,
                "tool_choice": choice
                if isinstance(choice, str)
                else {"type": "function", "function": {"name": choice.tool_name}}
                if choice
                else None,
                "response_format": response_format,
            }
        )
    )
    if stream:
        body["stream_options"] = {
            **body.get("stream_options", {}),
            "include_usage": True,
        }
    return body


@dataclass
class VertexChatLanguageModel(ChatCompletionsResultMixin):
    model_id: str
    base_url: str
    fetch: Fetcher
    capabilities: ModelCapabilities
    provider: str = "vertex"
    raw_predict: bool = False

    def _build_body(self, input: ModelGenerateInput, stream: bool) -> dict[str, Any]:
        return _body(self.model_id, input, stream)

    async def _send(self, input: ModelGenerateInput, stream: bool) -> Any:
        validate_message_parts(self, input.messages)
        body = self._build_body(input, stream)
        url = f"{self.base_url}/chat/completions"
        if self.raw_predict:
            publisher, model = self.model_id.split("/", 1)
            body["model"] = model.split("@", 1)[0]
            body.pop("stream_options", None)
            action = "streamRawPredict" if stream else "rawPredict"
            url = f"{self.base_url}/publishers/{publisher}/models/{model}:{action}"

        async def request() -> Any:
            response = await self.fetch(
                url,
                headers={"content-type": "application/json"},
                json_body=body,
                timeout_ms=input.timeout_ms,
                stream=stream,
            )
            if response.status_code >= 400:
                raise ProviderHTTPError(
                    f"Vertex request failed with status {response.status_code}.",
                    response.status_code,
                    response_body=await response.text(),
                    response_headers=_response_headers(response),
                )
            return response

        return await with_retry(
            request,
            max_retries=input.max_retries or 0,
            retry_backoff_ms=input.retry_backoff_ms
            if input.retry_backoff_ms is not None
            else 250,
        )
