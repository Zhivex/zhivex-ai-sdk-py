"""OpenAI GPT-6 transport selection and native parameter policy."""

from __future__ import annotations

from collections.abc import AsyncIterable
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from .._http import ResponseLike
from ..errors import UnsupportedFeatureError, ValidationError
from ..messages import validate_message_parts
from ..runtime import with_retry
from ..types import FilePart, GenerateResult, ModelGenerateInput, StreamEvent
from ._chat_completions import ChatCompletionsResultMixin, _image_url, chat_messages
from ._gpt6_limits import validate_output_limit
from ._model_families import Gpt6Kind, gpt6_base, gpt6_kind
from ._openai_astra63 import ASTRA_63
from ._payload import drop_none
from .openai_compat import (
    OpenAICompatibleLanguageModel, _map_reasoning, _map_structured_output, _parse_json_error,
    _gpt6_responses_options, _validate_openai_response_body,
)


def _chat_file(part: FilePart) -> dict[str, Any]:
    if not part.file_id:
        raise UnsupportedFeatureError("GPT-6 Chat file inputs require a file_id. Use Responses for inline files.")
    return {"type": "file", "file": {"file_id": part.file_id}}


@dataclass
class _OpenAIChat(ChatCompletionsResultMixin):
    model: OpenAICompatibleLanguageModel
    @property
    def provider(self) -> str:  # type: ignore[override]
        return self.model.provider

    async def _send(self, input: ModelGenerateInput, stream: bool) -> ResponseLike:
        body = dict(input.provider_options or {})
        if input.tools or body.get("tools") or body.get("functions") or body.get("multi_agent"):
            raise UnsupportedFeatureError("GPT-6 tool calling requires the Responses API.")
        if "reasoning" in body or "max_tokens" in body:
            raise UnsupportedFeatureError("GPT-6 Chat accepts reasoning_effort and max_completion_tokens.")
        if "include" in body or "previous_response_id" in body:
            raise UnsupportedFeatureError("OpenAI include and previous_response_id require the Responses API.")
        reasoning = _map_reasoning(input, self.provider)
        if reasoning and reasoning.get("effort") is not None:
            body["reasoning_effort"] = reasoning["effort"]
        if input.temperature is not None:
            body["temperature"] = input.temperature
        _validate_openai_response_body({
            **body, "model": self.model.model_id, "reasoning": {"effort": body.get("reasoning_effort")},
        })
        if input.max_tokens is not None:
            if gpt6_base(self.model.model_id) and gpt6_kind(self.model.model_id) == "general":
                validate_output_limit(self.model.model_id, input.max_tokens)
            body["max_completion_tokens"] = input.max_tokens
        structured = _map_structured_output(input)
        if structured is not None:
            schema = dict(structured["format"])
            schema_type = schema.pop("type")
            body["response_format"] = {"type": schema_type, "json_schema": schema}
        if stream:
            body.setdefault("stream_options", {"include_usage": True})
        body.update(model=self.model.model_id, messages=chat_messages(input.messages, self.provider, file_content=_chat_file))
        if stream:
            body["stream"] = True

        async def request() -> ResponseLike:
            response = await self.model.fetch(
                f"{self.model.base_url}/chat/completions", headers=self.model._headers(),
                json_body=drop_none(body), timeout_ms=input.timeout_ms, stream=stream,
            )
            if response.status_code >= 400:
                raise _parse_json_error(self.provider, response.status_code, await response.text(), response=response)
            return response

        backoff = input.retry_backoff_ms if input.retry_backoff_ms is not None else 250
        return await with_retry(request, max_retries=input.max_retries or 0, retry_backoff_ms=backoff)


class OpenAIGpt6LanguageModel(OpenAICompatibleLanguageModel):
    _require_terminal_event = True
    # Set by a dedicated profile or by a caller's capability declaration.
    _kind_override: Gpt6Kind | None = None

    def _prepare(self, input: ModelGenerateInput) -> tuple[str, ModelGenerateInput]:
        validate_message_parts(self, input.messages)
        options = deepcopy(input.provider_options or {})
        mode = options.pop("api_mode", "responses")
        if mode not in ("responses", "chat"):
            raise ValidationError('OpenAI api_mode must be "responses" or "chat".')
        for field in ("model", "stream"):
            if field in options:
                raise ValidationError(f"OpenAI {field} is selected by the model or operation.")
        kind = self._kind_override or (gpt6_kind(self.model_id) if self.provider == "openai" else "general")
        if mode == "chat" and kind != "general":
            raise UnsupportedFeatureError(f'OpenAI model "{self.model_id}" requires the Responses API.')
        if kind == "restricted" and (
            input.tools or input.tool_choice is not None
            or any(options.get(key) for key in ("tools", "tool_choice", "multi_agent", "parallel_tool_calls"))
        ):
            raise UnsupportedFeatureError(f'OpenAI model "{self.model_id}" does not declare tool support.')
        for message in input.messages:
            for part in message.parts:
                if isinstance(part, FilePart) and self.provider == "azure-openai":
                    raise UnsupportedFeatureError("Azure GPT-6.2 and 6.3 accept only text and image inputs.")
                if isinstance(part, FilePart) and (part.media_type or "").strip().lower().startswith(("video/", "audio/")):
                    if kind != "general" or gpt6_base(self.model_id) != ASTRA_63 or mode != "responses":
                        raise UnsupportedFeatureError("Audio and video inputs require GPT-6.3 Astra on Responses.")
                if isinstance(part, FilePart) and part.file_uri:
                    raise UnsupportedFeatureError("OpenAI file inputs use file_id, data or url.")
        if mode == "responses":
            options = _gpt6_responses_options(input, options)
            if self.provider == "azure-openai" and not {"previous_response_id", "conversation"} & options.keys():
                options["include"] = list(dict.fromkeys([*options.get("include", []), "reasoning.encrypted_content"]))
            if any(part.type == "image" for message in input.messages for part in message.parts):
                input = replace(input, messages=[
                    replace(message, parts=[
                        replace(part, image=_image_url(part)) if part.type == "image" else part for part in message.parts
                    ]) for message in input.messages
                ])
        return mode, replace(input, provider_options=options)

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        mode, request = self._prepare(input)
        if mode == "chat":
            return await _OpenAIChat(self).generate(request)
        return await super().generate(request)

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[StreamEvent]:
        mode, request = self._prepare(input)
        if mode == "chat":
            return await _OpenAIChat(self).stream(request)
        return await super().stream(request)
