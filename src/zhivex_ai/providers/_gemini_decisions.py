"""Gemini Decisions v1beta. Keep native question keys and answer distributions."""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .._http import Fetcher
from ..errors import ParseError, ProviderHTTPError, ValidationError, _response_headers
from ..runtime import _with_response_retry as with_retry
from ..types import RetryOptions


@dataclass(slots=True)
class GeminiDecisionsClient:
    api_key: str = field(repr=False)
    base_url: str
    fetch: Fetcher

    async def create(
        self, body: dict[str, Any], options: RetryOptions | None = None
    ) -> dict[str, Any]:
        request = deepcopy(body)
        request.setdefault("model", "gemini-decision-2")
        questions = request.get("questions")
        if not isinstance(questions, dict) or not questions or not request.get("input"):
            raise ValidationError(
                "Gemini Decisions requires input and a non-empty questions object."
            )
        for key, question in questions.items():
            if (
                not key
                or not isinstance(question, dict)
                or not question.get("type")
                or not question.get("instructions")
            ):
                raise ValidationError(
                    "Each decision requires a name, type and instructions."
                )
        opts = options or RetryOptions()
        response = await with_retry(
            lambda: self.fetch(
                f"{self.base_url}/decisions",
                headers={
                    "x-goog-api-key": self.api_key,
                    "content-type": "application/json",
                },
                json_body=request,
                timeout_ms=opts.timeout_ms,
            ),
            max_retries=opts.max_retries or 0,
            retry_backoff_ms=opts.retry_backoff_ms or 250,
        )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Gemini Decisions failed with status {response.status_code}.",
                response.status_code,
                response_body=await response.text(),
                response_headers=_response_headers(response),
            )
        payload = await response.json()
        answers = payload.get("answers") if isinstance(payload, dict) else None
        if not isinstance(answers, dict) or any(
            not isinstance(answers.get(key), dict) for key in questions
        ):
            raise ParseError("Gemini Decisions returned incomplete answers.")
        return payload
