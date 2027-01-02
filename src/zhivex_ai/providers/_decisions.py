"""Decision adapters for the OpenAI, Gemini and System One wire formats."""

from __future__ import annotations

import json
import math
import mimetypes
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, NoReturn
from urllib.parse import urlparse, urlunparse

from ..decisions import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionJSON,
    DecisionQuestion,
    DecisionRequest,
    DecisionResult,
    PredicateAnswer,
    PredicateQuestion,
    RefusalAnswer,
    ScoreAnswer,
    ScoreQuestion,
)
from .._http import Fetcher, default_fetch
from .._usage import token_count, with_openai_usage_details
from ..errors import (
    ConfigurationError,
    ParseError,
    ProviderHTTPError,
    UnsupportedFeatureError,
    ValidationError,
    _response_headers,
)
from ..runtime import _with_response_retry as with_retry
from ..types import FilePart, ImagePart, TokenUsage

_EPSILON = 1e-4
_GOOGLE_KEY = re.compile(r"[A-Za-z0-9_-]{1,64}")
_VERTEX_HEADERS = {"x-goog-user-project", "x-vertex-ai-llm-shared-request-type"}
_IMAGE_SIGNATURES = {"iVBOR": "image/png", "/9j/": "image/jpeg", "R0lGOD": "image/gif", "UklGR": "image/webp"}
_DASHSCOPE_REGIONS = {
    "dashscope-intl.aliyuncs.com": "ap-southeast-1",
    "dashscope.aliyuncs.com": "cn-beijing",
    "dashscope-us.aliyuncs.com": "us-east-1",
}


@dataclass(frozen=True, slots=True)
class _Profile:
    default_model: str | None
    apis: tuple[str, ...]
    media: frozenset[str]
    max_questions: int | None = None
    max_choices: int | None = None
    max_levels: int | None = None


_IMAGE = frozenset({"image"})
_ALL_MEDIA = frozenset({"image", "audio", "video", "document"})
_PROFILES = {
    "openai": _Profile("gpt-6-luna", ("decisions",), _IMAGE, 400, 255, 10),
    "gemini": _Profile("gemini-decision-2", ("decisions",), _ALL_MEDIA, 1000, 255, 255),
    "vertex": _Profile("gemini-decision-2", ("decisions",), _ALL_MEDIA, 1000, 255, 255),
    "qwen": _Profile("decision-model", ("systemone",), _IMAGE, 16, 255, 255),
    "ollama": _Profile(None, ("systemone",), frozenset({"image", "audio"}), 64, 255, 10),
    # vLLM limits depend on the served checkpoint, so the server enforces them.
    "vllm": _Profile(None, ("systemone", "decisions"), frozenset({"image", "audio", "video"})),
}


@dataclass(slots=True)
class _Media:
    kind: str
    media_type: str | None
    data: str | None = None
    uri: str | None = None

    @property
    def url(self) -> str:
        if self.uri is not None:
            return self.uri
        if not self.media_type:
            raise ValidationError('Decision media sent inline needs a "media_type".')
        return f"data:{self.media_type};base64,{self.data}"


def _media(part: ImagePart | FilePart) -> _Media:
    media_type = part.media_type.lower() if part.media_type else None
    uri: str | None = None
    if isinstance(part, ImagePart):
        data: str | None = part.image
        if data and data.lower().startswith(("http://", "https://", "gs://")):
            data, uri = None, data
    else:
        if part.file_id is not None or part.text is not None or part.document_content is not None:
            raise ValidationError('Decision files accept "data", "file_uri" or "url".')
        data, uri = part.data, part.file_uri or part.url
        if data and uri:
            raise ValidationError("Decision files accept inline data or a URI, not both.")
    if not data and not uri:
        raise ValidationError("Decision media needs inline data or a URI.")
    if data and data.startswith("data:"):
        header, separator, data = data[5:].partition(",")
        if not separator or not header.endswith(";base64") or not data:
            raise ValidationError("Inline decision media must be a base64 data URL.")
        media_type = media_type or header.removesuffix(";base64").lower() or None
    if isinstance(part, ImagePart):
        if not media_type and data:
            media_type = next((t for s, t in _IMAGE_SIGNATURES.items() if data.startswith(s)), None)
        if not media_type and uri:
            guessed = mimetypes.guess_type(urlparse(uri).path)[0]
            media_type = guessed if guessed and guessed.startswith("image/") else None
        if media_type and not media_type.startswith("image/"):
            raise ValidationError(f'ImagePart media type "{media_type}" is not an image.')
        return _Media("image", media_type, data, uri)
    if not media_type:
        raise ValidationError('Decision files need a "media_type".')
    kind = "document" if media_type == "application/pdf" else media_type.split("/")[0]
    if kind not in {"image", "audio", "video"} and media_type != "application/pdf":
        raise UnsupportedFeatureError(f'Decisions do not support media type "{media_type}".')
    return _Media(kind, media_type, data, uri)


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


def _choices(question: ChoiceQuestion) -> dict[str, str | None]:
    choices = question.choices
    return dict(choices) if isinstance(choices, Mapping) else dict.fromkeys(choices)


def _outcomes(question: PredicateQuestion, true_key: str, false_key: str) -> dict[str, str]:
    pairs = ((true_key, question.true_description), (false_key, question.false_description))
    return {key: value for key, value in pairs if value is not None}


# Response parsing


def _invalid(detail: str) -> NoReturn:
    raise ParseError(f"Invalid decision response: {detail}.")


def _number(value: Any, label: str, high: float = 1.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _invalid(f"{label} is not a number")
    if not -_EPSILON <= value <= high + _EPSILON:
        _invalid(f"{label} is outside [0, {high:g}]")
    return float(min(max(value, 0.0), high))


def _distribution(values: Any, keys: list[str], name: str) -> list[float]:
    if not isinstance(values, dict) or set(values) != set(keys):
        _invalid(f'probabilities of "{name}" do not match its options')
    return [_number(values[key], f'probability of "{name}"') for key in keys]


def _answer(name: str, question: DecisionQuestion, raw: Any, probability_key: str) -> DecisionAnswer:
    if not isinstance(raw, dict):
        _invalid(f'missing answer "{name}"')
    expected = "noul" if isinstance(question, PredicateQuestion) and probability_key == "noul" else question.type
    if raw.get("type") != expected:
        _invalid(f'answer "{name}" is not of type {expected}')
    confidence = None if raw.get("confidence") is None else _number(raw["confidence"], "confidence")
    if isinstance(question, PredicateQuestion):
        return PredicateAnswer(_number(raw.get(probability_key), f'probability of "{name}"'), confidence)
    if isinstance(question, ChoiceQuestion):
        keys = list(question.choices)
        choice = raw.get("choice")
        if not isinstance(choice, str) or choice not in keys:
            _invalid(f'answer "{name}" chose an unknown option')
        return ChoiceAnswer(choice, dict(zip(keys, _distribution(raw.get("probabilities"), keys, name), strict=False)), confidence)
    levels = list(question.levels)
    probabilities = _distribution(raw.get("probabilities"), [str(i) for i in range(len(levels))], name)
    score = _number(raw.get("score"), f'score of "{name}"', len(levels) - 1)
    return ScoreAnswer(score, probabilities, levels, confidence)


def _usage(raw: Any) -> TokenUsage | None:
    if not isinstance(raw, dict):
        return None
    inputs = token_count(raw.get("input_tokens"), raw.get("total_input_tokens"))
    outputs = token_count(raw.get("output_tokens"), raw.get("total_output_tokens"))
    total = token_count(raw.get("total_tokens"))
    if total is None and inputs is not None:
        total = inputs + (outputs or 0)
    return with_openai_usage_details(TokenUsage(input_tokens=inputs, output_tokens=outputs, total_tokens=total), raw)


# OpenAI wire format


def _openai_question(name: str, question: DecisionQuestion) -> dict[str, Any]:
    body: dict[str, Any] = {"type": question.type, "name": name, "instructions": question.instructions}
    if isinstance(question, PredicateQuestion):
        # This format has no criteria field, so outcome descriptions join the instructions.
        lines = [question.instructions]
        lines += [f"{key}: {value}" for key, value in _outcomes(question, "True", "False").items()]
        body["instructions"] = "\n".join(lines)
    elif isinstance(question, ChoiceQuestion):
        body["choices"] = [
            {"value": key, **({"description": desc} if desc else {})} for key, desc in _choices(question).items()
        ]
    else:
        body["levels"] = [{"label": level} for level in question.levels]
    return body


def _openai_part(part: Any, native_json: bool) -> dict[str, Any]:
    if isinstance(part, _Media):
        return {"type": "input_image", "image_url": part.url}
    if isinstance(part, DecisionJSON):
        data = part.data
        if native_json and (isinstance(data, dict) or all(isinstance(item, dict) for item in data)):
            return {"type": "input_json", "data": data}
        return {"type": "input_text", "text": _dump(data)}
    return {"type": "input_text", "text": part.text}


def _openai_answers(payload: dict[str, Any], questions: dict[str, DecisionQuestion]) -> dict[str, DecisionAnswer]:
    raw_answers = payload.get("answers")
    if not isinstance(raw_answers, list) or len(raw_answers) != len(questions):
        _invalid("answer count does not match the questions")
    answers: dict[str, DecisionAnswer] = {}
    for (name, question), raw in zip(questions.items(), raw_answers, strict=False):
        if not isinstance(raw, dict) or raw.get("name") != name:
            _invalid(f'expected an answer for "{name}"')
        if raw.get("type") == "refusal":
            answers[name] = RefusalAnswer()
            continue
        entries = raw.get("probabilities")
        if isinstance(entries, list):
            mapped: dict[str, Any] = {}
            for entry in entries:
                value = entry.get("value") if isinstance(entry, dict) else None
                if isinstance(value, bool) or not isinstance(value, (str, int)) or str(value) in mapped:
                    _invalid(f'malformed probabilities for "{name}"')
                mapped[str(value)] = entry.get("probability")
            raw = {**raw, "probabilities": mapped}
        answers[name] = _answer(name, question, raw, "probability")
    return answers


# Keyed wire formats (Gemini and System One)


def _keyed_question(question: DecisionQuestion, provider: str) -> dict[str, Any]:
    google = provider in {"gemini", "vertex"}
    body: dict[str, Any] = {"type": question.type, "instructions": question.instructions}
    if isinstance(question, PredicateQuestion):
        body["type"] = "noul"
        criteria = _outcomes(question, *(("true_description", "false_description") if google else ("true", "false")))
        if criteria:
            body["criteria"] = criteria
    elif isinstance(question, ChoiceQuestion):
        # Google documents "" for bare labels and Qwen requires a string.
        body["criteria"] = {
            key: desc or ("" if google else key if provider == "qwen" else None)
            for key, desc in _choices(question).items()
        }
    else:
        body["criteria"] = list(question.levels)
    return body


def _texts(parts: list[Any]) -> list[str]:
    return [_dump(p.data) if isinstance(p, DecisionJSON) else p.text for p in parts if not isinstance(p, _Media)]


def _google_blocks(parts: list[Any], provider: str) -> str | list[dict[str, Any]]:
    if not any(isinstance(part, _Media) for part in parts):
        return "\n".join(_texts(parts))
    blocks: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, _Media):
            if not part.media_type:
                raise ValidationError(f'Provider "{provider}" decisions need a "media_type" for media.')
            if provider == "gemini" and part.uri and part.uri.lower().startswith("gs://"):
                raise UnsupportedFeatureError('Provider "gemini" decisions do not accept gs:// URIs.')
            source = {"uri": part.uri} if part.uri else {"data": part.data}
            blocks.append({"type": part.kind, **source, "mime_type": part.media_type})
        else:
            text = _texts([part])[0]
            if blocks and blocks[-1]["type"] == "text":
                blocks[-1]["text"] += f"\n{text}"
            else:
                blocks.append({"type": "text", "text": text})
    return blocks


def _system_one_input(parts: list[Any], provider: str) -> dict[str, Any]:
    content = [part for part in parts if not isinstance(part, _Media)]
    media = [part for part in parts if isinstance(part, _Media)]
    body: dict[str, Any] = {}
    if len(content) == 1 and isinstance(content[0], DecisionJSON):
        body["state"] = content[0].data
    elif content:
        body["state"] = "\n".join(_texts(content))
    elif provider == "vllm":
        body["state"] = None
    else:
        raise ValidationError(f'Provider "{provider}" decisions need text or JSON input alongside media.')
    if not media:
        return body
    if provider == "qwen":
        if len(media) > 4:
            raise ValidationError('Provider "qwen" decisions accept at most 4 shared images.')
        body["images"] = [{"url": m.uri} if m.uri else {"data_base64": m.data} for m in media]
    elif provider == "ollama":
        if any(m.uri for m in media):
            raise UnsupportedFeatureError('Provider "ollama" decisions accept inline base64 media only.')
        body["images"] = [m.data for m in media]
    else:
        for m in media:
            body.setdefault({"image": "images", "audio": "audio", "video": "videos"}[m.kind], []).append(m.url)
    return body


@dataclass(slots=True)
class HTTPDecisionModel:
    provider: str
    model_id: str
    api: str
    url: str
    fetch: Fetcher = field(repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def _google(self) -> bool:
        return self.provider in {"gemini", "vertex"}

    @property
    def _openai_format(self) -> bool:
        return self.api == "decisions" and not self._google

    def _parts(self, request: DecisionRequest) -> list[Any]:
        profile = _PROFILES[self.provider]
        allowed = frozenset() if self.provider == "vllm" and self._openai_format else profile.media
        parts: list[Any] = []
        for part in request.input:
            if isinstance(part, (ImagePart, FilePart)):
                media = _media(part)
                if media.kind not in allowed:
                    raise UnsupportedFeatureError(
                        f'Provider "{self.provider}" /{self.api} does not support {media.kind} input.'
                    )
                if media.uri and media.uri.lower().startswith("gs://") and not self._google:
                    raise UnsupportedFeatureError(f'Provider "{self.provider}" decisions do not accept gs:// URIs.')
                parts.append(media)
            else:
                parts.append(part)
        return parts

    def _check_limits(self, questions: Mapping[str, DecisionQuestion]) -> None:
        profile = _PROFILES[self.provider]
        if profile.max_questions and len(questions) > profile.max_questions:
            raise ValidationError(
                f'Provider "{self.provider}" accepts at most {profile.max_questions} decision questions.'
            )
        for name, question in questions.items():
            if isinstance(question, ChoiceQuestion) and profile.max_choices and len(question.choices) > profile.max_choices:
                raise ValidationError(f'Question "{name}" exceeds {profile.max_choices} choices on "{self.provider}".')
            if isinstance(question, ScoreQuestion) and profile.max_levels and len(question.levels) > profile.max_levels:
                raise ValidationError(f'Question "{name}" exceeds {profile.max_levels} levels on "{self.provider}".')

    def _keys(self, questions: Mapping[str, DecisionQuestion]) -> dict[str, str]:
        """Map caller names to wire keys. Google never shows keys to the model."""
        if not self._google or all(_GOOGLE_KEY.fullmatch(name) for name in questions):
            return {name: name for name in questions}
        return {name: f"q{index}" for index, name in enumerate(questions)}

    def _body(self, request: DecisionRequest, keys: dict[str, str]) -> dict[str, Any]:
        parts = self._parts(request)
        body: dict[str, Any] = {"model": self.model_id}
        if self._openai_format:
            content = [_openai_part(part, self.provider == "openai") for part in parts]
            if all(item["type"] == "input_text" for item in content):
                body["input"] = "\n".join(item["text"] for item in content)
            else:
                body["input"] = [{"role": "user", "content": content}]
            body["questions"] = [_openai_question(name, q) for name, q in request.questions.items()]
            return body
        if self._google:
            body["input"] = _google_blocks(parts, self.provider)
        else:
            body.update(_system_one_input(parts, self.provider))
        body["questions"] = {keys[name]: _keyed_question(q, self.provider) for name, q in request.questions.items()}
        return body

    def _answers(
        self, payload: dict[str, Any], questions: dict[str, DecisionQuestion], keys: dict[str, str]
    ) -> dict[str, DecisionAnswer]:
        if self._openai_format:
            return _openai_answers(payload, questions)
        raw = payload.get("answers")
        feedback = payload.get("prompt_feedback")
        if self._google and not raw and isinstance(feedback, dict) and feedback.get("block_reason"):
            return {
                name: RefusalAnswer(str(feedback["block_reason"]), feedback.get("block_reason_message"))
                for name in questions
            }
        if not isinstance(raw, dict):
            _invalid("missing answers")
        return {name: _answer(name, q, raw.get(keys[name]), "noul") for name, q in questions.items()}

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        self._check_limits(request.questions)
        keys = self._keys(request.questions)
        body = self._body(request, keys)
        headers = {"content-type": "application/json", **self.headers}
        options = deepcopy(request.provider_options)
        if self.provider == "vertex":
            extra = options.pop("headers", None) or {}
            if not isinstance(extra, Mapping) or any(str(k).lower() not in _VERTEX_HEADERS for k in extra):
                raise ValidationError(
                    "Vertex decision headers accept X-Goog-User-Project and X-Vertex-AI-LLM-Shared-Request-Type."
                )
            headers.update({k.lower(): str(v) for k, v in extra.items()})
        reserved = {"model", "questions"}
        if self.api == "decisions":
            reserved.add("input")
        else:
            reserved |= {"state", "image", "images", "assets", "audio", "videos"}
        if reserved & options.keys():
            raise ValidationError(f"provider_options cannot override {', '.join(sorted(reserved & options.keys()))}.")
        body.update(options)
        retry = request.options
        response = await with_retry(
            lambda: self.fetch(self.url, headers=headers, json_body=body, timeout_ms=retry.timeout_ms),
            max_retries=retry.max_retries or 0,
            retry_backoff_ms=retry.retry_backoff_ms or 250,
        )
        response_headers = _response_headers(response)
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f'Provider "{self.provider}" decision request failed with status {response.status_code}.',
                response.status_code,
                response_body=await response.text(),
                response_headers=response_headers,
            )
        payload = await response.json()
        if not isinstance(payload, dict):
            _invalid("expected a JSON object")
        request_id = payload.get("request_id") or next(
            (v for k, v in response_headers.items() if k.lower() == "x-request-id"), None
        )
        return DecisionResult(
            answers=self._answers(payload, request.questions, keys),
            provider=self.provider,
            model_id=self.model_id,
            usage=_usage(payload.get("usage")),
            request_id=request_id,
            raw_response=payload,
        )


def decision_model_factory(
    provider: str,
    base_url: str,
    fetch: Fetcher | None,
    *,
    api_key: str | None = None,
    resolve_base: Callable[[], str] | None = None,
) -> Callable[[str | None, str | None], HTTPDecisionModel]:
    """Build the factory stored on a provider adapter. Configuration errors surface on first use."""
    profile = _PROFILES[provider]

    def create(model_id: str | None, api: str | None) -> HTTPDecisionModel:
        model_id = model_id or profile.default_model
        if not model_id:
            raise ValidationError(f'Provider "{provider}" requires a decision model ID.')
        api = api or profile.apis[0]
        if api not in profile.apis:
            raise ValidationError(f'Provider "{provider}" decisions support api={", ".join(profile.apis)}.')
        base = (resolve_base() if resolve_base else base_url).rstrip("/")
        auth: dict[str, str] = {}
        if api_key:
            auth = {"x-goog-api-key": api_key} if provider == "gemini" else {"authorization": f"Bearer {api_key}"}
        if provider in {"gemini", "vertex"}:
            model_id = model_id.removeprefix("models/")
        return HTTPDecisionModel(provider, model_id, api, f"{base}/{api}", fetch or default_fetch, auth)

    return create


def vertex_decision_base(base_url: str, location: str | None, express: bool) -> str:
    if express:
        raise ConfigurationError("Vertex decisions require a standard project configuration.")
    if location is not None and location not in {"global", "us", "eu"}:
        raise ConfigurationError(
            f'Vertex decisions are served from "global", "us" or "eu", not "{location}". '
            'Create the provider with location="global".'
        )
    return base_url


def qwen_decision_base(base_url: str, workspace_id: str | None) -> str:
    parsed = urlparse(base_url)
    region = _DASHSCOPE_REGIONS.get(parsed.hostname or "")
    if region is None:
        return base_url
    if not workspace_id:
        raise ConfigurationError(
            "Qwen decisions use a workspace endpoint. Pass workspace_id to create_qwen() "
            "(or set DASHSCOPE_WORKSPACE_ID), or pass an explicit base_url."
        )
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", workspace_id):
        raise ConfigurationError("Qwen workspace_id must be a single DNS label.")
    return urlunparse(parsed._replace(netloc=f"{workspace_id}.{region}.maas.aliyuncs.com"))
