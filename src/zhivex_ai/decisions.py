"""Beta cross-provider contract for single-pass decision models.

Bind a model with ``create_decision_model`` and answer typed questions with
``decide``. These symbols live only in this namespace and follow the Beta
compatibility policy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Protocol, TypeAlias, runtime_checkable

from .errors import UnsupportedFeatureError, ValidationError
from .types import FilePart, ImagePart, RetryOptions, TextPart, TokenUsage


@dataclass(slots=True)
class PredicateQuestion:
    """A yes/no question. The answer is the probability of yes."""

    instructions: str
    true_description: str | None = None
    false_description: str | None = None
    type: ClassVar[Literal["predicate"]] = "predicate"


@dataclass(slots=True)
class ChoiceQuestion:
    """Pick one option. ``choices`` is a list of values or a mapping of value to description."""

    instructions: str
    choices: Mapping[str, str | None] | Sequence[str]
    type: ClassVar[Literal["choice"]] = "choice"


@dataclass(slots=True)
class ScoreQuestion:
    """Rate on ordered ``levels``, lowest first. The score is a zero-based level index."""

    instructions: str
    levels: Sequence[str]
    type: ClassVar[Literal["score"]] = "score"


DecisionQuestion: TypeAlias = PredicateQuestion | ChoiceQuestion | ScoreQuestion


@dataclass(slots=True)
class PredicateAnswer:
    probability: float
    confidence: float | None = None
    type: ClassVar[Literal["predicate"]] = "predicate"


@dataclass(slots=True)
class ChoiceAnswer:
    choice: str
    probabilities: dict[str, float]
    confidence: float | None = None
    type: ClassVar[Literal["choice"]] = "choice"


@dataclass(slots=True)
class ScoreAnswer:
    """``score`` is the expected zero-based level; ``probabilities`` follows ``levels``."""

    score: float
    probabilities: list[float]
    levels: list[str]
    confidence: float | None = None
    type: ClassVar[Literal["score"]] = "score"


@dataclass(slots=True)
class RefusalAnswer:
    """The provider declined to answer this question."""

    reason: str | None = None
    message: str | None = None
    type: ClassVar[Literal["refusal"]] = "refusal"


DecisionAnswer: TypeAlias = PredicateAnswer | ChoiceAnswer | ScoreAnswer | RefusalAnswer


@dataclass(slots=True)
class DecisionJSON:
    """Structured input: a JSON object or array."""

    data: Mapping[str, Any] | Sequence[Any]


DecisionPart: TypeAlias = str | TextPart | ImagePart | FilePart | DecisionJSON
DecisionInput: TypeAlias = DecisionPart | Mapping[str, Any] | Sequence[DecisionPart]


@dataclass(slots=True)
class DecisionRequest:
    """A validated request passed from :func:`decide` to a :class:`DecisionModel`.

    ``input`` holds only part objects, choices are a dict and levels are a list.
    """

    input: list[TextPart | ImagePart | FilePart | DecisionJSON]
    questions: dict[str, DecisionQuestion]
    provider_options: dict[str, Any] = field(default_factory=dict)
    options: RetryOptions = field(default_factory=RetryOptions)


@dataclass(slots=True)
class DecisionResult:
    answers: dict[str, DecisionAnswer]
    provider: str
    model_id: str
    usage: TokenUsage | None = None
    request_id: str | None = None
    raw_response: Any = field(default=None, repr=False)


@runtime_checkable
class DecisionModel(Protocol):
    provider: str
    model_id: str

    async def decide(self, request: DecisionRequest) -> DecisionResult: ...


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label} must be a non-empty string.")
    return value


def _optional_text(value: Any, label: str) -> str | None:
    if value is None or value == "":
        return None
    return _text(value, label)


def _json_part(data: Any) -> DecisionJSON:
    if isinstance(data, Mapping):
        data = dict(data)
    elif not isinstance(data, (list, tuple)):
        raise ValidationError("DecisionJSON.data must be a JSON object or array.")
    try:
        return DecisionJSON(json.loads(json.dumps(data, allow_nan=False)))
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Decision input is not JSON serializable: {exc}") from exc


def _normalize_input(value: Any) -> list[TextPart | ImagePart | FilePart | DecisionJSON]:
    if isinstance(value, Mapping):
        return [_json_part(value)]
    items = [value] if isinstance(value, (str, TextPart, ImagePart, FilePart, DecisionJSON)) else value
    if not isinstance(items, (list, tuple)) or not items:
        raise ValidationError("Decision input must be text, a JSON object, or one or more parts.")
    parts: list[TextPart | ImagePart | FilePart | DecisionJSON] = []
    for item in items:
        if isinstance(item, str):
            item = TextPart(text=item)
        if isinstance(item, TextPart):
            parts.append(TextPart(text=_text(item.text, "Decision input text")))
        elif isinstance(item, DecisionJSON):
            parts.append(_json_part(item.data))
        elif isinstance(item, (ImagePart, FilePart)):
            parts.append(item)
        else:
            raise ValidationError(
                f"Unsupported decision input part {type(item).__name__}. Wrap JSON arrays in DecisionJSON."
            )
    return parts


def _normalize_question(name: Any, question: Any) -> DecisionQuestion:
    _text(name, "Decision question name")
    if not isinstance(question, (PredicateQuestion, ChoiceQuestion, ScoreQuestion)):
        raise ValidationError(
            f'Question "{name}" must be a PredicateQuestion, ChoiceQuestion or ScoreQuestion.'
        )
    instructions = _text(question.instructions, f'Instructions of question "{name}"')
    if isinstance(question, PredicateQuestion):
        return PredicateQuestion(
            instructions,
            _optional_text(question.true_description, f'true_description of question "{name}"'),
            _optional_text(question.false_description, f'false_description of question "{name}"'),
        )
    if isinstance(question, ChoiceQuestion):
        raw = question.choices
        if isinstance(raw, Mapping):
            choices = {
                _text(key, "Choice value"): _optional_text(desc, f'Description of choice "{key}"')
                for key, desc in raw.items()
            }
        elif isinstance(raw, (list, tuple)):
            choices = {_text(key, "Choice value"): None for key in raw}
            if len(choices) != len(raw):
                raise ValidationError(f'Question "{name}" has duplicate choices.')
        else:
            raise ValidationError(f'Choices of question "{name}" must be a mapping or a list.')
        if len(choices) < 2:
            raise ValidationError(f'Question "{name}" needs at least two choices.')
        return ChoiceQuestion(instructions, choices)
    if not isinstance(question.levels, (list, tuple)) or len(question.levels) < 2:
        raise ValidationError(f'Question "{name}" needs a list of at least two levels.')
    return ScoreQuestion(instructions, [_text(level, "Score level") for level in question.levels])


def create_decision_model(
    provider: Any, model_id: str | None = None, *, api: Literal["systemone", "decisions"] | None = None
) -> DecisionModel:
    """Bind a decision model to an existing provider's credentials and endpoint.

    ``model_id`` defaults to the provider's documented decision model; Ollama and
    vLLM require it. ``api`` selects the vLLM endpoint (default ``"systemone"``).
    """
    adapter = getattr(provider, "native", None) or getattr(provider, "native_adapter", None) or provider
    factory = getattr(adapter, "_decision_model_factory", None)
    if factory is None:
        name = getattr(provider, "name", type(provider).__name__)
        raise UnsupportedFeatureError(f'Provider "{name}" does not expose decision models.')
    if model_id is not None:
        _text(model_id, "Decision model ID")
    return factory(model_id, api)


async def decide(
    *,
    model: DecisionModel,
    input: DecisionInput,
    questions: Mapping[str, DecisionQuestion],
    provider_options: Mapping[str, Any] | None = None,
    timeout_ms: int | None = None,
    max_retries: int | None = None,
    retry_backoff_ms: int | None = None,
) -> DecisionResult:
    """Answer named questions about one shared input in a single request."""
    if not isinstance(questions, Mapping) or not questions:
        raise ValidationError("decide() requires a non-empty mapping of questions.")
    if provider_options is not None and not isinstance(provider_options, Mapping):
        raise ValidationError("provider_options must be a mapping.")
    request = DecisionRequest(
        input=_normalize_input(input),
        questions={name: _normalize_question(name, question) for name, question in questions.items()},
        provider_options=dict(provider_options or {}),
        options=RetryOptions(timeout_ms=timeout_ms, max_retries=max_retries, retry_backoff_ms=retry_backoff_ms),
    )
    return await model.decide(request)


__all__ = [
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DecisionAnswer",
    "DecisionInput",
    "DecisionJSON",
    "DecisionModel",
    "DecisionPart",
    "DecisionQuestion",
    "DecisionRequest",
    "DecisionResult",
    "PredicateAnswer",
    "PredicateQuestion",
    "RefusalAnswer",
    "ScoreAnswer",
    "ScoreQuestion",
    "create_decision_model",
    "decide",
]
