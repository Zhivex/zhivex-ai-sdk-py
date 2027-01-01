"""Model-specific serving contracts shared by Gemini and Vertex."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from .._http import ResponseLike
from .._sse import decode_sse_json, parse_sse
from ..errors import ConfigurationError, ProviderHTTPError, UnsupportedFeatureError

NEON = "gemini-4-neon"
HELIUM = "gemini-helium"
# Helium shares Neon's continuation protocol and serving defaults.
NEON_FAMILY = (NEON, HELIUM)
LONG_DECODE = (*NEON_FAMILY, "gemini-4-carbon", "gemini-4-hydrogen")
LIVE = "gemini-4-live"
LIVE_TRANSLATE = "gemini-4-live-translate"
TRANSCRIBE = "gemini-transcribe-1"
LIVE_TRANSCRIBE = "gemini-transcribe-live-1"
DUPLEX = "gemini-live-duplex-1"
BIDI_LIVE = (LIVE, "gemini-live-1")
REALTIME_ONLY = (*BIDI_LIVE, LIVE_TRANSLATE, LIVE_TRANSCRIBE, DUPLEX)
THINKING_LEVELS = {
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-4-argon": ("low", "medium", "high"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    NEON: ("low", "medium", "high", "xhigh"),
    HELIUM: ("minimal", "low", "medium", "high", "xhigh"),
}
# Vertex cyber variants share their base model's thinking levels. Google does not
# document their continuation or caching behavior, so only the levels are inherited.
CYBER_THINKING_LEVELS = {
    f"{model_id}-cyber-permissive": THINKING_LEVELS[model_id]
    for model_id in ("gemini-4-argon", "gemini-4-carbon", NEON, HELIUM)
}
IMPLICIT_CACHE_ONLY = {"gemini-4-carbon", "gemini-4-hydrogen", *NEON_FAMILY}
MAX_SEGMENT_TOKENS = 65_536
MAX_CONTEXT_TOKENS = 1_048_576
SAMPLING_KEYS = {
    "temperature",
    "topP",
    "top_p",
    "topK",
    "top_k",
    "candidateCount",
    "candidate_count",
    "presencePenalty",
    "presence_penalty",
    "frequencyPenalty",
    "frequency_penalty",
}


# Allowlisted Vertex cyber variants share the thinking levels of their base model.
CYBER_MODELS = {
    f"{base}-cyber-permissive": (base, locations) for base, locations in (
        ("gemini-4-argon", ("global", "us", "eu")), ("gemini-4-carbon", ("global", "us")),
        (NEON, ("global", "us", "eu")), (HELIUM, ("global", "us")),
    )
}


def thinking_profile(model_id: str) -> str:
    return CYBER_MODELS[model_id][0] if model_id in CYBER_MODELS else model_id


def vertex_locations(model_id: str) -> tuple[str, ...]:
    if model_id in CYBER_MODELS:
        return CYBER_MODELS[model_id][1]
    return ("global", "us") if model_id == HELIUM else ("global", "us", "eu")


def vertex_location_error(model_id: str) -> str:
    *leading, last = vertex_locations(model_id)
    return f"Vertex {model_id} requires location {', '.join(leading)}, or {last}."


def validate_settings(model_id: str, config: dict[str, Any]) -> None:
    if model_id not in THINKING_LEVELS:
        return
    if SAMPLING_KEYS.intersection(config):
        raise UnsupportedFeatureError(f"{model_id} uses provider-managed sampling.")
    if model_id in IMPLICIT_CACHE_ONLY and {
        "cachedContent",
        "cached_content",
    }.intersection(config):
        raise UnsupportedFeatureError(f"{model_id} supports implicit caching only.")
    if {"thinkingBudget", "thinking_budget"}.intersection(config):
        raise UnsupportedFeatureError(
            f"{model_id} uses thinking levels instead of token budgets."
        )
    for key in ("thinkingLevel", "thinking_level"):
        if key in config and str(config[key]).lower() not in THINKING_LEVELS[model_id]:
            raise UnsupportedFeatureError(
                f"{model_id} does not support thinking level {config[key]!r}."
            )
    for key in ("max_output_tokens", "maxOutputTokens"):
        if model_id in LONG_DECODE and key in config:
            limit = config[key]
            if type(limit) is not int or not 1 <= limit <= MAX_CONTEXT_TOKENS:
                raise ConfigurationError(
                    "Gemini 4 max output tokens must be between 1 and 1,048,576."
                )
    for key in (
        "thinkingConfig",
        "thinking_config",
        "generationConfig",
        "generation_config",
    ):
        if isinstance(config.get(key), dict):
            validate_settings(model_id, config[key])


def validate_interaction(body: dict[str, Any]) -> None:
    model_id = body.get("model")
    if model_id in REALTIME_ONLY:
        raise UnsupportedFeatureError(f"{model_id} requires a realtime model.")
    if not isinstance(model_id, str) or model_id not in THINKING_LEVELS:
        return
    validate_settings(model_id, body)
    turns = body.get("input")
    if isinstance(turns, list):
        latest = next((turn for turn in reversed(turns) if turn), None)
        if isinstance(latest, dict) and (
            latest.get("type") == "model_output" or latest.get("role") == "model"
        ):
            raise UnsupportedFeatureError(
                f"{model_id} does not support model-output prefill."
            )
    if model_id in LONG_DECODE:
        if body.get("background") and body.get("store") is False:
            raise ConfigurationError(
                "Gemini 4 background Interactions require store=true."
            )
        if "continuation_token" in body:
            if (
                not isinstance(body["continuation_token"], str)
                or not body["continuation_token"]
            ):
                raise ConfigurationError("Expected a non-empty continuation token.")
            if body.get("store") is False:
                valid = "input" in body and not body.get("previous_interaction_id")
            else:
                valid = (
                    bool(body.get("previous_interaction_id")) and "input" not in body
                )
            if not valid:
                raise ConfigurationError(
                    "Invalid stored or stateless Interactions continuation."
                )


def _invalid(message: str) -> ProviderHTTPError:
    return ProviderHTTPError(f"Gemini 4 {message}.", 502)


def next_token(value: Any, seen: set[str], *, segment_size: int = MAX_SEGMENT_TOKENS) -> str:
    if not isinstance(value, str) or not value or value in seen:
        raise _invalid("returned a missing or repeated continuation token")
    if len(seen) >= MAX_CONTEXT_TOKENS // segment_size - 1:
        raise _invalid("exceeded the maximum number of continuation segments")
    seen.add(value)
    return value


def _candidate(payload: dict[str, Any]) -> dict[str, Any]:
    candidates = payload.get("candidates", [])
    if not isinstance(candidates, list):
        raise _invalid("returned invalid candidates")
    return next(
        (c for c in candidates if isinstance(c, dict) and c.get("index", 0) == 0), {}
    )


def _usage(total: dict[str, int], segment: dict[str, Any]) -> None:
    for field, alias in (
        ("promptTokenCount", "prompt_token_count"),
        ("candidatesTokenCount", "candidates_token_count"),
        ("totalTokenCount", "total_token_count"),
        ("thoughtsTokenCount", "thoughts_token_count"),
        ("cachedContentTokenCount", "cached_content_token_count"),
        ("toolUsePromptTokenCount", "tool_use_prompt_token_count"),
    ):
        value = segment.get(field, segment.get(alias))
        if isinstance(value, int):
            total[field] = total.get(field, 0) + value


async def generate_content(
    send: Callable[[str | None], Awaitable[ResponseLike]],
    *,
    model_id: str,
    grounding_candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    token = None
    seen: set[str] = set()
    parts: list[Any] = []
    usage: dict[str, int] = {}
    while True:
        payload = await (await send(token)).json()
        if not isinstance(payload, dict) or "error" in payload:
            raise _invalid("returned an invalid response")
        candidate = _candidate(payload)
        if grounding_candidates is not None:
            grounding_candidates.append(candidate)
        reason = candidate.get("finishReason", candidate.get("finish_reason"))
        segment_usage = (
            payload.get("usageMetadata") or payload.get("usage_metadata") or {}
        )
        _usage(usage, segment_usage)
        if not seen:
            initial = segment_usage.get(
                "initialPromptTokenCount", usage.get("promptTokenCount")
            )
            if initial is not None:
                usage["initialPromptTokenCount"] = initial
        parts.extend((candidate.get("content") or {}).get("parts", []))
        if reason != "CONTINUATION":
            if (
                seen
                and not candidate
                and not (payload.get("promptFeedback") or {}).get("blockReason")
            ):
                raise _invalid("returned a continuation segment without a candidate")
            if candidate:
                payload = {
                    **payload,
                    "candidates": [
                        {
                            **candidate,
                            "finishReason": reason,
                            "content": {
                                **(candidate.get("content") or {}),
                                "parts": parts,
                            },
                        }
                    ],
                }
            return {**payload, "usageMetadata": usage}
        token = next_token(
            candidate.get("continuationToken", candidate.get("continuation_token")),
            seen,
            segment_size=32_768 if model_id == "gemini-4-carbon" else MAX_SEGMENT_TOKENS,
        )


@asynccontextmanager
async def response_events(response: ResponseLike):
    lines = aiter(response.iter_lines())
    try:
        yield parse_sse(lines)
    finally:
        close = getattr(lines, "aclose", None)
        if close is not None:
            await close()


async def stream_content(
    first: ResponseLike,
    send: Callable[[str | None], Awaitable[ResponseLike]],
) -> AsyncGenerator[dict[str, Any], None]:
    response = first
    seen: set[str] = set()
    usage: dict[str, int] = {}
    while True:
        reason = checkpoint = None
        latest_usage: dict[str, Any] = {}
        blocked = False
        async with response_events(response) as frames:
            async for event in frames:
                if event.data == "[DONE]":
                    break
                try:
                    payload = decode_sse_json(event.data)
                except ValueError as error:
                    raise _invalid("returned invalid streaming JSON") from error
                if not isinstance(payload, dict) or "error" in payload:
                    raise _invalid("returned an invalid streaming response")
                candidate = _candidate(payload)
                new_reason = candidate.get("finishReason", candidate.get("finish_reason"))
                parts = (candidate.get("content") or {}).get("parts", [])
                if reason is not None and (parts or new_reason not in (None, reason)):
                    raise _invalid("returned inconsistent streaming segment metadata")
                reason = new_reason or reason
                new_token = candidate.get("continuationToken", candidate.get("continuation_token"))
                latest_usage = payload.get(
                    "usageMetadata", payload.get("usage_metadata", latest_usage)
                )
                blocked = blocked or bool(
                    (payload.get("promptFeedback") or {}).get("blockReason")
                )
                if parts:
                    yield {"candidates": [{"content": {"parts": parts}}]}
                if isinstance(new_token, str) and new_token and new_token != checkpoint:
                    checkpoint = new_token
                    yield {"segmentContinuationToken": checkpoint}
        _usage(usage, latest_usage)
        if not reason and not blocked:
            raise _invalid("stream ended without a terminal response")
        if reason != "CONTINUATION" or blocked:
            yield {
                "candidates": [{"finishReason": "SAFETY" if blocked else reason}],
                "usageMetadata": usage,
            }
            return
        response = await send(next_token(checkpoint, seen))


def _next_interaction(
    body: dict[str, Any], state: dict[str, Any], seen: set[str]
) -> dict[str, Any]:
    segment_size = 32_768 if body.get("model") == "gemini-4-carbon" and not body.get("stream") else MAX_SEGMENT_TOKENS
    token = next_token(state.get("continuation_token"), seen, segment_size=segment_size)
    result = {**body, "continuation_token": token}
    if body.get("store") is not False:
        if not state.get("id"):
            raise _invalid("returned a stored continuation without an interaction ID")
        result.pop("input", None)
        result["previous_interaction_id"] = state["id"]
    return result


def _add_interaction_usage(total: dict[str, int], segment: dict[str, Any]) -> None:
    for key, value in (segment.get("usage") or {}).items():
        if "token" in key and type(value) is int:
            total[key] = total.get(key, 0) + value


async def _interaction_frames(
    first: ResponseLike,
    body: dict[str, Any],
    send: Callable[[dict[str, Any]], Awaitable[ResponseLike]],
) -> AsyncIterator[bytes]:
    response = first
    seen: set[str] = set()
    usage: dict[str, int] = {}
    while True:
        state: dict[str, Any] = {}
        terminal = False
        async with response_events(response) as frames:
            async for frame in frames:
                if frame.data == "[DONE]":
                    continue
                payload = decode_sse_json(frame.data)
                if not isinstance(payload, dict):
                    raise _invalid("returned invalid Interactions streaming data")
                kind = payload.get("event_type") or frame.event
                interaction = payload.get("interaction")
                if isinstance(interaction, dict):
                    state.update(interaction)
                if "continuation_token" in payload:
                    state["continuation_token"] = payload["continuation_token"]
                if kind in {
                    "interaction.completed",
                    "interaction.failed",
                    "interaction.cancelled",
                    "interaction.incomplete",
                    "error",
                }:
                    terminal = True
                    _add_interaction_usage(usage, state)
                    if state.get("status") == "requires_continuation":
                        continue
                    if seen and usage and isinstance(interaction, dict):
                        payload = {
                            **payload,
                            "interaction": {**interaction, "usage": usage},
                        }
                name = f"event: {frame.event}\n" if frame.event else ""
                yield f"{name}data: {json.dumps(payload)}\n\n".encode()
        if not terminal:
            raise _invalid("Interactions stream ended without a terminal event")
        if state.get("status") != "requires_continuation":
            return
        response = await send(_next_interaction(body, state, seen))


async def create_interaction(
    body: dict[str, Any],
    send: Callable[[dict[str, Any]], Awaitable[ResponseLike]],
) -> dict[str, Any]:
    from httpx import Response

    from .._http import StreamingResponse

    auto = body.get("model") in LONG_DECODE and not body.get("background")
    if body.get("model") in LONG_DECODE:
        body = dict(body)
        auto = body.pop("automatic_continuation", True) and auto
    response = await send(body)
    if body.get("stream"):
        if auto:
            # Keep the native ResponseLike contract and its bounded buffering policy.
            headers = {
                name: value
                for name, value in (response.headers or {}).items()
                if name.lower()
                not in {"content-encoding", "content-length", "transfer-encoding"}
            }
            response = StreamingResponse(
                Response(
                    response.status_code,
                    headers=headers,
                    content=_interaction_frames(response, body, send),
                )
            )
        return {"stream": response}
    state = await response.json()
    if not auto or state.get("status") != "requires_continuation":
        return state
    outputs: list[Any] = []
    steps: list[Any] = []
    usage: dict[str, int] = {}
    seen: set[str] = set()
    while True:
        outputs.extend(state.get("outputs") or [])
        steps.extend(state.get("steps") or [])
        _add_interaction_usage(usage, state)
        if state.get("status") != "requires_continuation":
            return {
                **state,
                "outputs": outputs,
                **({"steps": steps} if steps else {}),
                **({"usage": usage} if usage else {}),
            }
        state = await (await send(_next_interaction(body, state, seen))).json()
