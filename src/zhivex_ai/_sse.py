from __future__ import annotations

import json
from collections.abc import AsyncIterable
from dataclasses import dataclass
from typing import Any, TypeVar

from .errors import ParseError, ProviderResponseError, _provider_json_error


class _SSEEventTooLargeError(ProviderResponseError, ValueError):
    pass


def decode_sse_json(data: str) -> Any:
    try:
        return json.loads(data)
    except json.JSONDecodeError as error:
        raise _provider_json_error(error) from error


@dataclass(slots=True)
class SSEEvent:
    event: str | None
    data: str


DEFAULT_MAX_SSE_EVENT_BYTES = 1 * 1024 * 1024


async def parse_sse(lines: AsyncIterable[str], *, max_event_bytes: int = DEFAULT_MAX_SSE_EVENT_BYTES) -> AsyncIterable[SSEEvent]:
    event_name: str | None = None
    data_lines: list[str] = []
    data_bytes = 0

    async for line in lines:
        if line == "":
            if data_lines:
                yield SSEEvent(event=event_name, data="\n".join(data_lines))
            event_name = None
            data_lines = []
            data_bytes = 0
            continue

        if line.startswith(":"):
            continue

        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
            continue

        if line.startswith("data:"):
            data = line.removeprefix("data:").strip()
            data_bytes += len(data.encode("utf-8")) + 1
            if data_bytes > max_event_bytes:
                raise _SSEEventTooLargeError(f"SSE event exceeded maximum size of {max_event_bytes} bytes.")
            data_lines.append(data)

    if data_lines:
        yield SSEEvent(event=event_name, data="\n".join(data_lines))


_E = TypeVar("_E", bound=Exception)


def mark_truncated(error: _E) -> _E:
    """Tag an error as a premature stream end while keeping its public type."""
    error._zhivex_truncated_stream = True  # type: ignore[attr-defined]
    return error


def is_truncated_stream_error(error: BaseException) -> bool:
    return getattr(error, "_zhivex_truncated_stream", False) is True


def truncated_stream_error(provider: str) -> ParseError:
    """Build the error for a provider stream that closed before completing."""
    return mark_truncated(ParseError(f"{provider} stream ended without a terminal event."))
