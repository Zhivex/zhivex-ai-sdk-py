"""Responses stream item reconciliation for providers with authoritative terminal output."""

from __future__ import annotations

import json
from typing import Any

from ..errors import ValidationError


class ResponsesStreamItems:
    """Buffer replayable reasoning and callable items until a terminal response."""

    def __init__(self, provider_label: str) -> None:
        self._label = provider_label
        self._items: dict[Any, dict[str, Any]] = {}
        self._completed: set[Any] = set()

    def record(self, item: dict[str, Any], index: Any, *, done: bool) -> None:
        key = item.get("id") or item.get("call_id") or index
        previous = self._items.get(key, {})
        if previous and previous.get("type") != item.get("type"):
            raise ValidationError(f"Conflicting {self._label} output item types.")
        if item.get("type") == "function_call":
            for field in ("name", "call_id", "arguments"):
                if (
                    previous.get(field)
                    and item.get(field)
                    and previous[field] != item[field]
                    and (field != "arguments" or key in self._completed)
                ):
                    raise ValidationError(f"Conflicting {self._label} function call metadata.")
        self._items[key] = {**previous, **item}
        if done:
            self._completed.add(key)

    def finish(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        terminal_calls = set()
        for index, item in enumerate(response.get("output") or []):
            if isinstance(item, dict) and item.get("type") in ("reasoning", "function_call"):
                self.record(item, index, done=True)
                if item["type"] == "function_call":
                    key = item.get("id") or item.get("call_id") or index
                    if key in terminal_calls:
                        raise ValidationError(f"Duplicate {self._label} function call.")
                    terminal_calls.add(key)
        output = []
        ids = set()
        for key, item in self._items.items():
            if item.get("type") == "function_call":
                call_id = item.get("call_id") or item.get("id")
                if (
                    response.get("status") != "completed"
                    or item.get("status", "completed") != "completed"
                    or key not in self._completed
                    or ("output" in response and key not in terminal_calls)
                ):
                    raise ValidationError(f"Incomplete {self._label} function call.")
                if (
                    not isinstance(call_id, str)
                    or not call_id.strip()
                    or call_id in ids
                    or not isinstance(item.get("name"), str)
                    or not item["name"].strip()
                ):
                    raise ValidationError(f"{self._label} function calls require a unique ID and a name.")
                ids.add(call_id)
                try:
                    arguments = json.loads(item["arguments"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValidationError(f"Invalid {self._label} function call arguments.") from error
                if not isinstance(arguments, dict):
                    raise ValidationError(f"{self._label} function call arguments must be an object.")
            if key in self._completed:
                output.append(item)
        return output
