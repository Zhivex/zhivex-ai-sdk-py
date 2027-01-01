"""In-memory agent memory and checkpoint storage, independent of execution."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from ._agent_context import _message_text, _recent_window_start
from ._agent_contracts import AgentCheckpoint, AgentMemory, AgentMemoryState, AgentSession, SummaryConfig

if TYPE_CHECKING:
    from .agent import Agent


async def _restore_session_memory(session: AgentSession, memory: AgentMemory) -> None:
    saved = await memory.load(session.id)
    session.messages = list(saved.messages)
    session.summary = saved.summary
    stored_state = saved.metadata.get("state")
    if not isinstance(stored_state, dict):
        stored_state = saved.metadata.get("workflow_state")
    if isinstance(stored_state, dict):
        session.state = {**deepcopy(stored_state), **session.state}
    session.metadata = {**saved.metadata, **session.metadata}


class InMemoryAgentMemory:
    def __init__(self, *, summary_config: SummaryConfig | None = None) -> None:
        self.summary_config = summary_config or SummaryConfig()
        self._store: dict[str, AgentMemoryState] = {}

    async def load(self, session_id: str) -> AgentMemoryState:
        state = self._store.get(session_id)
        if state is None:
            return AgentMemoryState()
        return AgentMemoryState(
            messages=list(state.messages),
            summary=state.summary,
            metadata=dict(state.metadata),
        )

    async def save(self, session_id: str, state: AgentMemoryState) -> None:
        self._store[session_id] = AgentMemoryState(
            messages=list(state.messages),
            summary=state.summary,
            metadata=dict(state.metadata),
        )

    async def summarize(
        self,
        *,
        session_id: str,
        state: AgentMemoryState,
        agent: Agent,
    ) -> str | None:
        if not state.messages:
            return state.summary
        config = self.summary_config
        older_messages = state.messages[: _recent_window_start(state.messages, config.preserve_recent_messages)]
        if not older_messages:
            return state.summary
        existing = state.summary.strip() if state.summary else ""
        chunks = [chunk for chunk in (_message_text([message]) for message in older_messages) if chunk]
        transcript = "\n".join(chunks)
        if not transcript:
            return state.summary
        limit = max(0, config.max_summary_chars)
        prefix = _caller_summary_prefix(existing, chunks, transcript, limit)
        summary = "\n".join(part for part in [prefix, transcript] if part)
        if len(summary) > limit:
            summary = _newest_chars(summary, limit)
        return summary.strip() or None


def _newest_chars(summary: str, limit: int) -> str:
    if limit <= 0:
        return ""
    cut = len(summary) - limit
    tail = summary[cut:]
    if summary[cut - 1] == "\n":
        return tail
    # Prefer starting on a whole line unless that discards most of the budget.
    newline = tail.find("\n")
    return tail[newline + 1 :] if 0 <= newline < limit // 2 else tail


def _caller_summary_prefix(existing: str, chunks: list[str], transcript: str, limit: int) -> str:
    """Return the part of a stored summary that was not generated from this transcript."""
    if not existing:
        return ""
    ends: set[int] = set()
    offset = -1
    for chunk in chunks:
        offset += len(chunk) + 1
        ends.add(offset)
    # Legacy truncation could leave trailing whitespace that strip() removes.
    truncated = len(existing) > limit // 2

    def generated(rest: str) -> bool:
        # Earlier versions appended the transcript again on every refresh and
        # cut the result at the end.
        while rest:
            if len(rest) in ends and transcript.startswith(rest):
                return True
            if truncated and transcript.startswith(rest):
                return True
            restart = rest.find("\n" + chunks[0])
            while restart != -1 and not (restart in ends and transcript.startswith(rest[:restart])):
                restart = rest.find("\n" + chunks[0], restart + 1)
            if restart == -1:
                return False
            rest = rest[restart + 1 :]
        return True

    position = 0
    while position < len(existing):
        if generated(existing[position:]):
            return existing[:position].strip()
        newline = existing.find("\n", position)
        if newline == -1:
            break
        position = newline + 1
    if len(existing) > limit // 2:
        found = transcript.find(existing)
        while found != -1:
            if found + len(existing) in ends:
                return ""
            found = transcript.find(existing, found + 1)
    return existing


class InMemoryAgentCheckpointStore:
    def __init__(self) -> None:
        self._items: list[AgentCheckpoint] = []

    async def save(self, checkpoint: AgentCheckpoint) -> None:
        self._items.append(checkpoint)

    async def get_latest(
        self,
        *,
        session_id: str | None = None,
        run_id: str | None = None,
    ) -> AgentCheckpoint | None:
        items = await self.list(session_id=session_id, run_id=run_id)
        if not items:
            return None
        return max(items, key=lambda item: (item.saved_at_ms, item.step_index))

    async def list(
        self,
        *,
        session_id: str | None = None,
        run_id: str | None = None,
    ) -> list[AgentCheckpoint]:
        items = list(self._items)
        if session_id is not None:
            items = [item for item in items if item.session_id == session_id]
        if run_id is not None:
            items = [item for item in items if item.run_id == run_id]
        return items


InMemoryAgentMemory.__module__ = "zhivex_ai.agent"
InMemoryAgentCheckpointStore.__module__ = "zhivex_ai.agent"
