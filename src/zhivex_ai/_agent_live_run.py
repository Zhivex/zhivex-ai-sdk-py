"""Helpers and per-run state for realtime agent execution."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from ._agent_contracts import (
    AgentCancellationToken,
    AgentContext,
    AgentErrorEvent,
    AgentEvent,
    AgentFinishEvent,
    AgentHooks,
    AgentLiveEvent,
    AgentRunResult,
    AgentSession,
    AgentSummaryUpdateEvent,
    AgentTrace,
)
from ._agent_execution import (
    _await_with_agent_cancellation,
    _call_agent_hooks,
    _call_error_hooks_preserving,
    _now_ms,
    _persist_agent_run_state,
    _raise_if_agent_run_cancelled,
    _record_trace_event,
    _should_refresh_summary,
    _strip_runtime_system_messages,
)
from ._agent_run_state import (
    _agent_run_state_from_result,
    _agent_run_state_from_suspension,
)
from ._agent_segment import _memory_state
from ._agent_skills import _skill_system_message, _SkillActivation
from ._streaming import Broadcast
from .agent_state import AgentRunState, PendingApproval
from .errors import (
    AgentRunCancelled,
    ToolExecutionSuspended,
    ValidationError,
    _CompatRuntimeError,
)
from .types import (
    GenerateTextStep,
    ModelMessage,
    RealtimeSessionConfig,
    ToolCall,
    ToolCallPart,
    ToolChoiceName,
    ToolExecutionError,
    ToolExecutionOptions,
    ToolExecutionResult,
    ToolSet,
)

if TYPE_CHECKING:
    from .agent import Agent


def _validate_live_tool_execution(tool_execution: ToolExecutionOptions | None) -> None:
    if tool_execution is not None and tool_execution.timeout_ms is not None:
        if tool_execution.timeout_ms <= 0:
            raise ValidationError(
                'The "tool_execution.timeout_ms" field must be greater than zero.'
            )


def _live_session_config(
    realtime_config: RealtimeSessionConfig | None,
    *,
    resolved_instructions: str | None,
    active_skill_activations: list[_SkillActivation],
    structured_output_instructions: str | None,
    wrapped_tools: ToolSet,
    tool_choice: str | ToolChoiceName | None,
    provider_options: dict[str, Any] | None,
) -> RealtimeSessionConfig:
    instruction_base = (
        realtime_config.instructions
        if realtime_config is not None
        and realtime_config.instructions is not None
        else resolved_instructions
    )
    combined_instructions = instruction_base
    supplemental_instructions = [
        *(
            _skill_system_message(item.skill)
            for item in active_skill_activations
        ),
        *(
            [structured_output_instructions]
            if structured_output_instructions
            else []
        ),
    ]
    if supplemental_instructions:
        combined_instructions = "\n\n".join(
            [
                text
                for text in [instruction_base, *supplemental_instructions]
                if text
            ]
        )
    live_config = realtime_config or RealtimeSessionConfig(
        instructions=combined_instructions,
        tools=wrapped_tools or None,
        tool_choice=cast(Any, tool_choice),
        provider_options=provider_options,
    )
    if realtime_config is not None:
        live_config = replace(
            live_config,
            instructions=combined_instructions,
            tools=live_config.tools
            if live_config.tools is not None
            else (wrapped_tools or None),
            tool_choice=(
                live_config.tool_choice
                if live_config.tool_choice is not None
                else cast(Any, tool_choice)
            ),
            provider_options=(
                live_config.provider_options
                if live_config.provider_options is not None
                else provider_options
            ),
        )
    return live_config


def _live_tool_timeout_ms(live_tool_execution: ToolExecutionOptions | None, remaining: float | None) -> int | None:
    tool_timeout_ms = (
        live_tool_execution.timeout_ms
        if live_tool_execution is not None
        else None
    )
    if remaining is not None:
        if remaining <= 0:
            raise _CompatRuntimeError("Agent run exceeded max wall time.")
        remaining_ms = max(1, int(remaining * 1000))
        tool_timeout_ms = (
            remaining_ms
            if tool_timeout_ms is None
            else min(tool_timeout_ms, remaining_ms)
        )
    return tool_timeout_ms


def _unknown_live_tool_result(tool_call: ToolCall) -> ToolExecutionResult:
    return ToolExecutionResult(
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        error=ToolExecutionError(
            message=f'Unknown realtime tool "{tool_call.name}".'
        ),
        is_error=True,
    )


def _attach_live_resume_state(
    suspended: ToolExecutionSuspended,
    tool_call: ToolCall,
    *,
    input_messages: list[ModelMessage],
    resolved_instructions: str | None,
    resolved_session: AgentSession,
    transcript: list[ModelMessage],
    tool_results: list[ToolExecutionResult],
) -> None:
    resume_messages = _strip_runtime_system_messages(
        input_messages, resolved_instructions
    )
    setattr(suspended, "_context_indexes", list(range(len(resume_messages))))
    transcript_offset = len(resolved_session.messages)
    resume_messages.extend(transcript[transcript_offset:])
    resume_messages.append(
        ModelMessage(
            role="assistant",
            parts=[ToolCallPart(tool_call=tool_call)],
        )
    )
    suspended.messages = resume_messages
    suspended.tool_results = [
        *tool_results,
        *suspended.tool_results,
    ]


@dataclass(slots=True)
class _LiveRun:
    """Events, limits and terminal state of one realtime agent run."""

    live_agent: Agent[Any, Any]
    resolved_session: AgentSession
    run_id: str
    started_at_ms: int
    live_started: float
    trace: AgentTrace
    broadcast: Broadcast[AgentLiveEvent]
    policies: list[Any]
    effective_hooks: list[AgentHooks]
    live_deps: Any
    live_cancellation_token: AgentCancellationToken | None
    parent_run_id: str | None
    idempotency_key: str | None

    async def emit_agent(self, event: AgentEvent) -> None:
        _record_trace_event(self.trace, event, self.live_agent.trace_event_limit)
        await self.broadcast.publish(event)

    def initial_state(self) -> AgentRunState:
        return AgentRunState(
            run_id=self.run_id,
            agent_name=self.live_agent.name,
            provider=str(getattr(self.live_agent.model, "provider", "")),
            model_id=str(getattr(self.live_agent.model, "model_id", "")),
            session_id=self.resolved_session.id,
            parent_run_id=self.parent_run_id,
            idempotency_key=self.idempotency_key,
            started_at_ms=self.started_at_ms,
            updated_at_ms=self.started_at_ms,
            metadata={"orchestration_path": [self.live_agent.name], "realtime": True},
        )

    def retained_text(self, text: str) -> str:
        for policy in self.policies:
            text = policy.redact_text(text)
        return text

    async def check_cancelled(self) -> None:
        await _raise_if_agent_run_cancelled(
            run_store=self.live_agent.run_store,
            run_id=self.run_id,
            cancellation_token=self.live_cancellation_token,
        )

    def remaining_wall_seconds(self) -> float | None:
        max_wall_time_ms = self.live_agent.run_limits.max_wall_time_ms
        if max_wall_time_ms is None:
            return None
        return max_wall_time_ms / 1000 - (time.monotonic() - self.live_started)

    async def await_boundary(self, awaitable: Awaitable[Any]) -> Any:
        task = asyncio.ensure_future(
            _await_with_agent_cancellation(
                awaitable,
                cancellation_token=self.live_cancellation_token,
                run_id=self.run_id,
            )
        )
        try:
            while not task.done():
                await self.check_cancelled()
                remaining = self.remaining_wall_seconds()
                if remaining is not None and remaining <= 0:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise _CompatRuntimeError("Agent run exceeded max wall time.")
                await asyncio.wait(
                    {task},
                    timeout=min(0.25, remaining) if remaining is not None else 0.25,
                )
            return task.result()
        except BaseException:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            raise

    async def persist_cancelled(self, reason: str | None) -> AgentRunState | None:
        if self.live_agent.run_store is None:
            return None
        current = await self.live_agent.run_store.load(self.run_id)
        if current is None or current.status == "cancelled":
            return current
        cancelled = replace(
            current,
            status="cancelled",
            cancellation_reason=reason,
            updated_at_ms=_now_ms(),
            finished_at_ms=_now_ms(),
        )
        try:
            return await _persist_agent_run_state(self.live_agent.run_store, cancelled)
        except AgentRunCancelled:
            return await self.live_agent.run_store.load(self.run_id)

    async def persist_memory(self) -> None:
        if self.live_agent.memory is not None and _should_refresh_summary(
            self.live_agent.memory, self.resolved_session
        ):
            self.resolved_session.summary = await self.live_agent.memory.summarize(
                session_id=self.resolved_session.id,
                state=_memory_state(self.resolved_session),
                agent=self.live_agent,
            )
            await self.emit_agent(
                AgentSummaryUpdateEvent(summary=self.resolved_session.summary)
            )
        if self.live_agent.memory is not None:
            await self.live_agent.memory.save(
                self.resolved_session.id,
                _memory_state(self.resolved_session),
            )

    async def complete(self, result: AgentRunResult[Any], context: AgentContext[Any], finished_at_ms: int) -> None:
        await _call_agent_hooks(
            self.effective_hooks,
            "on_agent_end",
            context,
            self.live_agent,
            result,
            reverse=True,
        )
        run_state = _agent_run_state_from_result(
            result=result,
            agent=self.live_agent,
            parent_run_id=self.parent_run_id,
            idempotency_key=self.idempotency_key,
            started_at_ms=self.started_at_ms,
            finished_at_ms=finished_at_ms,
        )
        if self.live_agent.run_store is not None:
            run_state = await _persist_agent_run_state(
                self.live_agent.run_store, run_state
            )
        result.state = run_state
        await self.emit_agent(
            AgentFinishEvent(
                run_id=self.run_id,
                session_id=self.resolved_session.id,
                text=result.text,
                finish_reason="stop",
            )
        )

    async def suspend(
        self, suspended: ToolExecutionSuspended, context: AgentContext[Any] | None
    ) -> AgentRunResult[Any]:
        suspended_at_ms = _now_ms()
        self.trace.finished_at_ms = suspended_at_ms
        pending = cast(PendingApproval, suspended.pending_approval)
        run_state = _agent_run_state_from_suspension(
            run_id=self.run_id,
            agent_name=self.live_agent.name,
            session_id=self.resolved_session.id,
            agent=self.live_agent,
            parent_run_id=self.parent_run_id,
            idempotency_key=self.idempotency_key,
            started_at_ms=self.started_at_ms,
            suspended_at_ms=suspended_at_ms,
            suspended=suspended,
            orchestration_path=list(self.trace.orchestration_path),
            session=self.resolved_session,
            context_indexes=getattr(suspended, "_context_indexes", None),
        )
        suspended_result: AgentRunResult[Any] = AgentRunResult(
            run_id=self.run_id,
            agent_name=self.live_agent.name,
            session=self.resolved_session,
            text="",
            finish_reason="tool-calls",
            steps=list(cast(list[GenerateTextStep], suspended.steps)),
            messages=list(cast(list[ModelMessage], suspended.messages)),
            tool_results=list(
                cast(list[ToolExecutionResult], suspended.tool_results)
            ),
            trace=self.trace,
            orchestration_path=list(self.trace.orchestration_path),
            state=run_state,
            provider_finish_reason=pending.reason,
        )
        if context is not None:
            await _call_agent_hooks(
                self.effective_hooks,
                "on_agent_end",
                context,
                self.live_agent,
                suspended_result,
                reverse=True,
            )
        if self.live_agent.run_store is not None:
            run_state = await _persist_agent_run_state(
                self.live_agent.run_store, run_state
            )
            suspended_result.state = run_state
        await self.emit_agent(
            AgentFinishEvent(
                run_id=self.run_id,
                session_id=self.resolved_session.id,
                text="",
                finish_reason="tool-calls",
            )
        )
        return suspended_result

    async def persist_failure(
        self,
        failure_error: Exception,
        last_assistant_text: str,
        tool_results: list[ToolExecutionResult],
        finished_at_ms: int,
    ) -> None:
        if self.live_agent.run_store is not None:
            failed_result: AgentRunResult[Any] = AgentRunResult(
                run_id=self.run_id,
                agent_name=self.live_agent.name,
                session=self.resolved_session,
                text=self.retained_text(last_assistant_text),
                finish_reason="error",
                steps=[],
                messages=list(self.resolved_session.messages),
                tool_results=list(tool_results),
                trace=self.trace,
                orchestration_path=list(self.trace.orchestration_path),
            )
            try:
                await _persist_agent_run_state(
                    self.live_agent.run_store,
                    _agent_run_state_from_result(
                        result=failed_result,
                        agent=self.live_agent,
                        parent_run_id=self.parent_run_id,
                        idempotency_key=self.idempotency_key,
                        started_at_ms=self.started_at_ms,
                        finished_at_ms=finished_at_ms,
                        error=self.retained_text(str(failure_error)),
                    ),
                )
            except AgentRunCancelled as cancelled:
                await self.emit_agent(AgentErrorEvent(error=cancelled))
                raise cancelled from failure_error

    async def report_error(self, context: AgentContext[Any] | None, error: Exception) -> None:
        error_context = context or AgentContext(
            run_id=self.run_id,
            session_id=self.resolved_session.id,
            agent_name=self.live_agent.name,
            deps=self.live_deps,
            session=self.resolved_session,
            cancellation_token=self.live_cancellation_token,
        )
        await _call_error_hooks_preserving(
            self.effective_hooks, error_context, self.live_agent, error
        )
        await self.emit_agent(AgentErrorEvent(error=error))
