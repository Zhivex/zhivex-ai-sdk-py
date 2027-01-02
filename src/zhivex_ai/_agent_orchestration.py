"""Lifecycle of one agent run: claiming, handoffs, completion and failure handling."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from ._agent_contracts import (
    AgentCancellationToken,
    AgentCheckpoint,
    AgentContext,
    AgentDelegationFinishEvent,
    AgentDelegationStartEvent,
    AgentErrorEvent,
    AgentEvent,
    AgentFinishEvent,
    AgentHandoff,
    AgentHandoffEvent,
    AgentHandoffFailedEvent,
    AgentHandoffRequestedEvent,
    AgentHandoffResolvedEvent,
    AgentHooks,
    AgentRunResult,
    AgentSession,
    AgentTrace,
    AgentTraceSegment,
)
from ._agent_execution import (
    _call_agent_hooks,
    _call_error_hooks_preserving,
    _merge_usage,
    _now_ms,
    _persist_agent_run_state,
    _record_trace_event,
)
from ._agent_run_state import (
    _agent_run_result_from_state,
    _agent_run_state_from_result,
    _agent_run_state_from_suspension,
)
from ._tracing import emit_for_run
from .agent_state import AgentRunState, PendingApproval
from .errors import (
    AgentEventDeliveryError,
    AgentRunCancelled,
    ToolExecutionSuspended,
    ValidationError,
    _CompatRuntimeError,
)
from .runtime import ExecutionBudget
from .skills import SkillArtifact
from .types import GenerateTextStep, ModelMessage, TokenUsage, ToolExecutionResult

if TYPE_CHECKING:
    from .agent import Agent, AgentRuntime


async def _claim_initial_run_state(
    agent: Agent[Any, Any],
    resolved_session: AgentSession,
    *,
    run_id: str,
    started_at_ms: int,
    parent_run_id: str | None,
    idempotency_key: str | None,
) -> AgentRunResult[Any] | None:
    """Persist the initial state, or return the run that already owns the idempotency key."""
    initial_state = AgentRunState(
        run_id=run_id,
        agent_name=agent.name,
        provider=str(getattr(agent.model, "provider", "")),
        model_id=str(getattr(agent.model, "model_id", "")),
        session_id=resolved_session.id,
        parent_run_id=parent_run_id,
        idempotency_key=idempotency_key,
        started_at_ms=started_at_ms,
        updated_at_ms=started_at_ms,
        metadata={"orchestration_path": [agent.name]},
    )
    if agent.run_store is not None:
        if idempotency_key:
            claim_idempotency_key = getattr(agent.run_store, "claim_idempotency_key", None)
            if not callable(claim_idempotency_key):
                raise ValidationError(
                    "Idempotent agent runs require an AgentRunStore with atomic "
                    "claim_idempotency_key(...)."
                )
            claimed_state = await claim_idempotency_key(initial_state)
            if claimed_state.run_id != run_id:
                return _agent_run_result_from_state(
                    claimed_state,
                    resolved_session,
                    agent=agent,
                )
        else:
            await agent.run_store.save(initial_state)
    return None


async def _run_within_budget(
    run_segment: Callable[[], Awaitable[AgentRunResult[Any]]],
    run_budget: ExecutionBudget | None,
) -> AgentRunResult[Any]:
    if run_budget is None:
        return await run_segment()
    else:
        try:
            remaining_seconds = run_budget.remaining_seconds()
        except TimeoutError as error:
            raise _CompatRuntimeError("Agent run exceeded max wall time.") from error
        try:
            async with asyncio.timeout(remaining_seconds):
                return await run_segment()
        except TimeoutError as error:
            raise _CompatRuntimeError("Agent run exceeded max wall time.") from error


@dataclass(slots=True)
class _RunOrchestration:
    """Mutable state of one agent run across handoffs."""

    runtime: AgentRuntime
    agent: Agent[Any, Any]
    current_agent: Agent[Any, Any]
    resolved_session: AgentSession
    run_id: str
    started_at_ms: int
    trace: AgentTrace
    emit: Callable[[AgentEvent], Awaitable[None]] | None
    run_hooks: list[AgentHooks]
    deps: Any
    cancellation_token: AgentCancellationToken | None
    parent_run_id: str | None
    idempotency_key: str | None
    resumed_from_checkpoint: AgentCheckpoint | None
    handoff_depth: int = 0
    accumulated_steps: list[GenerateTextStep] = field(default_factory=list)
    accumulated_tool_results: list[ToolExecutionResult] = field(default_factory=list)
    accumulated_artifacts: list[SkillArtifact] = field(default_factory=list)
    accumulated_usages: list[TokenUsage | None] = field(default_factory=list)

    async def publish(self, event: AgentEvent, *, durable_state_committed: bool = False) -> None:
        _record_trace_event(self.trace, event, self.agent.trace_event_limit)
        if self.emit is not None:
            try:
                await emit_for_run(self.run_id, self.emit, event)
            except Exception as error:
                raise AgentEventDeliveryError(
                    self.run_id,
                    event_type=event.type,
                    durable_state_committed=durable_state_committed,
                ) from error

    def context(self) -> AgentContext[Any]:
        return AgentContext(
            run_id=self.run_id,
            session_id=self.resolved_session.id,
            agent_name=self.current_agent.name,
            memory_summary=self.resolved_session.summary,
            metadata=dict(self.current_agent.metadata),
            handoff_path=list(self.trace.orchestration_path),
            deps=self.deps,
            session=self.resolved_session,
            cancellation_token=self.cancellation_token,
        )

    async def begin_segment(self) -> list[AgentHooks]:
        effective_hooks = [*self.run_hooks, *self.current_agent.hooks]
        self.trace.segments.append(AgentTraceSegment(agent_name=self.current_agent.name, started_at_ms=_now_ms()))
        await self.publish(AgentDelegationStartEvent(agent_name=self.current_agent.name, handoff_depth=self.handoff_depth))
        return effective_hooks

    async def end_segment(self, segment_result: AgentRunResult[Any]) -> None:
        self.accumulated_steps.extend(segment_result.steps)
        self.accumulated_tool_results.extend(segment_result.tool_results)
        self.accumulated_artifacts.extend(segment_result.artifacts)
        self.accumulated_usages.append(segment_result.usage)
        self.trace.segments[-1].finished_at_ms = _now_ms()
        await self.publish(
            AgentDelegationFinishEvent(
                agent_name=self.current_agent.name,
                handoff_depth=self.handoff_depth,
                finish_reason=segment_result.finish_reason,
            )
        )

    async def complete(
        self,
        segment_result: AgentRunResult[Any],
        effective_hooks: list[AgentHooks],
        *,
        stop_on_handoff: bool,
    ) -> AgentRunResult[Any]:
        segment_context = self.context()
        await _call_agent_hooks(
            effective_hooks,
            "on_agent_end",
            segment_context,
            self.current_agent,
            segment_result,
            reverse=True,
        )
        final_handoff = segment_result.handoff if stop_on_handoff else None
        self.trace.finished_at_ms = _now_ms()
        output = AgentRunResult(
            run_id=self.run_id,
            agent_name=segment_result.agent_name,
            session=self.resolved_session,
            text=segment_result.text,
            output=segment_result.output,
            finish_reason=segment_result.finish_reason,
            provider_finish_reason=segment_result.provider_finish_reason,
            usage=_merge_usage(self.accumulated_usages),
            steps=list(self.accumulated_steps),
            messages=segment_result.messages,
            tool_results=list(self.accumulated_tool_results),
            artifacts=list(self.accumulated_artifacts),
            trace=self.trace,
            handoff=final_handoff,
            orchestration_path=list(self.trace.orchestration_path),
            resumed_from_checkpoint=self.resumed_from_checkpoint,
        )
        run_state = _agent_run_state_from_result(
            result=output,
            agent=self.current_agent,
            parent_run_id=self.parent_run_id,
            idempotency_key=self.idempotency_key,
            started_at_ms=self.started_at_ms,
            finished_at_ms=self.trace.finished_at_ms,
        )
        if self.agent.run_store is not None:
            run_state = await _persist_agent_run_state(self.agent.run_store, run_state)
        output.state = run_state
        await self.publish(
            AgentFinishEvent(
                run_id=self.run_id,
                session_id=self.resolved_session.id,
                text=segment_result.text,
                finish_reason=segment_result.finish_reason,
            ),
            durable_state_committed=self.agent.run_store is not None,
        )
        return output

    async def resolve_handoff(
        self,
        handoff: AgentHandoff,
        segment_result: AgentRunResult[Any],
        effective_hooks: list[AgentHooks],
    ) -> Agent[Any, Any]:
        await self.publish(AgentHandoffRequestedEvent(handoff=handoff))
        self.trace.handoff_count += 1
        handoff_span = self.runtime._start_span(
            "zhivex.agent.handoff",
            {
                "gen_ai.operation.name": "handoff",
                "gen_ai.agent.name": self.current_agent.name,
                "zhivex.handoff.source_agent": self.current_agent.name,
                "zhivex.handoff.target_agent": handoff.target_agent,
                "run.id": self.run_id,
                "session.id": self.resolved_session.id,
                "orchestration.depth": self.handoff_depth,
            },
        )
        if self.current_agent.run_limits.max_handoffs is not None and self.trace.handoff_count > self.current_agent.run_limits.max_handoffs:
            handoff_error = _CompatRuntimeError(
                f'Agent exceeded max handoffs ({self.current_agent.run_limits.max_handoffs}).'
            )
            self.runtime._finish_span(handoff_span, error=handoff_error)
            raise handoff_error
        next_agent = self.current_agent.subagents.get(handoff.target_agent) or self.runtime._registry.get(handoff.target_agent)
        if next_agent is None:
            await self.publish(
                AgentHandoffFailedEvent(
                    source_agent=self.current_agent.name,
                    target_agent=handoff.target_agent,
                    reason="Unknown handoff target.",
                )
            )
            handoff_error = _CompatRuntimeError(f'Unknown handoff target "{handoff.target_agent}".')
            self.runtime._finish_span(handoff_span, error=handoff_error)
            raise handoff_error
        self.runtime._finish_span(
            handoff_span,
            attributes={
                "zhivex.handoff.resolved": True,
                "zhivex.handoff.target_agent": next_agent.name,
            },
        )
        await self.publish(
            AgentHandoffResolvedEvent(
                source_agent=self.current_agent.name,
                target_agent=next_agent.name,
            )
        )
        handoff_context = self.context()
        await _call_agent_hooks(
            effective_hooks,
            "on_handoff",
            handoff_context,
            self.current_agent,
            next_agent,
            handoff,
        )
        await _call_agent_hooks(
            effective_hooks,
            "on_agent_end",
            handoff_context,
            self.current_agent,
            segment_result,
            reverse=True,
        )
        await self.publish(AgentHandoffEvent(handoff=handoff))
        return next_agent

    async def suspend(self, suspended: ToolExecutionSuspended) -> AgentRunResult[Any]:
        suspended_at_ms = _now_ms()
        self.trace.finished_at_ms = suspended_at_ms
        pending = cast(PendingApproval, suspended.pending_approval)
        suspended.steps = [*self.accumulated_steps, *suspended.steps]
        suspended.tool_results = [*self.accumulated_tool_results, *suspended.tool_results]
        from .safety import _redact_suspension

        _redact_suspension(self.current_agent, suspended)
        run_state = _agent_run_state_from_suspension(
            run_id=self.run_id,
            agent_name=self.current_agent.name,
            session_id=self.resolved_session.id,
            agent=self.current_agent,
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
            agent_name=self.current_agent.name,
            session=self.resolved_session,
            text="",
            finish_reason="tool-calls",
            steps=list(cast(list[GenerateTextStep], suspended.steps)),
            messages=list(cast(list[ModelMessage], suspended.messages)),
            tool_results=list(cast(list[ToolExecutionResult], suspended.tool_results)),
            trace=self.trace,
            orchestration_path=list(self.trace.orchestration_path),
            resumed_from_checkpoint=self.resumed_from_checkpoint,
            state=run_state,
            provider_finish_reason=pending.reason,
        )
        suspended_context = self.context()
        await _call_agent_hooks(
            [*self.run_hooks, *self.current_agent.hooks],
            "on_agent_end",
            suspended_context,
            self.current_agent,
            suspended_result,
            reverse=True,
        )
        if self.agent.run_store is not None:
            try:
                run_state = await _persist_agent_run_state(self.agent.run_store, run_state)
            except AgentRunCancelled as error:
                await self.publish(AgentErrorEvent(error=error), durable_state_committed=True)
                raise
            suspended_result.state = run_state
        await self.publish(
            AgentFinishEvent(
                run_id=self.run_id,
                session_id=self.resolved_session.id,
                text="",
                finish_reason="tool-calls",
            ),
            durable_state_committed=self.agent.run_store is not None,
        )
        return suspended_result

    async def record_cancellation(self, error: AgentRunCancelled) -> None:
        self.trace.finished_at_ms = _now_ms()
        if self.agent.run_store is not None:
            current_state = await self.agent.run_store.load(self.run_id)
            if current_state is not None and current_state.status != "cancelled":
                cancel_run = getattr(self.agent.run_store, "cancel_run", None)
                if callable(cancel_run):
                    await cancel_run(
                        self.run_id,
                        reason=error.reason,
                        cancelled_at_ms=self.trace.finished_at_ms,
                    )
        cancelled_context = self.context()
        await _call_error_hooks_preserving(
            [*self.run_hooks, *self.current_agent.hooks],
            cancelled_context,
            self.current_agent,
            error,
        )
        await self.publish(AgentErrorEvent(error=error), durable_state_committed=True)

    async def persist_failure(self, failure_error: Exception, finished_at_ms: int) -> None:
        if self.agent.run_store is not None:
            failed_result: AgentRunResult[Any] = AgentRunResult(
                run_id=self.run_id,
                agent_name=self.current_agent.name,
                session=self.resolved_session,
                text="",
                finish_reason="error",
                usage=_merge_usage(self.accumulated_usages),
                steps=list(self.accumulated_steps),
                tool_results=list(self.accumulated_tool_results),
                artifacts=list(self.accumulated_artifacts),
                trace=self.trace,
                orchestration_path=list(self.trace.orchestration_path),
            )
            try:
                await _persist_agent_run_state(
                    self.agent.run_store,
                    _agent_run_state_from_result(
                        result=failed_result,
                        agent=self.current_agent,
                        parent_run_id=self.parent_run_id,
                        idempotency_key=self.idempotency_key,
                        started_at_ms=self.started_at_ms,
                        finished_at_ms=finished_at_ms,
                        error=str(failure_error),
                    ),
                )
            except AgentRunCancelled as cancelled:
                await self.publish(AgentErrorEvent(error=cancelled), durable_state_committed=True)
                raise cancelled from failure_error

    async def report_failure(self, failure_error: Exception) -> None:
        error_context = self.context()
        await _call_error_hooks_preserving(
            [*self.run_hooks, *self.current_agent.hooks],
            error_context,
            self.current_agent,
            failure_error,
        )
        await self.publish(
            AgentErrorEvent(error=failure_error),
            durable_state_committed=self.agent.run_store is not None,
        )
