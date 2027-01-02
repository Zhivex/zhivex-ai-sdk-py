"""Helpers for one agent segment: model lifecycle, events, approvals and memory."""

from __future__ import annotations

from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ._agent_approvals import _normalize_approval_decision
from ._agent_contracts import (
    AgentContext,
    AgentEvent,
    AgentHooks,
    AgentMemoryState,
    AgentRunResult,
    AgentSession,
    AgentSummaryUpdateEvent,
    AgentTextDeltaEvent,
    AgentToolApprovalEvent,
    AgentToolCallEvent,
    AgentToolResultEvent,
    AgentTrace,
    ToolApprovalRequest,
)
from ._agent_execution import (
    _await_with_agent_cancellation,
    _call_agent_hooks,
    _maybe_await,
    _now_ms,
    _should_refresh_summary,
)
from ._agent_provider_events import (
    _parse_provider_managed_approval_part,
    _parse_provider_managed_tool_trace_part,
    _provider_managed_approval_response_message,
    _ProviderManagedApproval,
)
from ._agent_run_state import (
    _extract_provider_tool_results_from_steps,
    _extract_tool_calls_from_steps,
)
from ._agent_skills import _extract_skill_artifacts
from .errors import _CompatRuntimeError
from .messages import provider_data_part
from .skills import SkillArtifact
from .types import (
    GenerateResult,
    GenerateTextOutput,
    GenerateTextStep,
    LanguageModel,
    ModelGenerateInput,
    ModelMessage,
    StreamProviderDataEvent,
    StreamTextDeltaEvent,
    StreamToolCallEvent,
    StreamToolResultEvent,
    TokenUsage,
    ToolExecutionResult,
)

if TYPE_CHECKING:
    from .agent import Agent, AgentRuntime


class _LifecycleLanguageModel:
    def __init__(
        self,
        model: LanguageModel,
        *,
        agent: Agent[Any, Any],
        context: AgentContext[Any],
        hooks: list[AgentHooks],
    ) -> None:
        self._model = model
        self._agent = agent
        self._context = context
        self._hooks = hooks
        self.provider = model.provider
        self.model_id = model.model_id
        self.capabilities = model.capabilities
        from .safety import _redaction_policies

        self._redactions = _redaction_policies(agent.input_guardrails)

    def _redact_input(self, input: ModelGenerateInput) -> None:
        for policy in self._redactions:
            input.messages = policy.redact_messages(input.messages)

    def _raise_if_cancelled(self) -> None:
        if self._context.cancellation_token is not None:
            self._context.cancellation_token.raise_if_cancelled(self._context.run_id)

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        self._raise_if_cancelled()
        self._redact_input(input)
        await _call_agent_hooks(self._hooks, "on_model_start", self._context, self._agent, input)
        result = await _await_with_agent_cancellation(
            self._model.generate(input),
            cancellation_token=self._context.cancellation_token,
            run_id=self._context.run_id,
        )
        self._raise_if_cancelled()
        await _call_agent_hooks(
            self._hooks,
            "on_model_end",
            self._context,
            self._agent,
            result,
            reverse=True,
        )
        return result

    async def stream(self, input: ModelGenerateInput) -> AsyncIterable[Any]:
        self._raise_if_cancelled()
        self._redact_input(input)
        await _call_agent_hooks(self._hooks, "on_model_start", self._context, self._agent, input)
        events = await _await_with_agent_cancellation(
            self._model.stream(input),
            cancellation_token=self._context.cancellation_token,
            run_id=self._context.run_id,
        )

        async def generator() -> AsyncIterable[Any]:
            iterator = events.__aiter__()
            try:
                while True:
                    try:
                        event = await _await_with_agent_cancellation(
                            iterator.__anext__(),
                            cancellation_token=self._context.cancellation_token,
                            run_id=self._context.run_id,
                        )
                    except StopAsyncIteration:
                        break
                    self._raise_if_cancelled()
                    yield event
                self._raise_if_cancelled()
                await _call_agent_hooks(
                    self._hooks,
                    "on_model_end",
                    self._context,
                    self._agent,
                    None,
                    reverse=True,
                )
            finally:
                close = getattr(iterator, "aclose", None)
                if close is not None:
                    await close()

        return generator()


def _add_usage_attributes(attributes: dict[str, Any], usage: TokenUsage | None) -> None:
    if usage is not None:
        if usage.input_tokens is not None:
            attributes["gen_ai.usage.input_tokens"] = usage.input_tokens
        if usage.output_tokens is not None:
            attributes["gen_ai.usage.output_tokens"] = usage.output_tokens
        if usage.total_tokens is not None:
            attributes["gen_ai.usage.total_tokens"] = usage.total_tokens


def _run_result_attributes(result: AgentRunResult[Any], started_at_ms: int) -> dict[str, Any]:
    result_attributes: dict[str, Any] = {
        "run.id": result.run_id,
        "session.id": result.session.id,
        "zhivex.duration_ms": max(0, _now_ms() - started_at_ms),
        "zhivex.run.status": (
            result.state.status
            if result.state is not None
            else ("failed" if result.finish_reason == "error" else "completed")
        ),
        "gen_ai.response.finish_reasons": [result.finish_reason or "unknown"],
    }
    _add_usage_attributes(result_attributes, result.usage)
    return result_attributes


def _model_result_attributes(result: GenerateTextOutput) -> dict[str, Any]:
    model_attributes: dict[str, Any] = {
        "finish.reason": result.finish_reason,
        "gen_ai.response.finish_reasons": [result.finish_reason or "unknown"],
    }
    _add_usage_attributes(model_attributes, result.usage)
    return model_attributes


@dataclass(slots=True)
class _SegmentEvents:
    """Streams events and resolves provider-managed approvals within one segment."""

    agent: Agent
    session: AgentSession
    run_id: str
    trace: AgentTrace
    context: AgentContext
    emit: Callable[[AgentEvent], Awaitable[None]]
    hooks: list[AgentHooks]
    redactions: list[Any]
    buffer_live_text: bool
    buffered_text_deltas: list[str] = field(default_factory=list)
    emitted_live_text: bool = False
    emitted_live_tool_events: bool = False
    pending_provider_responses: list[ModelMessage] = field(default_factory=list)
    handled_provider_approvals: set[str] = field(default_factory=set)
    handled_provider_tool_events: set[str] = field(default_factory=set)

    def begin_round(self) -> None:
        self.pending_provider_responses = []
        self.handled_provider_approvals = set()
        self.handled_provider_tool_events = set()

    async def resolve_provider_managed_approval(
        self,
        approval: _ProviderManagedApproval,
    ) -> ModelMessage:
        if self.agent.approval_policy is None:
            raise _CompatRuntimeError(
                "Provider-managed approvals require an approval_policy on the agent."
            )
        self.trace.approval_count += 1
        request = ToolApprovalRequest(
            run_id=self.run_id,
            session_id=self.session.id,
            agent_name=self.agent.name,
            tool_name=approval.tool_name,
            tool_input=approval.tool_input,
            tool_permissions=[],
            tool_source="hosted",
            tool_metadata={
                "provider": approval.provider,
                "server_label": approval.server_label,
                "hosted_tool_class": "remote-mcp",
                "provider_event_type": "mcp_approval_request",
                "raw_provider_payload": approval.raw_payload,
            },
            context=self.context,
            handoff_path=list(self.trace.orchestration_path),
        )
        decision = _normalize_approval_decision(await _maybe_await(self.agent.approval_policy(request)))
        await _call_agent_hooks(self.hooks, "on_approval", self.context, self.agent, request, decision)
        await self.emit(
            AgentToolApprovalEvent(
                tool_name=approval.tool_name,
                tool_input=approval.tool_input,
                approved=decision.approved,
                reason=decision.reason,
                provider=approval.provider,
                provider_managed=True,
                approval_request_id=approval.approval_request_id,
                tool_source="hosted",
                metadata={
                    "provider": approval.provider,
                    "server_label": approval.server_label,
                    "hosted_tool_class": "remote-mcp",
                    "provider_event_type": "mcp_approval_request",
                    "raw_provider_payload": approval.raw_payload,
                },
            )
        )
        return _provider_managed_approval_response_message(
            approval,
            approved=decision.approved,
            reason=decision.reason,
        )

    async def handle_stream_event(self, event: Any) -> None:
        if isinstance(event, StreamTextDeltaEvent):
            if self.buffer_live_text:
                self.buffered_text_deltas.append(event.text_delta)
            else:
                self.emitted_live_text = True
                await self.emit(AgentTextDeltaEvent(text_delta=event.text_delta))
        elif isinstance(event, StreamToolCallEvent):
            self.emitted_live_tool_events = True
            tool_call = event.tool_call
            for policy in self.redactions:
                tool_call = policy._redact_tool_call(tool_call)
            await self.emit(AgentToolCallEvent(tool_call=tool_call))
        elif isinstance(event, StreamToolResultEvent):
            self.emitted_live_tool_events = True
            tool_result = event.tool_result
            for policy in self.redactions:
                tool_result = policy._redact_tool_result(tool_result)
            await self.emit(AgentToolResultEvent(tool_result=tool_result))
        elif isinstance(event, StreamProviderDataEvent):
            provider_part = provider_data_part(event.provider, event.data)
            provider_tool_event = _parse_provider_managed_tool_trace_part(provider_part)
            if (
                provider_tool_event is not None
                and provider_tool_event.event_key not in self.handled_provider_tool_events
            ):
                self.handled_provider_tool_events.add(provider_tool_event.event_key)
                self.emitted_live_tool_events = True
                await self.emit(AgentToolCallEvent(tool_call=provider_tool_event.tool_call))
            approval = _parse_provider_managed_approval_part(provider_part)
            if approval is None or approval.approval_request_id in self.handled_provider_approvals:
                return
            self.handled_provider_approvals.add(approval.approval_request_id)
            self.pending_provider_responses.append(await self.resolve_provider_managed_approval(approval))

    async def handle_response_messages(self, messages: list[ModelMessage]) -> None:
        for message in messages:
            for part in message.parts:
                provider_tool_event = _parse_provider_managed_tool_trace_part(part)
                if provider_tool_event is not None and provider_tool_event.event_key not in self.handled_provider_tool_events:
                    self.handled_provider_tool_events.add(provider_tool_event.event_key)
                    await self.emit(AgentToolCallEvent(tool_call=provider_tool_event.tool_call))
                approval = _parse_provider_managed_approval_part(part)
                if approval is None or approval.approval_request_id in self.handled_provider_approvals:
                    continue
                self.handled_provider_approvals.add(approval.approval_request_id)
                self.pending_provider_responses.append(await self.resolve_provider_managed_approval(approval))

    async def emit_tool_calls(self, steps: list[GenerateTextStep]) -> None:
        from .safety import _redact_tool_results

        if not self.emitted_live_tool_events:
            for tool_call in _extract_tool_calls_from_steps(steps):
                for policy in self.redactions:
                    tool_call = policy._redact_tool_call(tool_call)
                await self.emit(AgentToolCallEvent(tool_call=tool_call))
            for tool_result in _redact_tool_results(self.agent, _extract_provider_tool_results_from_steps(steps)):
                await self.emit(AgentToolResultEvent(tool_result=tool_result))

    async def emit_tool_results(self, tool_results: list[ToolExecutionResult]) -> None:
        from .safety import _redact_tool_results

        if not self.emitted_live_tool_events:
            for tool_result in _redact_tool_results(self.agent, tool_results):
                await self.emit(AgentToolResultEvent(tool_result=tool_result))

    async def emit_final_text(self, segment_text: str) -> None:
        if segment_text and not self.emitted_live_text and not self.buffer_live_text:
            await self.emit(AgentTextDeltaEvent(text_delta=segment_text))
        if self.buffer_live_text:
            if self.buffered_text_deltas and segment_text == "".join(self.buffered_text_deltas):
                for text_delta in self.buffered_text_deltas:
                    await self.emit(AgentTextDeltaEvent(text_delta=text_delta))
            elif segment_text:
                await self.emit(AgentTextDeltaEvent(text_delta=segment_text))


def _memory_state(session: AgentSession) -> AgentMemoryState:
    return AgentMemoryState(
        messages=list(session.messages),
        summary=session.summary,
        metadata={**dict(session.metadata), "state": dict(session.state)},
    )


async def _persist_segment_memory(
    runtime: AgentRuntime,
    agent: Agent,
    session: AgentSession,
    run_id: str,
    emit: Callable[[AgentEvent], Awaitable[None]],
) -> None:
    if agent.memory is not None and _should_refresh_summary(agent.memory, session):
        summary_span = runtime._start_span(
            "zhivex.agent.summary",
            {"agent.name": agent.name, "run.id": run_id, "session.id": session.id},
        )
        session.summary = await agent.memory.summarize(
            session_id=session.id,
            state=_memory_state(session),
            agent=agent,
        )
        runtime._finish_span(summary_span, attributes={"summary.updated": bool(session.summary)})
        await emit(AgentSummaryUpdateEvent(summary=session.summary))
    if agent.memory is not None:
        await agent.memory.save(
            session.id,
            _memory_state(session),
        )


def _record_skill_artifacts(session: AgentSession, tool_results: list[ToolExecutionResult]) -> list[SkillArtifact]:
    artifacts = _extract_skill_artifacts(tool_results)
    if artifacts:
        session.metadata = {
            **session.metadata,
            "skill_artifacts": [
                {
                    "name": artifact.name,
                    "path": artifact.path,
                    "media_type": artifact.media_type,
                    "role": artifact.role,
                    "description": artifact.description,
                    "metadata": dict(artifact.metadata),
                }
                for artifact in artifacts
            ],
        }
    return artifacts


_LifecycleLanguageModel.__module__ = "zhivex_ai.agent"
