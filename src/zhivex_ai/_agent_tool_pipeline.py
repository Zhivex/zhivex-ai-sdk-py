"""Guardrail, approval and execution stages of wrapped agent tool calls."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from ._agent_approvals import (
    _normalize_approval_decision,
    _pending_approval_from_request,
    _resolve_review_decision,
)
from ._agent_contracts import (
    AgentContext,
    AgentEvent,
    AgentGuardrailEvent,
    AgentHooks,
    AgentSkillArtifactCreatedEvent,
    AgentSkillExecutionFinishEvent,
    AgentSkillExecutionStartEvent,
    AgentToolApprovalEvent,
    AgentTrace,
    ApprovalDecision,
    ToolApprovalRequest,
)
from ._agent_execution import (
    _call_agent_hooks,
    _guardrail_name,
    _maybe_await,
    _raise_if_agent_run_cancelled,
)
from ._agent_tools import ToolRegistry, _tool_definition_fingerprint
from .errors import ToolExecutionSuspended, _CompatRuntimeError
from .skills import SkillArtifact
from .types import (
    ToolDefinition,
    ToolExecutionContext,
    ToolGuardrailResult,
    ToolGuardrailTripwireTriggered,
    ToolInputGuardrailRequest,
    ToolOutputGuardrailRequest,
)

if TYPE_CHECKING:
    from .agent import Agent, AgentRuntime


@dataclass(slots=True)
class _ToolPipeline:
    """Per-segment state shared by every wrapped tool call."""

    runtime: AgentRuntime
    agent: Agent
    registry: ToolRegistry
    run_id: str
    session_id: str
    trace: AgentTrace
    context: AgentContext
    emit: Callable[[AgentEvent], Awaitable[None]]
    hooks: list[AgentHooks]
    resumable: bool | None = None

    async def run_guardrails(
        self,
        *,
        stage: Literal["input", "output"],
        definition: ToolDefinition,
        tool_name: str,
        tool_input: Any,
        value: Any,
        tool_context: ToolExecutionContext,
    ) -> Any:
        guardrails = definition.input_guardrails if stage == "input" else definition.output_guardrails
        guarded_value = value
        for guardrail in guardrails:
            guardrail_name = _guardrail_name(guardrail)
            if stage == "input":
                request: Any = ToolInputGuardrailRequest(
                    tool_name=tool_name,
                    input=guarded_value,
                    context=tool_context,
                )
            else:
                request = ToolOutputGuardrailRequest(
                    tool_name=tool_name,
                    input=tool_input,
                    output=guarded_value,
                    context=tool_context,
                )
            try:
                raw_outcome = await _maybe_await(guardrail(request))
                if isinstance(raw_outcome, ToolGuardrailResult):
                    outcome = raw_outcome
                elif isinstance(raw_outcome, bool):
                    outcome = ToolGuardrailResult(tripwire_triggered=raw_outcome)
                elif raw_outcome is None:
                    outcome = ToolGuardrailResult()
                else:
                    raise TypeError("Tool guardrails must return ToolGuardrailResult, bool, or None.")
            except Exception as error:
                reason = "Guardrail evaluation failed."
                self.trace.guardrail_trigger_count += 1
                await self.emit(
                    AgentGuardrailEvent(
                        stage=stage,
                        guardrail_name=guardrail_name,
                        triggered=True,
                        reason=reason,
                        metadata={"scope": "tool", "tool_name": tool_name, "tool_stage": stage},
                    )
                )
                raise ToolGuardrailTripwireTriggered(
                    stage=stage,
                    tool_name=tool_name,
                    guardrail_name=guardrail_name,
                    reason=reason,
                ) from error

            event_metadata = {
                **dict(outcome.metadata),
                "scope": "tool",
                "tool_name": tool_name,
                "tool_stage": stage,
                "transformed": outcome.replace,
            }
            await self.emit(
                AgentGuardrailEvent(
                    stage=stage,
                    guardrail_name=guardrail_name,
                    triggered=outcome.tripwire_triggered,
                    reason=outcome.reason,
                    metadata=event_metadata,
                )
            )
            if outcome.tripwire_triggered:
                self.trace.guardrail_trigger_count += 1
                raise ToolGuardrailTripwireTriggered(
                    stage=stage,
                    tool_name=tool_name,
                    guardrail_name=guardrail_name,
                    reason=outcome.reason,
                    metadata=outcome.metadata,
                )
            if outcome.replace:
                guarded_value = outcome.replacement
        return guarded_value

    def tool_context(
        self,
        tool_name: str,
        definition: ToolDefinition,
        call_context: ToolExecutionContext | None,
    ) -> ToolExecutionContext:
        return ToolExecutionContext(
            tool_name=tool_name,
            tool_call_id=call_context.tool_call_id if call_context is not None else "",
            idempotency_key=(
                call_context.idempotency_key
                if call_context is not None and call_context.idempotency_key
                else f"{self.run_id}:{call_context.tool_call_id if call_context is not None else tool_name}"
            ),
            deadline_ms=call_context.deadline_ms if call_context is not None else None,
            run_id=self.run_id,
            session_id=self.session_id,
            agent_name=self.agent.name,
            memory_summary=self.context.memory_summary,
            permissions=list(definition.permissions),
            source=definition.source,
            metadata={
                **self.context.metadata, **definition.metadata,
                "provider_metadata": deepcopy(call_context.metadata.get("provider_metadata", {})) if call_context is not None else {},
            },
            handoff_path=list(self.trace.orchestration_path),
            deps=self.context.deps,
            cancellation_token=self.context.cancellation_token,
        )

    async def approve(
        self,
        tool_name: str,
        definition: ToolDefinition,
        guarded_input: Any,
        tool_context: ToolExecutionContext,
        call_context: ToolExecutionContext | None,
    ) -> None:
        request = ToolApprovalRequest(
            run_id=self.run_id,
            session_id=self.session_id,
            agent_name=self.agent.name,
            tool_name=tool_name,
            tool_input=guarded_input,
            tool_permissions=list(definition.permissions),
            tool_source=definition.source,
            tool_metadata=dict(definition.metadata),
            context=self.context,
            handoff_path=list(self.trace.orchestration_path),
        )
        decision = ApprovalDecision(approved=True)
        approval_required = definition.requires_approval is True or (
            definition.requires_approval is None and definition.source in {"remote", "mcp"}
        )
        if approval_required:
            request.tool_metadata["requires_approval"] = True
        if approval_required or (
            definition.requires_approval is None and self.agent.approval_policy is not None
        ):
            if approval_required and self.agent.approval_policy is None:
                raise _CompatRuntimeError(
                    f'Tool "{tool_name}" requires an approval_policy on the agent.'
                )
            self.trace.approval_count += 1
            if self.agent.approval_policy is not None:
                decision = _normalize_approval_decision(await _maybe_await(self.agent.approval_policy(request)))
                decision = _resolve_review_decision(
                    decision, resumable=self.agent.run_store is not None if self.resumable is None else self.resumable,
                )
            await _call_agent_hooks(self.hooks, "on_approval", self.context, self.agent, request, decision)
            pending_approval = (
                _pending_approval_from_request(
                    request,
                    decision,
                    tool_call_id=call_context.tool_call_id if call_context is not None else "",
                    tool_fingerprint=_tool_definition_fingerprint(definition),
                )
                if decision.suspend
                else None
            )
            if pending_approval is not None and self.agent.metadata.get("zhivex_workflow_step_idempotency_key"):
                pending_approval.metadata["zhivex_workflow_tool_key"] = tool_context.idempotency_key
            await self.emit(
                AgentToolApprovalEvent(
                    tool_name=tool_name,
                    tool_input=guarded_input,
                    approved=decision.approved,
                    reason=decision.reason,
                    approval_request_id=pending_approval.id if pending_approval is not None else decision.approval_id,
                    tool_source=definition.source,
                    metadata={"suspended": decision.suspend} if decision.suspend else {},
                )
            )
            if pending_approval is not None:
                raise ToolExecutionSuspended(
                    decision.reason or f'Tool "{tool_name}" is waiting for human approval.',
                    pending_approval=pending_approval,
                )
        if decision.suspend:
            raise ToolExecutionSuspended(
                decision.reason or f'Tool "{tool_name}" is waiting for human approval.',
                pending_approval=_pending_approval_from_request(
                    request,
                    decision,
                    tool_call_id=call_context.tool_call_id if call_context is not None else "",
                    tool_fingerprint=_tool_definition_fingerprint(definition),
                ),
            )
        if not decision.approved:
            raise _CompatRuntimeError(decision.reason or f'Tool "{tool_name}" denied by approval policy.')

    async def invoke(
        self,
        tool_name: str,
        definition: ToolDefinition,
        guarded_input: Any,
        tool_context: ToolExecutionContext,
    ) -> Any:
        span = self.runtime._start_span(
            "zhivex.agent.tool",
            {
                "tool.name": tool_name,
                "tool.source": definition.source,
                "agent.name": self.agent.name,
                "run.id": self.run_id,
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": tool_name,
                "gen_ai.tool.type": definition.source,
            },
        )
        skill_name = str(definition.metadata.get("skill_name") or "")
        skill_entrypoint = str(definition.metadata.get("skill_entrypoint") or "")
        try:
            if skill_name and skill_entrypoint:
                await self.emit(AgentSkillExecutionStartEvent(skill_name=skill_name, entrypoint=skill_entrypoint))
            await _call_agent_hooks(
                self.hooks,
                "on_tool_start",
                self.context,
                self.agent,
                definition,
                guarded_input,
                tool_context,
            )
            tool_context.raise_if_cancelled()
            result = await self.registry.execute(definition, guarded_input, tool_context)
            tool_context.raise_if_cancelled()
            await _raise_if_agent_run_cancelled(
                run_store=self.agent.run_store,
                run_id=self.run_id,
                cancellation_token=self.context.cancellation_token,
            )
            result = await self.run_guardrails(
                stage="output",
                definition=definition,
                tool_name=tool_name,
                tool_input=guarded_input,
                value=result,
                tool_context=tool_context,
            )
        except Exception as error:
            if skill_name and skill_entrypoint:
                await self.emit(AgentSkillExecutionFinishEvent(skill_name=skill_name, entrypoint=skill_entrypoint, ok=False))
            self.runtime._finish_span(span, error=error)
            try:
                await _call_agent_hooks(
                    self.hooks,
                    "on_tool_error",
                    self.context,
                    self.agent,
                    definition,
                    guarded_input,
                    tool_context,
                    error,
                    reverse=True,
                )
            except Exception as hook_error:
                error.add_note(f"Agent on_tool_error hook also failed: {hook_error}")
            raise
        if skill_name and skill_entrypoint:

            await _emit_skill_success(self.emit, skill_name, skill_entrypoint, result)
        self.runtime._finish_span(span)
        await _call_agent_hooks(
            self.hooks,
            "on_tool_end",
            self.context,
            self.agent,
            definition,
            guarded_input,
            tool_context,
            result,
            reverse=True,
        )
        return result


async def _emit_skill_success(
    emit: Callable[[AgentEvent], Awaitable[None]],
    skill_name: str,
    skill_entrypoint: str,
    result: Any,
) -> None:
    await emit(AgentSkillExecutionFinishEvent(skill_name=skill_name, entrypoint=skill_entrypoint, ok=True))
    if isinstance(result, dict):
        for item in list(result.get("artifacts") or []):
            if isinstance(item, dict):
                artifact_path = str(item.get("path") or "").strip()
                if artifact_path:
                    artifact_metadata = item.get("metadata")
                    await emit(
                        AgentSkillArtifactCreatedEvent(
                            skill_name=skill_name,
                            entrypoint=skill_entrypoint,
                            artifact=SkillArtifact(
                                name=str(item.get("name") or Path(artifact_path).name),
                                path=artifact_path,
                                media_type=str(item.get("media_type") or "") or None,
                                role=str(item.get("role") or "primary"),  # type: ignore[arg-type]
                                description=str(item.get("description") or "") or None,
                                metadata=cast(dict[str, Any], artifact_metadata)
                                if isinstance(artifact_metadata, dict)
                                else {},
                            ),
                        )
                    )


def _wrapped_tool_definition(
    agent: Agent,
    run_id: str,
    definition: ToolDefinition,
    execute: Callable[..., Any],
) -> ToolDefinition:
    return ToolDefinition(
        name=definition.name,
        description=definition.description,
        schema=definition.schema,
        execute=execute,
        input_examples=list(definition.input_examples),
        strict=definition.strict,
        defer_loading=definition.defer_loading,
        eager_input_streaming=definition.eager_input_streaming,
        allowed_callers=list(definition.allowed_callers),
        output_schema=definition.output_schema,
        cache_control=dict(definition.cache_control) if definition.cache_control is not None else None,
        tags=list(definition.tags),
        requires_approval=definition.requires_approval,
        permissions=list(definition.permissions),
        source=definition.source,
        metadata={
            **definition.metadata,
            "zhivex_tool_idempotency_prefix": str(
                agent.metadata.get("zhivex_workflow_step_idempotency_key") or run_id
            ),
            "zhivex_agent_approval_gated": bool(
                definition.requires_approval is True
                or (definition.requires_approval is None and definition.source in {"remote", "mcp"})
                or (definition.requires_approval is None and agent.approval_policy is not None)
            ),
        },
        supports_streaming=definition.supports_streaming,
        remote_config=definition.remote_config,
        mcp_config=definition.mcp_config,
        input_guardrails=list(definition.input_guardrails),
        output_guardrails=list(definition.output_guardrails),
    )
