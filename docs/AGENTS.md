# Agent Runtime Guide

The agent runtime is the production-oriented orchestration layer for typed, stateful assistants, tools, handoffs, approvals, persistence, replay, and traces.

Use the public imports from `zhivex_ai`:

```python
from zhivex_ai import Agent, AgentContext, AgentRunResult, AgentStreamResult, run_agent, stream_agent
```

## Stable Core

The stable core is:

- `Agent`, `AgentSession`, `AgentRuntime`, `AgentRegistry`, `AgentRunResult`, and `AgentStreamResult`
- generic `Agent[DepsT, OutputT]`, `AgentContext[DepsT]`, `ToolExecutionContext[DepsT]`, and typed `result.output`
- dynamic instructions, lifecycle `AgentHooks`, and `AgentMiddleware`
- local `tool(...)` definitions, tool execution contracts, `ToolRegistry`, and direct `handoff_to(...)` results
- `run_agent(...)`, `stream_agent(...)`, `resume_agent(...)`, and `resume_agent_run(...)`
- session helpers such as `create_agent_session(...)` and `load_agent_session(...)`
- portable skills and MCP discovery/registry helpers
- Postgres memory, checkpoint, and run stores
- Local InMemory/SQLite agent stores within the [local storage guarantees](./agents/durable-state.md#local-storage-guarantees)
- run-state serialization, cancellation tree, replay, run-snapshot helpers, and durable pending approvals

Stable workflow orchestration—including declarative agents, durable graphs, checkpoint stores, leases, migration, functional steps, resume/fork/cancel, and the generic callback envelope—is documented in [WORKFLOWS.md](./WORKFLOWS.md). The beta layer includes native subagent tools such as `create_subagent_tool(...)`, checkpoint events, evaluation reports, trace artifacts, safety policies, provider-managed approvals, packaged skills, named external workflow-engine adapter factories, and UI approval chunks. Normalized live/realtime agent APIs are Stable under `zhivex_ai.live`; see [their guarantees and limitations](./agents/live-realtime.md).

## Minimal Tool-Using Agent

Install the package, configure one provider credential, and run an agent with a narrowly scoped local tool:

```bash
pip install zhivex-ai-sdk
export OPENAI_API_KEY="your-api-key"
```

```python
import asyncio

from pydantic import BaseModel, ConfigDict

from zhivex_ai import Agent, create_openai, run_agent, tool


class ProjectLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: str


async def main() -> None:
    provider = create_openai()
    agent = Agent(
        name="project_assistant",
        instructions="Use lookup_project before answering project-status questions.",
        model=provider("gpt-5.6-terra"),
        tools={
            "lookup_project": tool(
                name="lookup_project",
                description="Read the current status of a named project.",
                schema=ProjectLookupInput,
                execute=lambda input: {"project": input.project, "status": "on-track"},
            )
        },
    )

    result = await run_agent(agent=agent, prompt="What is the status of Apollo?")
    print(result.text)


asyncio.run(main())
```

Use an application-owned adapter instead of the inline callable when the tool reads a database or external service. Add `requires_approval=True` before allowing a tool to write data or trigger an external side effect.

## Typed Context And Outputs

`Agent[DepsT, OutputT]` connects application dependencies to dynamic instructions and local tools, and connects `output_type` to `AgentRunResult[OutputT]`:

```python
from dataclasses import dataclass
from pydantic import BaseModel

from zhivex_ai import Agent, AgentContext, ToolExecutionContext, run_agent, tool


@dataclass
class Deps:
    tenant_id: str
    repository: object


class Decision(BaseModel):
    approved: bool
    reason: str


async def instructions(context: AgentContext[Deps]) -> str:
    tenant_id = context.deps.tenant_id if context.deps else "unknown"
    return f"Review requests for tenant {tenant_id}."


async def lookup(input: dict[str, str], context: ToolExecutionContext[Deps]) -> dict[str, str]:
    if context.deps is None:
        raise RuntimeError("Missing dependencies.")
    return {"tenant_id": context.deps.tenant_id, "application_id": input["application_id"]}


agent: Agent[Deps, Decision] = Agent(
    name="reviewer",
    model=model,
    instructions=instructions,
    output_type=Decision,
    tools={
        "lookup": tool(
            name="lookup",
            description="Load one application.",
            schema={"type": "object", "properties": {"application_id": {"type": "string"}}},
            execute=lookup,
        )
    },
)
result = await run_agent(agent=agent, prompt="Review A-42.", deps=deps)
decision = result.output
```

Instructions may be a string or a sync/async callable accepting `AgentContext`; two-argument callables can also accept the current `Agent`. They resolve once per agent segment, after session memory and dependencies are available. The resolved system message is not retained in the session transcript.

`output_mode="auto"` selects native structured output when the current model advertises it and a prompted JSON Schema fallback otherwise. Set `"native"` to fail closed on models without native support, or `"prompted"` to force the fallback. Output guardrails run before parsing. Invalid JSON fails the run with `ParseError` and schema mismatches fail it with `ValidationError`, including values that a redaction policy changed outside an `enum` or length constraint; suspended and stopped-on-handoff results have `output=None`. Raw `result.text` remains available.

The root agent owns the output contract for the full run. A terminal agent reached through direct handoff is instructed and validated against the root `output_type`. Pass that same root agent to `resume_agent_run(...)` after an approval suspension; its `output_type`, `output_mode`, `output_name`, and `output_description` also govern the continuation. All direct-handoff agents share the same dependency type for that run. A native subagent invoked as a tool starts a child run whose own agent defines its output contract.

Dependencies are process-local capabilities and may contain clients or credentials. The runtime excludes them from reprs, serialized tool contexts, checkpoints, traces, metadata, and `AgentRunState`. Supply `deps=` again to `resume_agent(...)` or `resume_agent_run(...)`; do not use dependencies as durable state.

`stream_agent(...).collect()` returns the same typed `AgentRunResult`. Stable realtime agents use prompted typed output and reject `output_mode="native"`.

## Lifecycle Hooks And Run Middleware

Subclass `AgentHooks` and override only the callbacks you need:

- `on_agent_start` / `on_agent_end`
- `on_model_start` / `on_model_end`
- `on_tool_start` / `on_tool_end` / `on_tool_error`
- `on_approval`
- `on_handoff`
- `on_error`

Attach hooks to `Agent(..., hooks=[...])`, `AgentRuntime(hooks=[...])`, or one call through `run_agent(..., hooks=[...])`. Entry callbacks run from runtime/call hooks to agent hooks; completion and error callbacks unwind in reverse. Model hooks cover each physical `LanguageModel.generate(...)` or completed `LanguageModel.stream(...)` call. Realtime connect/event traffic does not emit model hooks.

Hooks observe lifecycle decisions but do not authorize tools, replace `AgentEvent`, or create spans. Approval policy remains authoritative, `AgentEvent` remains the ordered stream/history contract, and `AgentObserver` remains the tracing boundary. Hook failures propagate through the surrounding lifecycle: agent/model hook failures fail the run, while tool hook failures use the normal tool-error path. Keep hooks bounded and idempotent.

Run middleware wraps the complete root run:

```python
from zhivex_ai import AgentRunRequest


async def tenant_boundary(request: AgentRunRequest, call_next):
    if request.deps is None:
        raise PermissionError("Missing tenant dependencies.")
    return await call_next(request)


result = await run_agent(agent=agent, prompt="Review A-42.", deps=deps, middleware=[tenant_boundary])
```

Runtime middleware is outermost, then call middleware, then agent middleware. Middleware may update the request and must call `call_next(request)` exactly once unless it intentionally returns a cached `AgentRunResult`. Agent middleware applies to a root run; lifecycle run-hooks propagate to direct handoffs and child subagent runs.

## Next Steps

- Human-in-the-loop suspension and resume: [agents/approvals.md](./agents/approvals.md)
- Memory, checkpoints, and production Postgres state: [agents/durable-state.md](./agents/durable-state.md)
- Local, remote, and MCP registries: [agents/tool-registries.md](./agents/tool-registries.md)
- Durable DAG, functional-step, resume/fork, and declarative workflow orchestration: [WORKFLOWS.md](./WORKFLOWS.md)
- Backend production defaults: [OPERATIONS.md](./OPERATIONS.md)
- Security boundaries for tools, MCP, and skills: [../SECURITY.md](../SECURITY.md)

## Runtime Shape

`run_agent(...)` executes a complete loop and returns `AgentRunResult`. `stream_agent(...)` returns `AgentStreamResult`, which exposes the same loop as ordered events and can be collected into the final result. `resume_agent(...)` loads persisted session memory by `session_id`, attaches the latest checkpoint metadata when available, and appends new user input. `resume_agent_run(...)` resumes a suspended run after a pending tool approval is approved or denied.

The session transcript keeps the chronological order of the run: each tool result follows the assistant message that requested it. Transcripts saved by earlier versions, which placed tool results after the final answer, are reordered when the session is loaded and written back in the corrected order on the next save.

The app owns request identity, user identity, long-term storage policy, approval UI, audit retention, and compliance decisions. The SDK owns orchestration primitives and normalized runtime events.

## Tools And Handoffs

Use `tool(...)` for local tools and `ToolRegistry` for local, remote, or MCP-backed tool execution. The decorator forms derive a strict Pydantic input schema from annotations, use the docstring as the default description, and infer an output schema from the return annotation:

```python
from zhivex_ai import ToolExecutionContext, tool

@tool
async def lookup_project(project_id: str, context: ToolExecutionContext) -> dict[str, str]:
    """Load one project visible to the current tenant."""
    context.raise_if_cancelled()
    return {"project_id": project_id, "run_id": context.run_id or ""}
```

The existing factory form, such as `tool(name="lookup", schema=LookupInput, execute=lookup)`, remains supported. A parameter named or annotated as `ToolExecutionContext` is excluded from the model-visible schema. Tools receive that context with `run_id`, `tool_call_id`, an operation `idempotency_key`, optional `deadline_ms`, application dependencies, and the cooperative cancellation token. Use the idempotency key for every downstream write. If a tool exceeds its configured timeout, the runtime raises `ToolExecutionOutcomeUnknown` and stops instead of letting the model treat an uncertain external action as a normal tool failure.

Attach `input_guardrails=[...]` or `output_guardrails=[...]` to one tool when policy belongs at the operation boundary. Input guardrails run for local, remote, and MCP tools before approval or execution; an explicit replacement is schema-validated again, so the input shown for approval is exactly the input executed. Output guardrails can explicitly replace a value before it reaches the model or transcript. A tripwire or guardrail exception fails closed, emits only policy metadata rather than tool input/output or dependencies, and never exposes the underlying policy exception in the tool error. Guardrail callables are part of the durable approval fingerprint, so changing one invalidates a pending approval rather than resuming under a different policy.

See [Tool Registries And Permissions](./agents/tool-registries.md) before combining local, remote, or MCP tools.

For multi-agent work, use `handoff_to(...)` from a tool result or `create_subagent_tool(...)` for native subagent tools. Handoffs update `AgentTrace.orchestration_path` and emit handoff events.

`handoff_to(...)` is part of the stable direct-handoff contract. `create_subagent_tool(...)` and the higher-level native subagent-tool helpers remain beta.

`run_agent_group(...)` is the beta bounded fan-out helper. `max_concurrency` limits active members, `timeout_ms` applies per member, and `fail_fast=True` cancels siblings after the first reported failure while preserving result order. Shared `deps`, runtime hooks/middleware, sessions, and a group idempotency prefix propagate to member runs; use unique member names or explicit member idempotency keys.

## Human Approval

Local tools can set `requires_approval=True` and optional `permissions=[...]`. Attach an `approval_policy` to the agent, such as `permission_allowlist_approval_policy(...)`, or provide an app-owned async policy. Required approvals fail closed when no policy is configured, and the allowlist policy denies them when the tool declares no permissions. Policies can read `request.tool_metadata["requires_approval"]`. Return `ApprovalDecision.require_human(...)` to persist `AgentRunState(status="suspended")` with a `PendingApproval`; call `get_pending_agent_approvals(...)` and `resume_agent_run(...)` when the user responds. Built-in run stores atomically claim a pending approval before resume, so concurrent workers cannot execute the same approved tool twice.

Pending approvals also store a fingerprint of the tool schema, permissions, metadata, remote configuration, callable code, and captured public state. Resume fails closed if the registered tool changed. When one model response requests several tools and any call can suspend, the runtime executes that batch in order, preserves earlier results, and does not start later side effects past the approval boundary.

See [Human-In-The-Loop Approvals](./agents/approvals.md) for the complete suspension and resume flow.

Provider-managed approvals are beta and currently integrated for OpenAI and Azure OpenAI remote MCP approval flows. The runtime emits `AgentToolApprovalEvent`, appends the provider-specific approval response, and continues the loop.

## Persistence

Attach memory, checkpoint, and run stores independently:

- memory stores preserve session transcript/summary (see [context window and summaries](./agents/durable-state.md#context-window-and-summaries))
- checkpoint stores preserve per-step checkpoint records and expose the latest checkpoint metadata through `resume_agent(...)`
- run stores support idempotency, replay, snapshots, cancellation tree helpers, and pending approvals

Built-in run stores claim `idempotency_key` atomically. A concurrent duplicate receives the already-claimed run identity, including its original session id, and does not call the model again. Custom production stores used with idempotent runs must implement the same atomic `claim_idempotency_key(...)` contract.

Input guardrails receive the assembled model messages, including runtime context and caller input. Per-message edits, caller-only slice replacements, additions and reordering preserve which messages belong in the session transcript. When assigning a new `request.messages` list, retain the existing context messages (unchanged clones also work) so caller replacements remain identifiable. An ambiguous wholesale rewrite spanning both context and caller input fails with `ValidationError` before model dispatch rather than guessing a transcript boundary. To intentionally replace the entire request with new caller input, clear the message list and append the new messages.

When a redaction safety policy is attached, guarded prompt/messages, tool results, and full retained history feed the session, memory, summaries, run-store session snapshot and checkpoints. Runtime instructions, skill instructions and injected summaries stay outside the saved session transcript; caller-owned system messages remain part of it. Redaction follows the configured rules for normalized message content, including tool results and errors, generated code, and tool events. The default rules match credential assignments in any letter case (`API_KEY=...`, `"access_token": "..."`, `password=...`), `Bearer` and `Basic` credentials, and `sk-` keys. In structured values they also redact strings stored under credential key names.

Copies of content in provider metadata, such as OpenAI output text and raw tool-call payloads, and plaintext reasoning content are redacted too. Signed or encrypted provider data (thinking blocks, thought signatures), other opaque provider data, `raw_response` on in-memory results, pending approval arguments, lifecycle hook payloads, and application metadata are not redacted and still need an application-owned retention and redaction policy.

Checkpoint persistence removes remote/MCP credentials, sensitive URL credentials/query values, provider options, and raw provider responses. Checkpoints can still contain prompts, generated text, and non-secret tool data; apply your retention and tenant-isolation policy accordingly.

SQLite and in-memory stores have Stable contracts. SQLite supports single-host persistence; InMemory supports process-local tests and demos. Use Postgres for shared backend persistence. See [storage guarantees](./agents/durable-state.md#local-storage-guarantees).

See [Durable Agent State](./agents/durable-state.md) for concrete store setup.

For release-candidate verification against a real provider, select configured providers and run `make smoke-agents`. The strict gate verifies an actual agent tool loop rather than generation alone. CI and publish workflows also run the Postgres integration suite whenever `ZHIVEX_TEST_POSTGRES_DSN` is configured.

## Failure Semantics

`run_agent(...)` raises for unrecoverable runtime failures. If `run_store` is configured, failed runs persist `status="failed"` and `error` metadata. Runs that require explicit human approval persist `status="suspended"` and return an `AgentRunResult` whose `state.pending_approvals` can be shown to an approval UI.

Denied local tool approvals are recorded as tool-result errors and the loop can continue. Guardrail tripwires, missing handoff targets, model errors, provider-managed approvals without a policy, tool errors that escape the tool loop, and max-step/max-handoff failures are runtime failures. Durable cancellation remains a run-store record. To stop work promptly in the same process, pass one `AgentCancellationToken` into the run and into `cancel_agent_run(...)` or `cancel_agent_run_tree(...)`; provider waits are cancelled, and tools can observe the token through `ToolExecutionContext`. Synchronous worker threads and external side effects cannot be rolled back, so destination idempotency and reconciliation remain required.

Replay helpers analyze stored `AgentRunState`; they do not re-execute providers.

## Streaming Events

`stream_agent(...)` emits ordered agent events:

- `run-start`
- `delegation-start` / `delegation-finish`
- `tool-call`, `tool-approval`, `tool-result`
- `guardrail`
- `text-delta`
- `checkpoint`
- `handoff-*`
- `finish` or `error`

Output guardrails cover every generated response in the current segment, including provider-managed approval continuations, while retaining prior session history and provider approval responses separately. Output guardrails can buffer text until checks pass, but tool lifecycle and approval events remain live so UIs can show progress. The private foundation stream used by the agent retains only the latest event; the agent's public replay and trace retention still follow their configured limits. Final text, message parts and guardrail text buffers can still grow with output. Cancellation, timeout and event-delivery failure close and await the provider iterator before the agent stream settles.

Stable `stream_live_agent(...)` now uses the same run-store idempotency, middleware, tool timeout, pending-approval suspension/resume, terminal-state, and cancellation boundaries where the realtime transport permits them. The normalized runtime is Stable: use a durable run store for approval/recovery, and validate the exact provider/model session behavior live.

If an application-supplied event callback raises, the runtime raises `AgentEventDeliveryError`. Check `durable_state_committed`: `False` means the run was persisted as failed before model execution continued; `True` means the terminal run state already won and must not be rewritten merely because delivery failed. Reconcile the event sink by `run_id` instead of retrying the agent action blindly.
