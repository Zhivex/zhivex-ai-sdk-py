# Human-In-The-Loop Approvals

Tools can request approval:

```python
from zhivex_ai import ApprovalDecision, get_pending_agent_approvals, resume_agent_run, tool

lookup = tool(
    name="lookup",
    schema=dict[str, str],
    execute=lambda input: {"ok": True},
    permissions=["project:read"],
    requires_approval=True,
)
```

Attach `approval_policy` to the agent. The policy can allow, deny, or return an approval decision with a reason. A local tool with `requires_approval=True` fails closed when the agent has no approval policy; the tool callable is not invoked.

Return `ApprovalDecision.require_human(...)` when a tool call must wait for a person. With a run store configured, the SDK persists `AgentRunState(status="suspended")` and a `PendingApproval` entry before the tool executes:

```python
async def approval_policy(request):
    if "billing:write" in request.tool_permissions:
        return ApprovalDecision.require_human("Manager approval required.")
    return True
```

Use `get_pending_agent_approvals(store, run_id)` to load approval requests for a UI. When the user responds, call `resume_agent_run(agent=agent, run_id=run_id, approval_id=approval_id, approved=True)` to execute the pending tool and continue the model loop. Pass `approved=False` to resume with a denied tool-result error.

### Session continuity

Suspension records the session's history, summary, state, and JSON-serializable metadata in `AgentRunState.metadata["resume_session"]`. `resume_agent_run(...)` restores that session, rebuilds the model context (instructions, active skills, summary, and recent history), and appends only the messages produced by the suspended run and its continuation. If the memory store gained newer messages for the same session while the run was suspended, the stored history is used. The snapshot is removed from the parent run once the continuation returns, so treat suspended run records with the same access and retention controls as session memory.

Runs suspended by a version that did not record this snapshot reload the session from the agent's memory store. Without a memory store, their earlier context is kept as transcript messages, minus recognizable runtime instructions.

After a direct handoff, pass the original root agent to `resume_agent_run(...)`, including when reconstructing agents after a process restart. The runtime locates the suspended delegate through the root's subagents or the registry, keeps its tools and instructions, and applies the root's output type, mode, name, and description to the continuation. A root without `output_type` continues to return string output even if the delegate declares a schema. Invalid typed output fails the continuation and reconciles the claimed parent run as failed.

`resume_agent_run(...)` atomically claims the pending approval before executing its tool. The in-memory, SQLite, and Postgres run stores provide this operation; concurrent resume attempts are rejected so they cannot execute the same tool twice. A custom `AgentRunStore` that needs approval resume must also implement `claim_pending_approval(run_id, approval_id, *, claim_token, claimed_at_ms)`. The method must atomically return the claimed `AgentRunState` to one caller and `None` to all competing callers. If a claimed continuation fails, the parent run is marked failed instead of automatically retrying a tool whose side effects may already have happened.

The pending record is bound to a fingerprint of the full tool definition and executor. Changing its schema, permissions, metadata, remote configuration, callable code, closure values, partial arguments, or callable-object public state invalidates the approval. Older pending records without a fingerprint fail closed and must be requested again.

If a model response contains several local tool calls and one can suspend, the runtime executes the batch sequentially. Results completed before the approval boundary are persisted; calls after the suspended call are not started and may be requested again by the model after resume.

The SDK owns the durable run-state queue, event stream, and resume mechanics. Your application still owns user identity, authorization checks, notification delivery, approval UI, and audit retention.

Provider-managed approvals are beta. They currently cover OpenAI and Azure OpenAI remote MCP approval payloads and reuse the same `approval_policy` hook.

## Built-in policies

These helpers are Beta.

`permission_allowlist_approval_policy(*permissions)` approves a tool only when all of its `permissions` are allowed. A tool that requires approval but declares no permissions is denied, because the allowlist has nothing to check. Tools that do not require approval and declare no permissions are approved.

`create_approval_policy(preset=...)`, which `create_safety_policy(...)` uses by default, offers three presets:

| Preset | Behavior |
| --- | --- |
| `permissive` | Approves every tool not listed in `deny_tool_names`. |
| `review_sensitive` | Requests human review for sensitive tool names, permissions, and hosted tool classes, and for any tool that requires approval. |
| `locked_down` | Denies every tool not listed in `allow_tool_names`. |

Under `review_sensitive`, the run is suspended when the agent has a `run_store`, so a person can answer through `resume_agent_run(...)`. Without a run store the suspension could not be resumed, so the call is denied. Provider-managed approvals cannot be suspended and are denied as well.

`apply_safety_policy_to_agent(...)` combines its approval policy with one already attached to the agent. A tool runs only if both approve. A denial from either wins, and otherwise a request for human review from either suspends the run. List tools in `ApprovalPolicyOptions(allow_tool_names=[...])` to leave them to the existing policy, or pass `approval=False` to keep only the existing policy.

The runtime sets `request.tool_metadata["requires_approval"]` to `True` when a tool requires approval, either explicitly or by default for remote and MCP tools.
