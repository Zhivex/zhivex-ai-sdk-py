from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhivex_ai import (  # noqa: E402
    Agent,
    ApprovalDecision,
    ModelMessage,
    ToolCall,
    apply_safety_policy_to_agent,
    create_agent_session,
    create_in_memory_agent_run_store,
    create_safety_policy,
    create_text_message,
    permission_allowlist_approval_policy,
    resume_agent_run,
    run_agent,
    tool,
    tool_call_part,
)
from zhivex_ai.evals import GenerateResult, create_mock_language_model  # noqa: E402


def lookup_model():
    return create_mock_language_model(
        responses=[
            GenerateResult(
                messages=[
                    ModelMessage(
                        role="assistant",
                        parts=[tool_call_part(ToolCall(id="call_1", name="lookup", input={"item": "apollo"}))],
                    )
                ],
                finish_reason="tool-calls",
            ),
            GenerateResult(text="Approved lookup completed.", messages=[create_text_message("assistant", "Approved lookup completed.")]),
        ]
    )


async def main() -> None:
    agent = Agent(
        name="assistant",
        model=lookup_model(),
        approval_policy=permission_allowlist_approval_policy("project:read"),
        tools={
            "lookup": tool(
                name="lookup",
                schema=dict[str, str],
                execute=lambda input: {"item": input["item"], "status": "ok"},
                permissions=["project:read"],
                requires_approval=True,
            )
        },
    )

    result = await run_agent(agent=agent, prompt="Look up Apollo.")
    print(result.text)
    print([event.type for event in result.trace.events])

    # Suspending for a person and resuming keeps the original session.
    agent.model = lookup_model()
    agent.run_store = create_in_memory_agent_run_store()
    agent.approval_policy = lambda request: ApprovalDecision.require_human("Confirm the lookup.")
    session = create_agent_session(state={"project": "apollo"})
    suspended = await run_agent(agent=agent, session=session, prompt="Look up Apollo.")
    resumed = await resume_agent_run(agent=agent, run_id=suspended.run_id, approved=True)
    print(resumed.session.state)
    print([message.role for message in resumed.session.messages])

    # The Beta safety policy adds its own review on top of the allowlist.
    agent.model = lookup_model()
    agent.approval_policy = permission_allowlist_approval_policy("project:read")
    safe_agent = apply_safety_policy_to_agent(agent, create_safety_policy(preset="review_sensitive"))
    pending = await run_agent(agent=safe_agent, prompt="Look up Apollo.")
    if pending.state is not None:
        print(pending.state.status, [approval.reason for approval in pending.state.pending_approvals])


if __name__ == "__main__":
    asyncio.run(main())
