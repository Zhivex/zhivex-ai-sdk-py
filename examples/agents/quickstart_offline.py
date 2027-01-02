"""Run an agent tool loop offline with a scripted mock model. No API key needed."""

import asyncio

from pydantic import BaseModel

from zhivex_ai import Agent, ModelMessage, ToolCall, run_agent, tool
from zhivex_ai.beta.foundation import tool_call_part
from zhivex_ai.evals import GenerateResult, create_mock_language_model


class ProjectStatusInput(BaseModel):
    project: str


def lookup_project_status(input: ProjectStatusInput) -> dict[str, str]:
    return {"project": input.project, "status": "on track"}


async def main() -> None:
    call = ToolCall(id="call_1", name="lookup_project_status", input={"project": "Apollo"})
    model = create_mock_language_model(
        responses=[
            GenerateResult(
                messages=[ModelMessage(role="assistant", parts=[tool_call_part(call)])],
                finish_reason="tool-calls",
            ),
            GenerateResult(text="Apollo is on track.", finish_reason="stop"),
        ]
    )
    agent = Agent(
        name="project-assistant",
        instructions="Use the project-status tool, then answer concisely.",
        model=model,
        tools={
            "lookup_project_status": tool(
                name="lookup_project_status",
                description="Returns the current status for a project.",
                schema=ProjectStatusInput,
                execute=lookup_project_status,
            )
        },
    )

    result = await run_agent(agent=agent, prompt="What is the status of Apollo?")
    print(result.tool_results[0].output)
    print(result.text)


asyncio.run(main())
