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
    create_agent_run_snapshot,
    create_agent_trace_artifact,
    create_agent_trace_collector,
    create_in_memory_agent_run_store,
    replay_agent_run,
    stream_agent,
    summarize_agent_trace,
)
from zhivex_ai.evals import create_mock_language_model  # noqa: E402


async def main() -> None:
    store = create_in_memory_agent_run_store()
    agent = Agent(name="assistant", model=create_mock_language_model(), run_store=store)
    collector = create_agent_trace_collector(max_events_per_run=100)
    async with stream_agent(agent=agent, prompt="Draft an update", idempotency_key="update-1") as stream:
        async for event in stream.event_stream():
            await collector(event)
        result = await stream.collect()
    print([item["type"] for item in collector.get_events(result.run_id)])
    state = await store.load(result.run_id)
    if state is None:
        raise RuntimeError("run state was not persisted")

    print(create_agent_run_snapshot(state).output_text)
    print(replay_agent_run(state).timeline[0].type)
    artifact = create_agent_trace_artifact(state)
    print(artifact.status)
    print(summarize_agent_trace(artifact).steps)


if __name__ == "__main__":
    asyncio.run(main())
