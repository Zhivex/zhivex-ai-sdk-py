# Zhivex AI SDK for Python

[![CI](https://img.shields.io/github/actions/workflow/status/Zhivex/zhivex-ai-sdk-py/ci.yml?branch=main&label=CI)](https://github.com/Zhivex/zhivex-ai-sdk-py/actions)
[![PyPI](https://img.shields.io/pypi/v/zhivex-ai-sdk)](https://pypi.org/project/zhivex-ai-sdk/)
[![Python](https://img.shields.io/pypi/pyversions/zhivex-ai-sdk)](https://pypi.org/project/zhivex-ai-sdk/)
[![License](https://img.shields.io/pypi/l/zhivex-ai-sdk)](./LICENSE)

Zhivex AI SDK for Python is an async-first runtime for building reliable agents across multiple AI providers.

[Quickstart](./docs/QUICKSTART.md) · [Agent guide](./docs/AGENTS.md) ·
[Python documentation](https://sdk.zhivex.ai/doc/python/getting-started)

Version 0.32.0 was published on [PyPI](https://pypi.org/project/zhivex-ai-sdk/0.32.0/) on 2027-01-02 (UTC). It corrects agent history, approvals and streaming, normalizes results and token usage across providers, and adds coverage for new text, media and decision models. **Before upgrading**, read the [0.32.0 upgrade guide](docs/releases/0.32.0.md#upgrading). The release notes also list the [verified distribution hashes](docs/releases/0.32.0.md#verification-and-publication). From versions earlier than 0.31.0, also finish or reconcile in-flight retryable agent steps as described in the [0.31.0 upgrade guide](docs/releases/0.31.0.md#upgrading).

## Quick Start

Requires Python 3.11 or newer. Install in a virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install zhivex-ai-sdk
```

Save this example as `agent.py` and run `.venv/bin/python agent.py`. A scripted mock model calls one tool and answers, so it needs no API key. The mock helpers are Beta and come from focused namespaces. In a checkout, run `.venv/bin/python examples/agents/quickstart_offline.py`.

```python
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
```

It prints:

```text
{'project': 'Apollo', 'status': 'on track'}
Apollo is on track.
```

To use a real provider, set `OPENAI_API_KEY` and replace the mock model with `create_openai()("gpt-6-luna")`. [examples/agents/quickstart_agent.py](./examples/agents/quickstart_agent.py) shows that version, and the [quickstart](./docs/QUICKSTART.md) covers live verification. Switching providers changes only provider construction and the model ID.

## Documentation

- Understand the product boundary and non-goals: [docs/SCOPE.md](./docs/SCOPE.md)
- Install and verify one portable agent: [docs/QUICKSTART.md](./docs/QUICKSTART.md)
- Configure a provider: [docs/PROVIDERS.md](./docs/PROVIDERS.md) and [provider recipes](./docs/guides/providers.md)
- Generate text, objects, streams, grounding and audio: [foundation recipes](./docs/guides/foundation.md) and [files and multimodal input](./docs/guides/multimodal.md)
- Add tools, handoffs, sessions and approvals: [docs/AGENTS.md](./docs/AGENTS.md) and [agent recipes](./docs/guides/agents.md)
- Add gateway fallback, middleware and UI transport: [docs/GATEWAY.md](./docs/GATEWAY.md) and [integration recipes](./docs/guides/integrations.md)
- Run in production: [docs/OPERATIONS.md](./docs/OPERATIONS.md), [docs/OBSERVABILITY.md](./docs/OBSERVABILITY.md), [SECURITY.md](./SECURITY.md) and [docs/TROUBLESHOOTING.md](./docs/TROUBLESHOOTING.md)
- Extensions: [workflows](./docs/WORKFLOWS.md), [evaluations](./docs/EVALUATIONS.md), [decisions](./docs/DECISIONS.md), [protocols](./docs/PROTOCOLS.md), [CLI](./docs/CLI.md) and [realtime](./docs/agents/live-realtime.md)
- Maturity and architecture: [docs/PARITY_MATRIX.md](./docs/PARITY_MATRIX.md) and [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- Recent releases and models: [highlights](./docs/guides/release-highlights.md) and the [January 1 model refresh](./docs/MODEL_REFRESH_2027_01_01.md)
- Contributing: [CONTRIBUTING.md](./CONTRIBUTING.md), [dependency compatibility](./docs/DEPENDENCY_COMPATIBILITY.md) and [.env.example](./.env.example)

The SDK portal hosts a [getting-started guide](https://sdk.zhivex.ai/doc/python/getting-started) and a [versioned reference](https://sdk.zhivex.ai/doc/python/0.30.0/reference/index) for Python 0.30.0. See the [portal maintenance guide](docs/DOCUMENTATION_SITE.md).

## Product Boundary

| Layer | What belongs here | Adoption guidance |
| --- | --- | --- |
| Agent core | `Agent`, tools, streaming, handoffs, sessions, approvals, durable run state, replay | Default starting point |
| Foundation | Text, structured output, embeddings, grounding, normalized messages | Use directly or through agents |
| Providers and gateway | Portable adapters, native escape hatches, fallback routing | Choose only the providers your app needs |
| Stable orchestration | `zhivex_ai.workflows` core, stores, leases, migration, resume/fork/cancel | Adopt when the application needs durable coordination |
| Optional extensions | `zhivex_ai.evals`, `zhivex_ai.model_profiles`, `zhivex_ai.decisions`, `zhivex_ai.integrations`, `zhivex_ai.beta`, named workflow-engine adapters | Beta; isolate behind app-owned boundaries |
| Incubating capabilities | `zhivex_ai.experimental`, including provider-native live experiments | Experimental; expect contract changes |

- `Agent`, `run_agent()`, and `stream_agent()` with typed dependencies and outputs
- `generate_text()`, `stream_text()`, `generate_object()`, `stream_object()`, embeddings, and grounded text
- One `ZhivexAIError` base class for SDK errors
- Gateway fallback, transport helpers, model catalog helpers, and observability hooks
- Stable realtime/live voice sessions plus `stream_live_agent()` under `zhivex_ai.live`, with durable approval suspension, idempotency, middleware, tool timeouts, and cancellation for voice-first agents
- A beta skill-package layer with the `zhivex-skills` CLI

## Stability And Support

Zhivex AI SDK is now published as a beta package with a documented stable surface, explicit stability levels, and versioning rules for downstream integrators.

Import the Stable core from `zhivex_ai` and Beta or Experimental APIs from their focused namespaces, such as `zhivex_ai.evals` or `zhivex_ai.beta.agents`. Existing root imports keep working. See [STABILITY.md](./STABILITY.md), [VERSIONING.md](./VERSIONING.md), [SUPPORT.md](./SUPPORT.md), and [CHANGELOG.md](./CHANGELOG.md).

## Installation

```bash
pip install zhivex-ai-sdk
pip install "zhivex-ai-sdk[realtime]"
pip install "zhivex-ai-sdk[postgres]"
pip install "zhivex-ai-sdk[mcp]"
pip install "zhivex-ai-sdk[api]"
pip install "zhivex-ai-sdk[a2a]"
pip install "zhivex-ai-sdk[ag-ui]"
pip install "zhivex-ai-sdk[otel]"
pip install "zhivex-ai-sdk[docx]"
```

To install the exact [0.32.0 release](https://pypi.org/project/zhivex-ai-sdk/0.32.0/), run `python -m pip install "zhivex-ai-sdk==0.32.0"`.

## Supported Providers

Provider factories now return a `ProviderBundle` with two explicit namespaces:

- `provider("model-id")` or `provider.portable.language_model("model-id")` for the strict portable contract
- `provider.native.language_model("model-id")` for provider-specific options, hosted tools, and escape hatches

Portable construction fails fast for providers that do not satisfy the portable contract. Those providers remain available through `provider.native`.

For production API work, the current ten-provider tier-1 story for the stable surface is OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex, Qwen, Kimi/Moonshot, DeepSeek, Meta Model API, and vLLM. Other providers remain available, but their supported feature set should be evaluated against the matrix below and the stability definitions in [STABILITY.md](./STABILITY.md).

Meta Model API is tier-1 only for the Stable `create_meta()` factory and Standard `muse-spark-1.2` portable text, streaming, structured output, callable tools, agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`. Portable retrieval injects bounded `PortableDocument` text into the request; it does not call Meta Files, hosted search, or raw Responses. Hosted-tool helpers, Files, raw Responses, hosted tools, and multimodal/native extras remain Beta. Tier-1 means contract-supported, not release-certified. See [docs/providers/meta.md](./docs/providers/meta.md).

`N/A` in the portable table means `provider(...)` is disabled for that provider. The `Agent Capabilities` table is beta metadata. See the [provider behavior notes](./docs/guides/providers.md#tool-calling-notes).

<!-- BEGIN GENERATED SUPPORT MATRIX -->
### Tier-1 Providers

These providers back the stable portable contract for production API work in this SDK today:

- `openai`
- `anthropic`
- `azure-openai`
- `gemini`
- `vertex`
- `qwen`
- `kimi`
- `deepseek`
- `meta`
- `vllm`

Tier-1 identifies shared contract coverage; it does not establish live release certification.
Provider evidence is fail-closed: without separately validated evidence for the exact release artifact,
portable providers remain `contract-supported`. Certification does not change portability, API stability, or Tier-1 membership.

### Provider Evidence

| Provider | Evidence Status |
| --- | --- |
| anthropic | contract-supported |
| azure-openai | contract-supported |
| bedrock | experimental/native-only |
| deepseek | contract-supported |
| gemini | contract-supported |
| kimi | contract-supported |
| meta | contract-supported |
| ollama | experimental/native-only |
| openai | contract-supported |
| openrouter | experimental/native-only |
| qwen | contract-supported |
| vertex | contract-supported |
| vllm | contract-supported |

### Portable Support

| Provider | Tier | Portable Badge | Text | Streaming | Structured Output | Tools | Embeddings | Grounding | Retrieval | Transcription | Speech |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anthropic | portable | Yes | Yes | Yes | Yes | Yes | No | Yes | Yes | No | No |
| azure-openai | portable | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| bedrock | native-only | No | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| deepseek | portable | Yes | Yes | Yes | Yes | Yes | No | No | No | No | No |
| gemini | portable | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| kimi | portable | Yes | Yes | Yes | Yes | Yes | No | No | No | No | No |
| meta | portable | Yes | Yes | Yes | Yes | Yes | No | No | Yes | No | No |
| ollama | compatibility | No | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| openai | portable | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| openrouter | native-only | No | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| qwen | portable | Yes | Yes | Yes | Yes | Yes | Yes | No | No | No | No |
| vertex | portable | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| vllm | portable | Yes | Yes | Yes | Yes | Yes | Yes | No | Yes | Yes | No |

### Native Extras

| Provider | Text | Streaming | Structured Output | Tools | Embeddings | Grounding | Transcription | Speech | Files | File Search | Images | Uploads | Moderations | Batches | Videos | Media | Interactions | Containers | Skills | Realtime | Responses | Conversations | Caches | Token Count | Formulas | Messages | Managed Agent Sessions | GPT-Live | Voices | Rerank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anthropic | Yes | Yes | Yes | Yes | No | Yes | No | No | Yes | No | No | No | No | No | No | No | No | No | No | No | No | No | No | Yes | No | Yes | No | No | No | No |
| azure-openai | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | Yes | Yes | No | No | No | No | No | No | No | No | Yes | Yes | Yes | No | No | No | No | No | No | No | No |
| bedrock | Yes | Yes | No | Yes | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No | Yes | No | No | No | No | No | No | No | No | No | No |
| deepseek | Yes | Yes | Yes | Yes | No | No | No | No | Yes | No | No | No | No | No | No | No | No | No | No | No | Yes | No | No | No | No | No | No | No | No | No |
| gemini | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | No | Yes | Yes | Yes | Yes | No | No | Yes | No | No | Yes | Yes | No | No | No | No | Yes | No |
| kimi | Yes | Yes | Yes | Yes | No | No | No | No | Yes | No | No | No | No | Yes | No | No | No | No | No | No | No | No | No | Yes | Yes | No | No | No | No | No |
| meta | Yes | Yes | Yes | Yes | No | No | Yes | No | Yes | No | Yes | No | No | No | Yes | No | No | No | No | Yes | Yes | No | No | No | No | No | No | No | No | No |
| ollama | Yes | Yes | Yes | Yes | Yes | No | Yes | Yes | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No |
| openai | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | No | No | Yes | Yes | Yes | Yes | Yes | No | No | No | No | Yes | Yes | No | No |
| openrouter | Yes | Yes | Yes | Yes | Yes | No | Yes | Yes | No | No | Yes | No | No | No | Yes | Yes | No | No | No | No | No | No | No | No | No | No | No | No | No | No |
| qwen | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | Yes | No | No | Yes | Yes | No | No | No | No | Yes | Yes | No | No | No | No | No | No | No | No | Yes |
| vertex | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | No | Yes | No | No | Yes | Yes | Yes | Yes | No | No | Yes | No | No | Yes | Yes | No | No | No | No | No | No |
| vllm | Yes | Yes | Yes | Yes | Yes | No | Yes | No | No | No | No | No | No | No | No | No | No | No | No | Yes | No | No | No | No | No | No | No | No | No | No |

### Agent Capabilities

| Provider | Support Tier | Tool Choice None | Approval Requests | Hosted Web Search | Hosted File Search | Remote MCP | Computer Use | Code Execution | Toolsets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anthropic | tier-b | Yes | No | Yes | No | No | No | Yes | Yes |
| azure-openai | tier-a | Yes | Yes | Yes | Yes | Yes | Yes | No | No |
| bedrock | tier-b | Yes | No | No | No | No | No | No | No |
| deepseek | tier-b | Yes | No | No | No | No | No | No | No |
| gemini | tier-b | Yes | No | Yes | Yes | No | Yes | Yes | No |
| kimi | tier-b | Yes | No | No | No | No | No | No | Yes |
| meta | tier-b | No | No | Yes | No | No | No | No | Yes |
| ollama | tier-c | No | No | No | No | No | No | No | No |
| openai | tier-a | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No |
| openrouter | tier-c | Yes | No | Yes | No | No | No | No | No |
| qwen | tier-b | Yes | No | Yes | Yes | Yes | No | Yes | No |
| vertex | tier-b | Yes | No | Yes | Yes | No | Yes | Yes | No |
| vllm | tier-b | Yes | No | No | No | No | No | No | No |
<!-- END GENERATED SUPPORT MATRIX -->

## Examples

See [examples/README.md](./examples/README.md) for the full list. Highlights:

- Text: [openai_text.py](./examples/text/openai_text.py), [meta_text.py](./examples/text/meta_text.py), [stream_text.py](./examples/text/stream_text.py), [structured_output.py](./examples/text/structured_output.py), [deepseek_native.py](./examples/text/deepseek_native.py)
- Local Ollama: [ollama_text.py](./examples/text/ollama_text.py)
- Local vLLM: [vllm_text.py](./examples/text/vllm_text.py)
- Agents: [quickstart_agent.py](./examples/agents/quickstart_agent.py), [agent_basic.py](./examples/agents/agent_basic.py), [stream_agent.py](./examples/agents/stream_agent.py), [mcp_tools.py](./examples/agents/mcp_tools.py)
- Agent skills: [skills.py](./examples/agents/skills.py)
- Realtime: [openai_realtime.py](./examples/realtime/openai_realtime.py), [gemini_realtime.py](./examples/realtime/gemini_realtime.py), [live_agent_realtime.py](./examples/realtime/live_agent_realtime.py)
- Audio: [transcribe_audio.py](./examples/audio/transcribe_audio.py), [generate_speech.py](./examples/audio/generate_speech.py)
- Integrations: [ui_messages.py](./examples/integrations/ui_messages.py), [http_responses.py](./examples/integrations/http_responses.py), [gateway_fallback.py](./examples/integrations/gateway_fallback.py)
- Production: [fastapi_agent_api.py](./examples/production/fastapi_agent_api.py), [worker_resume.py](./examples/production/worker_resume.py)

For real provider validation, see the [live smoke runner](./examples/README.md#live-smoke).

## License

MIT. See [LICENSE](./LICENSE).
