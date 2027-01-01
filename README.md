# Zhivex AI SDK for Python

Version 0.32.0 is in preparation. The [provider upgrade guide](docs/releases/0.32.0.md) covers Vertex Carbon, Kimi K3.1, Claude 5.2, Azure GPT-6.2/6.3, Terra, DeepSeek web tools and new media routes. For Gemini Developer API speech, migrate to `gemini-3.8-flash-tts` before December 18. The [Decisions example](examples/text/gemini_decisions.py) and [Live and Duplex example](examples/realtime/gemini_realtime.py) use Beta provider features.

Version 0.31.0 was published on [PyPI](https://pypi.org/project/zhivex-ai-sdk/0.31.0/)
on 2026-12-16 (UTC). It adds optional gateway replay limits and fixes
live-agent redaction, approval recovery and workflow retry keys.

**Before upgrading**, finish or reconcile in-flight retryable agent steps.
See the [upgrade guide](docs/releases/0.31.0.md#upgrading) and
[verified distribution hashes](docs/releases/0.31.0.md#verification-and-publication).

[Version 0.30.0](https://pypi.org/project/zhivex-ai-sdk/0.30.0/) was published
on 2026-12-12. It adds GPT-6.3 Astra, GPT-6.2, Gemini 4,
Qwen4-Max and Claude Haiku 5.5, and fixes streaming fallback, tool execution
and session recovery. See the [0.30.0 release notes](docs/releases/0.30.0.md)
for compatibility details and publication status.

Version 0.29.0 adds **Experimental**, application-owned
OpenAI Responses GA computer execution and independent task verification in
`zhivex_ai.experimental`. It preserves the Stable root API and existing preview
declarations. Protected exact-artifact certification and
[PyPI publication](https://pypi.org/project/zhivex-ai-sdk/0.29.0/) completed on
2026-10-06 in [release workflow 37500464382](https://github.com/Zhivex/zhivex-ai-sdk-py/actions/runs/37500464382),
from `b25230c9af18dcf6a70b3c67b4c73f95d9851975`. No native
computer parity across providers is claimed. See the
[0.29.0 release scope](docs/releases/0.29.0.md) and
[computer execution contracts and limitations](docs/COMPUTER_USE.md).

The prior 0.28.4 reliability release completed protected
certification and [PyPI publication](https://pypi.org/project/zhivex-ai-sdk/0.28.4/)
on 2026-10-04 in [release workflow 37220854989](https://github.com/Zhivex/zhivex-ai-sdk-py/actions/runs/37220854989),
from `73a5dd44ac8ce391104da4f19400af25b9a6e407`. It does not contain the
computer-use changes. See its [release history](docs/releases/0.28.4.md), the
[architecture guide](docs/ARCHITECTURE.md) and
[model refresh](docs/MODEL_REFRESH_2026_09_30.md).

[![CI](https://img.shields.io/github/actions/workflow/status/Zhivex/zhivex-ai-sdk-py/ci.yml?branch=main&label=CI)](https://github.com/Zhivex/zhivex-ai-sdk-py/actions)
[![PyPI](https://img.shields.io/pypi/v/zhivex-ai-sdk)](https://pypi.org/project/zhivex-ai-sdk/)
[![Python](https://img.shields.io/pypi/pyversions/zhivex-ai-sdk)](https://pypi.org/project/zhivex-ai-sdk/)
[![License](https://img.shields.io/pypi/l/zhivex-ai-sdk)](./LICENSE)

Zhivex AI SDK for Python is an async-first runtime for building reliable agents across multiple AI providers.

[Quickstart](./docs/QUICKSTART.md) · [Agent guide](./docs/AGENTS.md) ·
[Python documentation](https://sdk.zhivex.ai/doc/python/getting-started)

## Quick Start

Requires Python 3.11 or newer. Install in a virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install zhivex-ai-sdk
```

Set `OPENAI_API_KEY`, save this example as `agent.py`, and run
`.venv/bin/python agent.py`. Provider calls require an API key.

```python
import asyncio

from zhivex_ai import Agent, create_in_memory_agent_memory_store, create_openai, run_agent


async def main() -> None:
    openai = create_openai()
    agent = Agent(
        name="assistant",
        instructions="Be concise and remember prior turns.",
        model=openai("gpt-5.6-terra"),
        memory=create_in_memory_agent_memory_store(),
    )

    first = await run_agent(agent=agent, prompt="Remember that project Apollo is important.")
    second = await run_agent(agent=agent, session=first.session, prompt="What project did I mention?")

    print(second.text)


asyncio.run(main())
```

The core product is deliberately small:

- define an `Agent` once and run it with `run_agent()` or `stream_agent()`
- use one portable contract for messages, tools, structured output, embeddings, and model calls
- add sessions, durable state, human approval, replay, gateway fallback, and observability when the application needs them
- keep provider-specific behavior behind explicit `provider.native.*` escape hatches

Stable workflow orchestration, evaluation pipelines, protocol hosting, packaged skills, the general CLI/playground, and realtime voice are available, but they are optional extensions rather than prerequisites for building an agent. Named external-engine adapters remain Beta contracts owned by the application.

## Documentation

Read the [Python getting-started guide](https://sdk.zhivex.ai/doc/python/getting-started)
and [versioned Python reference](https://sdk.zhivex.ai/doc/python/0.28.3/reference/index)
on the SDK portal. The portal currently documents Python 0.28.3 and is built from
the separate sdk-page repository. Documentation maintenance and release ownership
are described in the [portal maintenance guide](docs/DOCUMENTATION_SITE.md).

## Why Zhivex AI SDK

Modern AI apps usually start simple and then drift into provider lock-in:

- OpenAI requests look one way
- Anthropic uses a different message format
- Gemini and Vertex differ again
- local and routed setups add yet another layer

Zhivex AI SDK gives you a common agent runtime and model contract so your application code can stay stable while providers change underneath. Start with one agent and one provider; adopt the rest only when the product requires it.

## Build One Portable Agent

```python
import asyncio

from pydantic import BaseModel

from zhivex_ai import Agent, create_openai, run_agent, tool


class ProjectStatusInput(BaseModel):
    project: str


def lookup_project_status(input: ProjectStatusInput) -> dict[str, str]:
    return {"project": input.project, "status": "on track"}


async def main() -> None:
    provider = create_openai()
    agent = Agent(
        name="project-assistant",
        instructions="Use the project-status tool, then answer concisely.",
        model=provider("gpt-5.6-terra"),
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
    print(result.text)


asyncio.run(main())
```

The agent code uses the portable model contract while the application owns the tool and its data. Run the complete example with `.venv/bin/python examples/agents/quickstart_agent.py`. Switching to another portable provider changes provider construction and the model ID, not the agent runtime. Follow the [quickstart](./docs/QUICKSTART.md) for installation plus offline and live verification.

For reproducible development and the minimum/latest dependency matrix, see [dependency compatibility](./docs/DEPENDENCY_COMPATIBILITY.md). Realtime websocket users should install `zhivex-ai-sdk[realtime]`; core installation no longer includes websockets.

## Resource ownership

Use `async with HTTPTransport() as transport` and pass `fetch=transport` to provider factories when the application owns the connection pool. For default pools, call `await aclose_default_clients()` on the same event loop during shutdown. Both helpers are available from `zhivex_ai`.

Use stream results as async context managers, or call `await result.aclose()` in a `finally` block, to cancel upstream work on disconnect. Set `stream_buffer_size=4096` for bounded event retention; full replay remains the compatibility default. A lagging consumer receives `ValidationError` instead of silently missing events. See [the streaming example](./examples/text/stream_text.py) and [production guidance](./PRODUCTION_APIS.md).

Set `GatewayConfig(adapters=..., stream_buffer_size=4096)` to limit replay across gateway routes. A positive `stream_buffer_size` on `gateway.stream_text` or `gateway.stream_object` overrides that limit. Object readers rebuild partial JSON from retained deltas. See [gateway streaming](./docs/GATEWAY.md#stream-retention).

The agent runtime, foundation and gateway accept `total_timeout_ms` for one monotonic budget across awaited work, tools, retries and fallbacks. `timeout_ms` retains its per-call meaning; `retry_jitter` is opt-in. Set `Agent(trace_event_limit=4096, ...)` to bound retained trace events and supply the default agent stream buffer limit. The agent's private generation stream retains only its latest event because the runtime consumes callbacks and the final result. Full response text and messages still grow with output; apply output and run limits separately.

Postgres agent stores now own a bounded lazy pool, or borrow an injected `pool=`. Initialize them during startup and close owned stores during shutdown with `await store.close()` or an async context manager. Use `await SQLiteAgentRunStore.open(path)` when constructing a run store on the event loop; the existing synchronous constructor remains compatible.

The internal module boundaries and validation commands are documented in [SDK architecture](./docs/ARCHITECTURE.md).

## January model refresh

The [January 1 refresh](docs/MODEL_REFRESH_2027_01_01.md) adds Gemini Helium, Kimi K3.2 Flash, Claude 5.6, GPT-6.2 Cyber, GPT-Live 1.2 and Muse Wonder and Ember. Unprofiled IDs from these families inherit a family contract, and `entry.retirement_date` exposes announced retirements. The same guide covers [reasoning continuity across turns](docs/MODEL_REFRESH_2027_01_01.md#reasoning-continuity), [Claude thinking block binding](docs/MODEL_REFRESH_2027_01_01.md#claude-thinking-block-binding) and the [Gemini `store=False` default](docs/MODEL_REFRESH_2027_01_01.md#gemini-request-storage). Use the Beta `zhivex_ai.model_profiles` namespace to [declare a base model or capabilities](docs/MODEL_REFRESH_2027_01_01.md#declared-model-profiles) for an Azure deployment or a new model ID. Its [catalog completion](docs/MODEL_REFRESH_2027_01_01.md#catalog-completion) fills in prices and limits, and `ModelPricing` accepts `per_minute`, `per_image` and `per_request`.

`vertex("<publisher>/<model>")` routes Claude, Meta Muse, OpenAI GPT, Grok and DeepSeek to their own endpoints (Beta). See [third-party Vertex models](docs/providers/vertex-partner-models.md).

`create_bedrock` applies per-family reasoning, structured output and realtime contracts and can use the OpenAI-compatible APIs (Experimental). See the [Bedrock guide](docs/providers/bedrock.md).

`decide` from `zhivex_ai.decisions` (Beta) classifies and scores input with one contract across OpenAI, Gemini, Vertex, Qwen, Ollama and vLLM. See the [decisions guide](docs/DECISIONS.md).

## December model refresh

Use `create_openai()("gpt-6.3-astra")` for GPT-6.3 Astra on OpenAI Responses. The [Python example](./examples/text/openai_text.py) uses low reasoning effort. Astra 6.3 accepts audio input and supports uploaded video with the native `video_read` tool. Existing 6.2 IDs keep their original routes. See [Astra 6.3 examples and compatibility](./docs/MODEL_REFRESH_2026_12_08.md#gpt-63-astra).

The catalog adds Gemini 4, GPT-6.2 and Qwen4-Max across 14 provider and model combinations. Choose the route for the operation you need. Gemini Live uses a realtime model, OpenAI tools use Responses, and Qwen native JSON schemas use Chat Completions. Catalog entries now expose optional token limits and cache-write pricing. See the [host and operation table, examples and limits](./docs/MODEL_REFRESH_2026_12_08.md).

## September model refresh

The catalog adds GPT-6 Astra (OpenAI and Azure deployment reference), Claude Fable 5.1 and restricted Mythos 5.1, Gemini 3.8 Flash (Gemini and Vertex), Qwen3.8-Max-0902, and Experimental DeepSeek V4 Flash Vision. New model IDs retain provider-specific validation and do not imply live release certification. See [verified sources and limitations](./docs/MODEL_REFRESH_2026_09.md).

## Product Boundary

| Layer | What belongs here | Adoption guidance |
| --- | --- | --- |
| Agent core | `Agent`, tools, streaming, handoffs, sessions, approvals, durable run state, replay | Default starting point |
| Foundation | Text, structured output, embeddings, grounding, normalized messages | Use directly or through agents |
| Providers and gateway | Portable adapters, native escape hatches, fallback routing | Choose only the providers your app needs |
| Stable orchestration | `zhivex_ai.workflows` core, stores, leases, migration, resume/fork/cancel | Adopt when the application needs durable coordination |
| Optional extensions | `zhivex_ai.evals`, `zhivex_ai.model_profiles`, `zhivex_ai.decisions`, `zhivex_ai.integrations`, named workflow-engine adapters | Beta; isolate behind app-owned boundaries |
| Incubating capabilities | `zhivex_ai.experimental`, including provider-native live experiments | Experimental; expect contract changes |

## Stability And Support

Zhivex AI SDK is now published as a beta package with a documented stable surface, explicit stability levels, and versioning rules for downstream integrators.

Production integrations should import supported APIs from `zhivex_ai`, prefer the documented stable surface and tier-1 providers, and isolate beta or experimental areas behind an application-owned service layer.

For agent applications, the stable slice includes `Agent`, `AgentRunResult`, `AgentStreamResult`, local `tool(...)` definitions and execution types, `handoff_to(...)`, sessions, durable Postgres state, Stable local InMemory/SQLite stores, replay, approval resume, and the workflow orchestration core under `zhivex_ai.workflows`. Named DBOS/Temporal/Prefect/Restate adapter factories, native subagent tools such as `create_subagent_tool(...)`, evaluation trials/experiments, A2A/AG-UI/Responses hosting, the general CLI/playground, packaged skills, trace artifacts, and safety-policy helpers remain beta.

### Stable application-owned catalogs

The [December 16 review](docs/MODEL_REFRESH_2026_12_16.md) covers 188 older entries. Use `entry.pricing.for_date()` when pricing is present to read the current rate. It returns `None` outside the reviewed windows. The gateway follows consecutive prices automatically, including the January 1 Flash increase. For Vertex, configure a location-specific catalog as shown in the [example](examples/integrations/model_catalog.py).

Use `ModelCatalog`, `ModelCatalogEntry`, `ModelPricing`, and `create_model_catalog` from `zhivex_ai` for reviewed application metadata. The schema and lookup contract are Stable; `default_model_catalog` remains a Beta snapshot. See [the runnable catalog example](./examples/integrations/model_catalog.py). Local agent persistence is also Stable within its [single-host and concurrency boundaries](./docs/agents/durable-state.md#local-storage-guarantees). The distribution remains Beta.

See [docs/SCOPE.md](./docs/SCOPE.md), [STABILITY.md](./STABILITY.md), [VERSIONING.md](./VERSIONING.md), [SUPPORT.md](./SUPPORT.md), and [CHANGELOG.md](./CHANGELOG.md) for the product boundary, public API expectations, support scope, and release communication.

## Start Here

Core path:

- Understand the product boundary and non-goals: [docs/SCOPE.md](./docs/SCOPE.md)
- Install and verify one portable agent: [docs/QUICKSTART.md](./docs/QUICKSTART.md)
- Configure a provider and run targeted smoke checks: [docs/PROVIDERS.md](./docs/PROVIDERS.md)
- Add tools, streaming, handoffs, sessions, and approvals: [docs/AGENTS.md](./docs/AGENTS.md)
- Apply production API patterns: [PRODUCTION_APIS.md](./PRODUCTION_APIS.md)
- Add gateway fallback: [docs/GATEWAY.md](./docs/GATEWAY.md)
- Operate safely: [docs/OBSERVABILITY.md](./docs/OBSERVABILITY.md), [docs/OPERATIONS.md](./docs/OPERATIONS.md), [SECURITY.md](./SECURITY.md), and [docs/TROUBLESHOOTING.md](./docs/TROUBLESHOOTING.md)

Optional extensions:

- Stable durable workflow orchestration: [docs/WORKFLOWS.md](./docs/WORKFLOWS.md)
- Beta evaluations and CI gates: [docs/EVALUATIONS.md](./docs/EVALUATIONS.md)
- Beta protocols and hosting: [docs/PROTOCOLS.md](./docs/PROTOCOLS.md)
- Beta CLI and local playground: [docs/CLI.md](./docs/CLI.md)
- Maturity and GA boundary: [docs/PARITY_MATRIX.md](./docs/PARITY_MATRIX.md)

Project setup:

- Contribution workflow: [CONTRIBUTING.md](./CONTRIBUTING.md)
- Local environment template: [.env.example](./.env.example)

## Core Capabilities

- `Agent`, `run_agent()`, and `stream_agent()` with typed dependencies and outputs
- Local tools, executable handoffs, sessions, memory, approval/resume, durable run state, and replay
- `generate_text()`, `stream_text()`, `generate_object()`, `stream_object()`, embeddings, and grounded text
- Portable provider factories plus explicit native escape hatches
- Gateway fallback, transport helpers, middleware, model catalog helpers, and observability hooks
- Production-style API and worker examples for durable agents, idempotency, gateway attempts, and release evidence

## Optional And Incubating Capabilities

- Stable durable workflow orchestration under `zhivex_ai.workflows`, with DAG validation, persisted checkpoints, explicit schema migration, execution leases, resume/fork/cancel, retries, and a generic callback adapter contract
- Beta named DBOS, Temporal, Prefect, and Restate callback-adapter factories; applications own and certify the actual engine integration
- Beta repeated evaluation trials under `zhivex_ai.evals`, with concurrency, confidence intervals, cost/latency metrics, JSON/JUnit artifacts, variants, and CI gates
- Beta A2A v1, AG-UI, and Responses-compatible hosting under `zhivex_ai.integrations`, plus packaged skills and a loopback-only CLI playground
- Beta provider-native hosted tools, provider-data payloads, remote MCP approvals, media clients, and lifecycle clients
- Stable realtime/live voice sessions plus `stream_live_agent()` under `zhivex_ai.live`, with durable approval suspension, idempotency, middleware, tool timeouts, and cancellation for voice-first agents
- Offline business reference apps that demonstrate repair/resume, human approval, fairness checks, trace replay, and app-owned storage

## Supported Providers

Provider factories now return a `ProviderBundle` with two explicit namespaces:

- `provider("model-id")` or `provider.portable.language_model("model-id")` for the strict portable contract
- `provider.native.language_model("model-id")` for provider-specific options, hosted tools, and escape hatches

Portable construction fails fast for providers that do not satisfy the portable contract. Those providers remain available through `provider.native`.

For production API work, the current ten-provider tier-1 story for the stable surface is OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex, Qwen, Kimi/Moonshot, DeepSeek, Meta Model API, and vLLM. Other providers remain available, but their supported feature set should be evaluated against the matrix below and the stability definitions in [STABILITY.md](./STABILITY.md).

Meta Model API is tier-1 only for the Stable `create_meta()` factory and Standard `muse-spark-1.2` portable text, streaming, structured output, callable tools, agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`. Portable retrieval injects bounded `PortableDocument` text into the request; it does not call Meta Files, hosted search, or raw Responses. Hosted-tool helpers, Files, raw Responses, hosted tools, and multimodal/native extras remain Beta. Tier-1 means contract-supported, not release-certified. See [docs/providers/meta.md](./docs/providers/meta.md).

This matrix combines runtime support metadata with validated, versioned certification evidence via `scripts/generate_support_matrix.py`.
Regenerate the README and SUPPORT blocks with `python3 scripts/generate_support_matrix.py --write-docs`.
It includes beta provider agent capability metadata alongside portable support and native extras, so the docs stay aligned with the runtime support model instead of drifting by hand.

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

### Tool Calling Notes

Tool support now follows the same rule everywhere:

- The portable layer accepts only the SDK-owned contract. It rejects `provider_options` and any provider-managed tool payloads.
- `N/A` in the portable table means model construction through `provider(...)` is disabled for that provider; native capability values belong to the separate `Native Extras` table.
- Provider-specific hosted tools, raw Responses settings, Gemini built-in tools, and similar knobs must go through `provider.native.*`.
- First-class hosted tool definitions are the preferred native path for OpenAI, Azure OpenAI, Gemini, Vertex, and Anthropic. Legacy raw `provider_options` payloads remain accepted where already supported for backward compatibility.
- A forced `tool_choice` (`"required"` or `ToolChoiceName(...)`) applies only to the first step of a multi-step run. Later steps and agent handoffs use the provider default. `"auto"` and `"none"` apply to every step. `resume_agent_run(...)` does not inherit `tool_choice`; omit it on resume unless the first resumed step should force a tool again.
- With `ToolExecutionOptions(parallel=True, stop_on_error=True)`, the first tool failure stops queued tools and cancels running siblings.
- Hosted tools now fail fast in the shared foundation layer when they target the wrong provider, request an unsupported hosted-tool class, or use hosted-only combinations such as unsupported `tool_choice="none"` / `ToolChoiceName(...)`.
- The `Agent Capabilities` table above is beta metadata. It documents the current hosted-tool and provider-managed approval story, but it is not a stable promise that every provider will keep identical semantics release to release.
- Tier-1 support means the provider participates in the stable surface story, production API examples, and contract-level support assertions in this repository.
- Tier-1 is primarily an offline contract/support classification. It does not certify that every provider, model, or operation was live-smoked for the current release SHA; live claims apply only to the exact configured smoke evidence recorded for that artifact and SHA.
- Anthropic is part of the tier-1 text-generation story in this SDK. Claude Opus 5, Fable 5, Sonnet 5, restricted-access Mythos 5, and Opus 4.8 are cataloged. Opus 5 uses adaptive thinking by default; `ReasoningConfig(effort="low" | "medium" | "high" | "xhigh" | "max")` selects effort, while `ReasoningConfig(effort="none")` disables thinking only through `high`. Manual thinking budgets and non-default sampling are rejected for Opus 5. Forced tool choice is supported with adaptive thinking; the `auto`/`none` restriction applies only to manual extended thinking on older models.
- Claude Opus 5, Fable 5, restricted-access Mythos 5, and Opus 4.8 accept mid-conversation `ModelMessage(role="system", ...)` sections on the Anthropic native path when they follow Anthropic's placement rules. Opus 5 does not support assistant prefill or server-side Web Fetch. Fast mode remains a native escape hatch through `provider_options={"speed": "fast"}` and the adapter adds its required beta header.
- `TokenUsage.input_tokens` and `output_tokens` are inclusive totals on every provider. `cached_input_tokens`, `cache_write_input_tokens` and `reasoning_tokens` report the cache and reasoning share when the provider supplies it; see [cost and budget guards](docs/PRODUCTION.md#cost-and-budget-guards).
- `finish_reason` uses one vocabulary across providers: a turn that calls a tool reports `"tool-calls"`, a model refusal reports `"refusal"`, and a safety filter or blocked prompt reports `"content-filter"`. `provider_finish_reason` keeps the raw provider value. Network failures raise `ProviderConnectionError` and undecodable responses raise `ProviderResponseError`; see [retry and backoff](docs/OPERATIONS.md#retry-and-backoff).
- Anthropic `stop_reason="refusal"` is normalized as `finish_reason="refusal"` while preserving `provider_finish_reason` and `stop_details`; collected partial streaming text is discarded after a refusal. Gateway routes treat `"refusal"` and `"content-filter"` results from every provider the same way and use `fallback_on_refusal=False` by default so a primary refusal is not re-sent to fallbacks unless the route explicitly opts in with `fallback_on_refusal=True`. Anthropic server-side fallback remains a beta raw `provider_options` escape hatch.
- Anthropic hosted-tool helpers now default to `web_search_20260318`, `web_fetch_20260318`, and GA `code_execution_20260521`. `anthropic_mcp_server()` keeps its compatibility default; opt into current MCP with `version="current"` when the target account/model supports it.
- OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex, Qwen, Kimi, DeepSeek, Meta Model API, and vLLM now participate in the tier-1 portable text-generation contract. Meta's Stable scope is Standard `muse-spark-1.2` text, streaming, structured output, callable tools, and agent tool loops with `tool_choice="auto"`; its native/hosted extensions remain Beta.
- vLLM is tier-1 for the SDK primitives backed by its OpenAI-compatible server. Embeddings, transcription, and realtime ASR depend on serving compatible model tasks in vLLM; vLLM custom endpoints such as tokenize, rerank, classify, and score are not SDK APIs yet.
- OpenAI catalog guidance tracks the GA GPT-5.6 family: `gpt-5.6-sol` (alias `gpt-5.6`) for flagship work, `gpt-5.6-terra` for balanced workloads, and `gpt-5.6-luna` for high-volume paths. Responses is the recommended route for reasoning and tools; `ReasoningConfig` supports efforts through `max`.
- Azure OpenAI hosted-tool helpers map OpenAI-style tool payloads for native model calls, and the Azure provider bundle mirrors the beta native lifecycle clients for vector-store/file-search administration, Responses, and Conversations through `/openai/v1`. The catalog tracks the GPT-5.6 family, `gpt-chat-latest`, and `gpt-realtime-2.1`; actual deployments remain region/quota dependent. The Beta `images()` client generates and edits images on a named deployment.
- Gemini and Vertex are portable for the core contract. Both support `gemini-4-carbon` for text; `gemini-3.6-flash` and `gemini-3.5-flash-lite` retain exact offline-contract evidence and reject unsupported custom sampling and prefilled assistant turns before dispatch. Gemini Developer API guidance also tracks GA Interactions-only `gemini-omni-1.2-flash`, Transcribe, and `gemini-3.1-flash-lite-image`; Vertex supports Omni 1.2 through native Interactions and retains the older Preview ID; see the [Vertex guide](docs/providers/vertex.md). Gemini built-in tools remain native-only entrypoints.
- Gemini function-calling preserves Google `functionCall.id` / `functionResponse.id` for Gemini 3 tool loops, while continuing to preserve `thoughtSignature` for reasoning-aware tool handoffs.
- Gateway routing emits exactly one terminal `on_attempt` payload for each executed retry or skipped target. Terminal events carry deterministic `attemptId`, `phase="finished"`, `terminal=True`, typed `errorType`, measured `latencyMs`, retry/target indexes, and a machine-readable `reason` for policy skips or refusals; observer failures do not change provider outcomes. A configured `model_catalog` actively ranks fallbacks from typed recommendations and supplies capability, availability, and cost evidence through `result.route_decision.target_evidence`; cataloged models never use `pro`/`flash`/`lite` name heuristics. Cost ceilings and required capabilities fail closed when their catalog evidence is missing. Uncataloged routes retain the legacy scoring path, and unknown-price targets remain eligible when no ceiling is configured. Use `GatewayConfig(fail_on_missing_adapter=True)` for production routes where a missing provider adapter should fail fast instead of falling through to a fallback. See [docs/GATEWAY.md](./docs/GATEWAY.md) for behavior and migration guidance.
- Bedrock, OpenRouter, and Ollama remain available, but only through `provider.native` until they satisfy the portable contract end to end. OpenRouter media and Ollama audio are described in the [media guide](./docs/providers/media.md#openrouter-media-experimental). Bedrock Converse has no `none` tool choice, so `tool_choice="none"` omits the tools and sends earlier tool calls and results as text.
- Qwen catalog guidance now starts with GA `qwen3.8-max` for pay-as-you-go Singapore. Text, streaming, image understanding, function tools, all seven portable reasoning efforts, and the five announced built-ins use the current `/compatible-mode/v1/responses` route. Mixed vision input follows Qwen's current Responses `input_text` / `input_image` content contract; the legacy `/api/v2/apps/protocols/compatible-mode/v1` route is not used.
- `qwen3.8-max` transparently selects Chat Completions for native JSON Schema output, `FilePart` image/video inputs, or `ReasoningConfig.budget_tokens`, because those operations are not part of Qwen Responses. Structured output disables thinking, video uses `video_url`, and Chat reasoning state is preserved as Qwen `provider-data` for replay. Qwen hosted helpers cover `web_search`, `web_extractor`, `code_interpreter`, `web_search_image`, and `image_search`; Web Extractor still requires Web Search. Alibaba redirects the deprecated `qwen3.8-max-preview` ID to `qwen3.8-max`.
- Qwen native support also includes raw `provider.responses()`, Files, Batch, Qwen Audio speech and transcription, Qwen-Image, and Wan video. File Search is exposed as a hosted Responses tool with `vector_store_ids`, not as a lifecycle client. Explicit reasoning-enabled requests must leave forced tool choice on `auto`; when no reasoning mode is selected, the `qwen3.8-max` adapter disables its default thinking only as needed to honor portable forced tool choice. Batch model availability is regional: Singapore currently documents the stable `qwen-max`, `qwen-plus`, `qwen-flash`, and `qwen-turbo` aliases.
- Kimi/Moonshot uses the official Chat Completions route for portable text generation, streaming, structured output, and callable tools. `create_kimi()` reads `MOONSHOT_API_KEY` first, then `KIMI_API_KEY`, and defaults to `https://api.moonshot.ai/v1`.
- Kimi native support includes K3.1 Pro, Highspeed and K3 (`kimi-k3`) with always-on reasoning, `reasoning_effort` values `low`/`high`/`max`, native vision, callable tools and strict structured output. K2.6/K2.5 retain their separate `thinking` contract. Moonshot Files, Batch, token estimation and the beta `provider.formulas()` client remain available; embeddings, speech, and transcription are not claimed.
- DeepSeek uses its official Chat Completions API for portable text generation, streaming, JSON structured output, callable tools, and V4 thinking. `create_deepseek()` reads `DEEPSEEK_API_KEY`, optionally `DEEPSEEK_BASE_URL`, and otherwise targets `https://api.deepseek.com`. `api_mode="responses"` selects the Beta Responses route with native JSON Schema output, and `deepseek_tools()` exposes Search, Fetch, OCR, ASR and TTS; see the [media guide](./docs/providers/media.md#deepseek-responses-and-tools-beta).
- The current DeepSeek catalog entries are `deepseek-flash` and `deepseek-v4-pro`. The adapter rejects retired `deepseek-chat` / `deepseek-reasoner` IDs, preserves `reasoning_content` across tool loops, maps portable reasoning effort, and fails fast on combinations that DeepSeek thinking does not accept. Flash accepts images. Its Beta native web search and URL reading tools preserve server calls and citations.
- Ollama defaults to `base_url="http://localhost:11434/v1"` and `api_key="ollama"` for local compatibility setups. Use `provider.native.*` for Ollama examples and set `OLLAMA_API_KEY` for direct cloud access at `https://ollama.com/v1`. Pass `api_key` for any other gateway that requires auth.

## Installation

```bash
pip install zhivex-ai-sdk
```

To install the exact [0.31.0 release](https://pypi.org/project/zhivex-ai-sdk/0.31.0/),
run `python -m pip install "zhivex-ai-sdk==0.31.0"`.

Optional extras:

```bash
pip install "zhivex-ai-sdk[postgres]"
pip install "zhivex-ai-sdk[mcp]"
pip install "zhivex-ai-sdk[api]"
pip install "zhivex-ai-sdk[a2a]"
pip install "zhivex-ai-sdk[ag-ui]"
pip install "zhivex-ai-sdk[otel]"
pip install "zhivex-ai-sdk[docx]"
```

The beta skill-package layer also exposes a CLI:

```bash
zhivex-skills validate path/to/skill
zhivex-skills install path/to/skill
# Remote packages contain executable Python and require explicit trust:
zhivex-skills install writer@1.0.0 --registry-url https://skills.example.com/index.json --trust-remote-code
```

The beta general CLI runs, evaluates, serves, and opens a local playground for a trusted `module:attribute` agent:

```bash
zhivex run my_app.agents:support_agent --prompt "Draft a reply"
zhivex eval my_app.agents:support_agent --dataset evals/support.json \
  --repetitions 5 --max-concurrency 4 \
  --output-json artifacts/eval.json --output-junit artifacts/eval.xml
zhivex playground my_app.agents:support_agent
```

## Foundation APIs

### Text generation

```python
import asyncio

from zhivex_ai import create_openai, generate_text


async def main() -> None:
    openai = create_openai()

    result = await generate_text(
        model=openai("gpt-5.6-terra"),
        system="Be concise and technical.",
        prompt="What is a provider adapter?",
    )

    print(result.text)


asyncio.run(main())
```

### Structured output

```python
import asyncio

from pydantic import BaseModel

from zhivex_ai import create_openai, generate_object


class Recipe(BaseModel):
    title: str
    difficulty: str


async def main() -> None:
    openai = create_openai()

    result = await generate_object(
        model=openai("gpt-5.6-terra"),
        prompt="Return a compact JSON recipe summary.",
        schema=Recipe,
    )

    print(result.object.model_dump())


asyncio.run(main())
```

`mode="auto"` uses native structured output when the model supports it. Otherwise, or with `mode="prompted"`, the SDK adds the JSON Schema to the prompt. Invalid JSON raises `ParseError`, and JSON that does not match the schema raises `ValidationError`. A response wrapped in a Markdown code fence is accepted.

`schema` also accepts a dict JSON Schema, for structured output and for tool inputs. The SDK checks `type`, `enum`, `const`, `properties`, `required`, `additionalProperties`, `items`, `prefixItems`, length, size and numeric bounds, `allOf`, `anyOf`, `oneOf` (at least one match) and local `$ref` pointers. Other keywords, such as `pattern` and `format`, are not checked, and `null` is accepted for optional properties. Use a Pydantic model when you need stricter validation.

### Streaming

```python
import asyncio

from zhivex_ai import create_openai, stream_text


async def main() -> None:
    openai = create_openai()
    result = stream_text(
        model=openai("gpt-5.6-terra"),
        prompt="Reply in two short sentences.",
    )

    async for chunk in result.text_stream():
        print(chunk, end="")

    final = await result.collect()
    print("\n", final.finish_reason)


asyncio.run(main())
```

`text_stream()` raises the same error as `collect()` when generation fails. A provider stream that closes before its terminal event fails with `ParseError`, and tools requested in that step do not run. `event_stream()` still delivers failures as a `StreamErrorEvent`.

### Structured output streaming

```python
import asyncio

from pydantic import BaseModel

from zhivex_ai import create_openai, stream_object


class Recipe(BaseModel):
    title: str
    servings: int


async def main() -> None:
    openai = create_openai()
    result = stream_object(
        model=openai("gpt-5.6-terra"),
        prompt="Return a compact JSON recipe.",
        schema=Recipe,
    )

    async for partial in result.partial_object_stream():
        print(partial)

    final = await result.collect()
    print(final.object.model_dump())


asyncio.run(main())
```

### Grounded text

```python
import asyncio

from zhivex_ai import create_openai, generate_grounded_text


async def main() -> None:
    openai = create_openai()

    result = await generate_grounded_text(
        model=openai.grounded_language_model("gpt-5.6-terra"),
        prompt="Find one recent fact about AI infrastructure.",
    )

    print(result.text)
    for source in result.sources:
        print(source.title, source.url)


asyncio.run(main())
```

Anthropic grounding is also available on the portable tier:

```python
import asyncio

from zhivex_ai import create_anthropic, generate_grounded_text


async def main() -> None:
    anthropic = create_anthropic()

    result = await generate_grounded_text(
        model=anthropic.grounded_language_model("claude-sonnet-5"),
        prompt="Find one recent fact about AI infrastructure.",
    )

    print(result.text)
    for source in result.sources:
        print(source.title, source.url)


asyncio.run(main())
```

Gemini and Vertex grounding are also explicit and opt-in:

```python
import asyncio

from zhivex_ai import create_gemini, generate_grounded_text


async def main() -> None:
    gemini = create_gemini()

    result = await generate_grounded_text(
        model=gemini.grounded_language_model("gemini-3.8-flash"),
        prompt="Find one recent fact about AI infrastructure.",
    )

    print(result.text)
    for source in result.sources:
        print(source.title, source.url)


asyncio.run(main())
```

### Files and multimodal input

`FilePart` is no longer PDF-only. Gemini accepts inline or uploaded files for documents, audio, images, and video. Vertex accepts inline files plus URI-based file references such as `gs://...`.

Inline document input:

```python
import asyncio

from zhivex_ai import FilePart, ModelMessage, TextPart, create_openai, generate_text


async def main() -> None:
    openai = create_openai()
    result = await generate_text(
        model=openai("gpt-5.6-terra"),
        messages=[
            ModelMessage(
                role="user",
                parts=[
                    FilePart(
                        data="JVBERi0xLjQK",
                        media_type="application/pdf",
                        filename="statement.pdf",
                    ),
                    TextPart(text="Summarize this PDF in three bullets."),
                ],
            )
        ],
    )

    print(result.text)


asyncio.run(main())
```

Reusing a previously uploaded Anthropic file through the native file flow:

```python
import asyncio

from zhivex_ai import FilePart, ModelMessage, create_anthropic, generate_text


async def main() -> None:
    anthropic = create_anthropic()
    result = await generate_text(
        model=anthropic.native.language_model("claude-sonnet-5"),
        messages=[
            ModelMessage(
                role="user",
                parts=[FilePart(file_id="file_123"), FilePart(file_id="file_456")],
            )
        ],
    )

    print(result.text)


asyncio.run(main())
```

Using the Gemini Files API first, then passing the returned reference:

```python
import asyncio

from zhivex_ai import FilePart, ModelMessage, TextPart, create_gemini, generate_text


async def main() -> None:
    gemini = create_gemini()
    uploaded = await gemini.files().upload(
        data=b"%PDF-1.4...",
        filename="statement.pdf",
    )

    result = await generate_text(
        model=gemini("gemini-3.8-flash"),
        messages=[
            ModelMessage(
                role="user",
                parts=[
                    FilePart(file_uri=uploaded.file_uri),
                    TextPart(text="Extract the key numbers from this statement."),
                ],
            )
        ],
    )

    print(result.text)


asyncio.run(main())
```

Embedding multimodal Gemini content:

```python
import asyncio

from zhivex_ai import FilePart, TextPart, create_gemini, embed_content


async def main() -> None:
    gemini = create_gemini()
    result = await embed_content(
        model=gemini.native.embedding_model("gemini-embedding-2"),
        value=[
            TextPart(text="Find visually similar documents."),
            FilePart(data="JVBERi0xLjQK", media_type="application/pdf", filename="brief.pdf"),
        ],
    )

    print(len(result.embedding or []))


asyncio.run(main())
```

Counting tokens before sending a request:

```python
import asyncio

from zhivex_ai import create_gemini


async def main() -> None:
    gemini = create_gemini()
    counts = await gemini.tokens().count(
        model_id="gemini-3.8-flash",
        prompt="Summarize this in one line.",
    )

    print(counts.total_tokens)


asyncio.run(main())
```

Using Gemini explicit context caching:

```python
import asyncio

from zhivex_ai import create_gemini, generate_text


async def main() -> None:
    gemini = create_gemini()
    cache = await gemini.caches().create(
        {
            "model": "models/gemini-3.8-flash",
            "displayName": "Product docs",
            "contents": [{"role": "user", "parts": [{"text": "Long reusable context..."}]}],
            "ttl": "3600s",
        }
    )
    result = await generate_text(
        model=gemini.native.language_model("gemini-3.8-flash"),
        prompt="Summarize the cached docs in three bullets.",
        provider_options={"cached_content": cache.name},
    )

    print(result.text)


asyncio.run(main())
```

Managing Gemini File Search stores:

```python
import asyncio

from zhivex_ai import create_gemini


async def main() -> None:
    gemini = create_gemini()
    store = await gemini.file_search_stores().create(display_name="Docs")
    operation = await gemini.file_search_stores().upload(
        file_search_store_name=store.name,
        data=b"%PDF-1.4...",
        filename="manual.pdf",
        media_type="application/pdf",
    )

    await gemini.file_search_stores().wait_operation(operation.name)


asyncio.run(main())
```

Managing OpenAI Vector Stores / File Search stores:

```python
import asyncio

from zhivex_ai import create_openai


async def main() -> None:
    openai = create_openai()
    store = await openai.file_search_stores().create(display_name="Docs")
    operation = await openai.file_search_stores().upload(
        file_search_store_name=store.name,
        data=b"%PDF-1.4...",
        filename="manual.pdf",
        media_type="application/pdf",
        custom_metadata=[{"key": "lang", "value": "en"}],
    )

    await openai.file_search_stores().wait_operation(operation.name)


asyncio.run(main())
```

Using OpenAI uploads and images:

```python
import asyncio

from zhivex_ai import create_openai


async def main() -> None:
    openai = create_openai()
    file = await openai.uploads().upload_bytes(
        data=b'{"messages":[{"role":"user","content":"hello"}]}\n',
        filename="batch.jsonl",
        mime_type="application/jsonl",
        purpose="batch",
    )
    image = await openai.images().generate(prompt="A paper sketch of a transit map", model="gpt-image-2")

    print(file.id)
    print(image.images[0].b64_json is not None)


asyncio.run(main())
```

Passing inline audio to Gemini text generation:

```python
import asyncio

from zhivex_ai import FilePart, ModelMessage, TextPart, create_gemini, generate_text


async def main() -> None:
    gemini = create_gemini()
    result = await generate_text(
        model=gemini("gemini-3.8-flash"),
        messages=[
            ModelMessage(
                role="user",
                parts=[
                    FilePart(
                        data="SUQzBAAAAAAA...",
                        media_type="audio/mpeg",
                        filename="call.mp3",
                    ),
                    TextPart(text="Summarize the call in five bullets."),
                ],
            )
        ],
    )

    print(result.text)


asyncio.run(main())
```

Passing a Vertex-hosted file reference:

```python
import asyncio

from zhivex_ai import FilePart, ModelMessage, TextPart, create_vertex, generate_text


async def main() -> None:
    vertex = create_vertex()
    result = await generate_text(
        model=vertex("gemini-3.8-flash"),
        messages=[
            ModelMessage(
                role="user",
                parts=[
                    FilePart(file_uri="gs://my-bucket/meeting.mp4", media_type="video/mp4"),
                    TextPart(text="Extract the main decisions from this meeting."),
                ],
            )
        ],
    )

    print(result.text)


asyncio.run(main())
```

Using Google native media and long-running clients:

```python
import asyncio

from zhivex_ai import create_gemini


async def main() -> None:
    gemini = create_gemini()

    image = await gemini.images().generate(
        model="gemini-nano-banana-3",
        prompt="A clean product diagram of a solar microgrid.",
    )
    operation = await gemini.native.interactions().create({
        "model": "gemini-omni-1.2-flash",
        "input": "A slow cinematic flyover of a solar microgrid at sunrise.",
    })
    music = await gemini.media().generate_music(
        model="lyria-3-pro-preview",
        prompt="A 30-second optimistic ambient technology track.",
    )

    print(image.images[0].b64_json is not None)
    print(operation)
    print(music.media[0].media_type)


asyncio.run(main())
```

### Audio

```python
import asyncio
from pathlib import Path

from zhivex_ai import AudioInput, create_openai, transcribe_audio


async def main() -> None:
    openai = create_openai()
    audio = AudioInput(
        data=Path("sample.wav").read_bytes(),
        media_type="audio/wav",
        filename="sample.wav",
    )

    result = await transcribe_audio(
        model=openai.transcription_model("gpt-transcribe"),
        audio=audio,
    )

    print(result.text)


asyncio.run(main())
```

```python
import asyncio
import wave
from pathlib import Path

from zhivex_ai import create_gemini, generate_speech


def save_wave(path: Path, pcm: bytes, *, channels: int = 1, rate: int = 24_000, sample_width: int = 2) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(rate)
        wav_file.writeframes(pcm)


async def main() -> None:
    gemini = create_gemini()
    result = await generate_speech(
        model=gemini.speech_model("gemini-2.5-flash-preview-tts"),
        input="Zhivex AI SDK makes provider switching easier.",
        voice="Kore",
    )
    save_wave(Path("speech.wav"), result.audio)


asyncio.run(main())
```

OpenAI retires its `/audio/speech` models on 2027-01-06. Use `create_openai().speech_model("gpt-realtime-2.1-mini")` with `zhivex-ai-sdk[realtime]`; it returns WAV audio. The [media guide](docs/providers/media.md) covers migration, transcription and custom voices, plus [Gemini live video, Omni video and Lyria editing](docs/providers/media.md#gemini-and-vertex-media-beta).

### Agent runtime

```python
import asyncio
from pydantic import BaseModel, ConfigDict

from zhivex_ai import (
    Agent,
    create_openai,
    handoff_to,
    run_agent,
    tool,
)


class DelegateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str


async def main() -> None:
    openai = create_openai()
    researcher = Agent(
        name="researcher",
        instructions="Answer delegated research questions directly.",
        model=openai("gpt-5.6-terra"),
    )
    triage = Agent(
        name="triage",
        instructions="Delegate research work to the researcher agent.",
        model=openai("gpt-5.6-terra"),
        tools={
            "delegate": tool(
                name="delegate",
                schema=DelegateInput,
                execute=lambda input: handoff_to("researcher", input=input.task),
            )
        },
        subagents={"researcher": researcher},
    )

    result = await run_agent(agent=triage, prompt="Research the Apollo migration status.")

    print(result.text)
    print(result.orchestration_path)


asyncio.run(main())
```

Typed agent applications can keep request-scoped services out of prompts and durable state while validating the terminal result:

```python
from dataclasses import dataclass
from pydantic import BaseModel

from zhivex_ai import Agent, AgentContext, create_openai, run_agent


@dataclass
class Deps:
    tenant_id: str


class Decision(BaseModel):
    approved: bool
    reason: str


def instructions(context: AgentContext[Deps]) -> str:
    tenant = context.deps.tenant_id if context.deps else "unknown"
    return f"Evaluate the request for tenant {tenant}. Return a concise decision."


openai = create_openai()
agent: Agent[Deps, Decision] = Agent(
    name="reviewer",
    model=openai("gpt-5.6-terra"),
    instructions=instructions,
    output_type=Decision,
)

result = await run_agent(agent=agent, prompt="Review application A-42.", deps=Deps("bank-ar"))
print(result.output.approved if result.output else None)
print(result.text)  # Raw text remains available for compatibility.
```

`output_mode="auto"` uses native structured output when the active model supports it and a schema-guided prompted fallback otherwise. `stream_agent(...).collect()` returns the same typed result. The root agent's `output_type` governs the final response after direct handoffs.

If you want Gemini research with provider-native web search in an agent run, put the agent on a native Gemini model first:

```python
from zhivex_ai import create_gemini

gemini = create_gemini()
triage.model = gemini.native.language_model("gemini-3.5-flash")
result = await run_agent(
    agent=triage,
    prompt="Research the Apollo migration status.",
    provider_options={"google_search": True},
)
```

Built-in Gemini tools can also be configured directly:

```python
result = await generate_text(
    model=gemini.native.language_model("gemini-3.5-flash"),
    prompt="Research this page and show your work.",
    provider_options={
        "google_search": {"excludeDomains": ["example.com"]},
        "url_context": {},
        "code_execution": True,
    },
)
```

Hosted tools can now live directly inside `tools={...}` on native models, alongside callable local tools:

```python
import asyncio

from pydantic import BaseModel, ConfigDict

from zhivex_ai import create_openai, generate_text, openai_web_search_tool, tool


class WeatherInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str


async def main() -> None:
    openai = create_openai()

    result = await generate_text(
        model=openai.native.language_model("gpt-5.6-terra"),
        prompt="Compare today's weather in Buenos Aires with what is happening in the news.",
        tools={
            "weather": tool(
                name="weather",
                schema=WeatherInput,
                execute=lambda input: {"city": input.city, "forecast": "18C and cloudy"},
            ),
            "search": openai_web_search_tool(search_context_size="high"),
        },
    )

    print(result.text)


asyncio.run(main())
```

OpenAI Programmatic Tool Calling is available as a beta native path for bounded, read-only tool workflows. Eligible functions declare `allowed_callers=["programmatic"]` and an optional `output_schema`; the SDK preserves `program`, nested `caller`, function results, and `program_output` items across multi-step and `store=False` replay:

```python
from pydantic import BaseModel, ConfigDict

from zhivex_ai import create_openai, generate_text, openai_programmatic_tool_calling_tool, tool


class WeatherInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str


class WeatherOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    temperature_c: float


openai = create_openai()
result = await generate_text(
    model=openai.native.language_model("gpt-5.6-sol"),
    prompt="Reduce the weather records to one compact result.",
    tools={
        "programmatic": openai_programmatic_tool_calling_tool(),
        "weather": tool(
            name="weather",
            schema=WeatherInput,
            output_schema=WeatherOutput,
            allowed_callers=["programmatic"],
            execute=lambda input: {"temperature_c": 21},
        ),
    },
    max_steps=4,
)
```

Remote MCP approval responses also round-trip through assistant messages with a `provider-data` part:

```python
from zhivex_ai import assistant, openai_mcp_approval_response, user

messages = [
    assistant([openai_mcp_approval_response(approval_request_id="apr_123", approve=True)]),
    user("Continue with the approved MCP call."),
]
```

OpenAI and Azure OpenAI also expose beta typed provider-data payloads and parse helpers:

```python
from zhivex_ai import (
    OpenAIMcpApprovalRequest,
    parse_openai_provider_data_part,
    provider_data_part,
)

part = provider_data_part(
    "openai",
    OpenAIMcpApprovalRequest(
        id="apr_123",
        arguments='{"query":"apollo"}',
        name="docs_search",
        server_label="Docs",
    ),
)

parsed = parse_openai_provider_data_part(part)
assert parsed is not None
assert parsed.type == "mcp_approval_request"
```

You can also continue OpenAI Responses API workflows without manually threading raw IDs:

```python
from zhivex_ai import (
    get_openai_response_id,
    openai_response_options,
)

first = await generate_text(
    model=openai.native.language_model("gpt-5.6-terra"),
    prompt="Start a multi-turn responses workflow.",
)

follow_up = openai_response_options(previous_response=first)
assert get_openai_response_id(first) is not None
```

The UI helpers now preserve provider-managed control traffic as `provider-data` chunks and agent approval requests as `tool-approval` chunks, so `to_ui_message_stream(...)` can surface MCP approval requests, response references, pending local approvals, and other typed events to frontend consumers.

When these approval requests appear inside `run_agent(...)` or `stream_agent(...)`, the runtime reuses `approval_policy` to emit `AgentToolApprovalEvent` events, append the provider-specific approval response, and continue the loop. This provider-managed approval path is currently beta and limited to OpenAI and Azure OpenAI; other providers may expose hosted-tool metadata in the support matrix before they share this same approval/runtime integration.

See [examples/text/native_hosted_tools.py](./examples/text/native_hosted_tools.py) for a compact mixed local + hosted tool example, and [examples/agents/provider_managed_approvals.py](./examples/agents/provider_managed_approvals.py) for the matching OpenAI/Azure remote MCP approval flow with `stream_agent(...)`.

### Gateway fallback routing

```python
import asyncio

from zhivex_ai import (
    GatewayConfig,
    GatewayMessage,
    GatewayModelTarget,
    create_anthropic,
    create_gateway,
    create_openai,
    default_model_catalog,
)


async def main() -> None:
    gateway = create_gateway(
        GatewayConfig(
            adapters={
                "openai": create_openai(),
                "anthropic": create_anthropic(),
            },
            model_catalog=default_model_catalog,
            # Illustrative application-owned rates; validate them for your account and effective date.
            model_costs_per_1k_tokens={
                "openai": {"gpt-5.6-terra": 0.02},
                "anthropic": {"claude-sonnet-5": 0.01},
            },
        )
    )

    result = await gateway.generate(
        messages=[GatewayMessage(role="user", content="Say hello in one sentence.")],
        primary=GatewayModelTarget(provider="openai", model_id="gpt-5.6-terra"),
        fallbacks=[GatewayModelTarget(provider="anthropic", model_id="claude-sonnet-5")],
        max_cost_per_1k_tokens=0.02,
    )

    print(result.text)
    print(result.provider_used, result.model_used)


asyncio.run(main())
```

## Provider Factories

The core package exposes portable and Tier-1 factories from `zhivex_ai`:

- `create_openai()`
- `create_azure_openai()`
- `create_anthropic()`
- `create_gemini()`
- `create_vertex()`
- `create_vllm()`
- `create_qwen()`
- `create_kimi()`
- `create_meta()`
- `create_deepseek()`

Native-only or compatibility providers are explicit Experimental imports:

- `from zhivex_ai.experimental import create_bedrock`
- `from zhivex_ai.experimental import create_openrouter`
- `from zhivex_ai.experimental import create_ollama`

Every factory now returns a `ProviderBundle`.

Portable usage:

- `provider("model-id")`
- `provider.language_model("model-id")`
- `provider.embedding_model(...)`
- `provider.transcription_model(...)`
- `provider.speech_model(...)`
- `provider.grounded_language_model(...)`

Native usage:

- `provider.native.language_model("model-id")`
- `provider.native.embedding_model(...)`
- `provider.native.transcription_model(...)`
- `provider.native.speech_model(...)`
- `provider.native.grounded_language_model(...)`
- `provider.native.realtime_model(...)`

Portable model construction fails fast when the provider does not hold the portable badge. That is intentional: the default path is the portability promise, and `provider.native` is the explicit escape hatch.

OpenAI-compatible providers such as OpenRouter, Qwen, Ollama, and vLLM reuse normalized adapter paths internally. Qwen and vLLM participate in the tier-1 portable story; Ollama and OpenRouter remain outside the tier-1 portable contract. Kimi/Moonshot and DeepSeek use dedicated Chat Completions adapters so their reasoning, tool replay, streaming, and error semantics remain faithful to their official APIs.

Meta uses a dedicated Model API adapter rather than the generic OpenAI-compatible helper. `create_meta()` with Standard `muse-spark-1.2` is Stable and tier-1 for portable text, streaming, structured output, callable tools, agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`; `tool_choice` is `auto` only. Portable retrieval is SDK-owned prompt context, not Meta Files or hosted search. Responses routing for hosted tools, file inputs, native `previous_response_id` continuation, and other native extras remains Beta.

Azure OpenAI supports API key authentication and Microsoft Entra ID authentication through the versionless `/openai/v1` route. API key usage reads `AZURE_OPENAI_API_KEY` plus `AZURE_OPENAI_ENDPOINT`; Entra ID usage passes a token or token provider explicitly and is mutually exclusive with API keys.

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from zhivex_ai import create_azure_openai

token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://ai.azure.com/.default",
)

provider = create_azure_openai(
    endpoint="https://YOUR-RESOURCE-NAME.openai.azure.com",
    entra_token_provider=token_provider,
)
```

The SDK does not depend on `azure-identity`; install it in your application if you want to use `DefaultAzureCredential`. Requests use the versionless `/openai/v1` API; the `api_version` argument is deprecated and can be removed.

Qwen/Alibaba Cloud Model Studio native usage:

```python
import asyncio

from zhivex_ai import ReasoningConfig, create_qwen, generate_text, qwen_web_search_tool


async def main() -> None:
    provider = create_qwen(region="intl")  # qwen3.8-max GA pay-as-you-go
    result = await generate_text(
        model=provider.native.language_model("qwen3.8-max"),
        prompt="Summarize the latest Qwen hosted tool surface.",
        tools={"search": qwen_web_search_tool()},
        reasoning=ReasoningConfig(effort="medium"),
    )
    print(result.text)


asyncio.run(main())
```

`create_qwen()` reads `QWEN_API_KEY` or the official `DASHSCOPE_API_KEY`. By default it targets Alibaba Cloud Model Studio's Singapore-compatible endpoint with `region="intl"` and uses the current `/compatible-mode/v1/responses` path; use `region="us"` for US Virginia or `region="cn"` for China Beijing. Existing DashScope domains remain supported, while a workspace-specific domain can be supplied with `base_url=...`; reserve `responses_base_url=...` for a gateway whose Responses root differs. GA `qwen3.8-max` uses Responses for text, streaming, images, reasoning, functions, and hosted tools. The adapter selects `/chat/completions` only for native JSON Schema output, `FilePart(url=..., media_type="video/mp4")` input, or a reasoning token budget; structured output is always sent with thinking disabled. Use `qwen3.8-max` for new requests. Alibaba redirects the old preview ID. Web Extractor must be registered together with Web Search, and explicit thinking cannot be combined with forced required/named tool choice. Singapore Batch currently supports the stable `qwen-max`, `qwen-plus`, `qwen-flash`, and `qwen-turbo` aliases, so check regional model availability before submitting a batch.

Qwen Audio 3.x and 4, Qwen-Image and Wan video are available through the native audio, realtime, `images()` and `videos()` APIs. See the [media guide](./docs/providers/media.md#qwen-media-beta).

Qwen3.8 LiveTranslate has a Beta native WebSocket integration through
`provider.native.realtime_model("qwen3.8-livetranslate-flash-realtime")`:
bilingual text/audio streaming, terminology, speaker/voice metadata, JPEG context,
and graceful session finalization. See [configuration, examples and validation](./docs/providers/qwen-live-translate.md).

Qwen3.8 Omni Flash is available through `provider.native.language_model("qwen3.8-omni-flash")`.
It accepts mixed text, `ImagePart`, and `FilePart` audio/video inputs and returns text.
Media uses Responses (`input_audio.audio_url`, `input_video.video_url`), including streaming;
`ReasoningConfig(budget_tokens=...)` selects Chat Completions. Hosted web search
on that route uses `search_strategy="agent"` and streaming internally, including
when called through `generate_text`; configured Responses search tools
require effort-based reasoning. Use URL or base64
`FilePart.data` with an explicit MIME type. Media belongs only in user messages.
For spatial audio, set `FilePart.provider_metadata={"qwen": {"use_multichannel": True}}`.
Use `ReasoningConfig(effort="none")` to disable default thinking. Callable tools and
`qwen_web_search_tool()` are supported; other hosted tools, speech output, and realtime
are outside this model's contract. `generate_object(mode="auto")` uses prompted JSON;
`mode="native"` is unsupported because no native JSON Schema guarantee is documented.
Omni's native multimodal extension remains Beta; model metadata and local smoke results
are distinct from exact-wheel release certification. See the
[official model guide](https://www.alibabacloud.com/help/en/model-studio/qwen-omni).

```python
from zhivex_ai import FilePart, ModelMessage, ReasoningConfig, TextPart, create_qwen, generate_text

provider = create_qwen(region="intl")
result = await generate_text(
    model=provider.native.language_model("qwen3.8-omni-flash"),
    messages=[ModelMessage(role="user", parts=[
        TextPart(text="Summarize this recording."),
        FilePart(url=audio_url, media_type="audio/wav"),
    ])],
    reasoning=ReasoningConfig(effort="low"),
)
```

See `examples/text/qwen_native.py` for a fuller provider-specific example covering Qwen3.8 text/reasoning, JSON Schema output, optional video, hosted web search, embeddings, optional Qwen Audio transcription, and optional Qwen Audio speech.

Meta Model API usage:

```python
import asyncio

from zhivex_ai import create_meta, generate_text, meta_web_search_tool


async def main() -> None:
    meta = create_meta()  # MODEL_API_KEY
    result = await generate_text(
        model=meta.native.language_model("muse-spark-1.2"),
        prompt="Summarize the latest relevant public information.",
        tools={"web_search": meta_web_search_tool()},
    )
    print(result.text)


asyncio.run(main())
```

Use `meta("muse-spark-1.2")` for the portable text/tool/structured-output path and `PortableRetrievalConfig` when the application already owns the retrieved document text. That retrieval path only adds bounded context to the portable request. Hosted `web_search` and `tool_search`, raw Responses continuation, and Files are Beta native features. Meta retired the Contributor API route on December 16, 2026. Muse Glimmer and Llama 4 are open-weight/host routes rather than direct Meta Model API IDs; their exact structured-output and tool behavior depends on the runtime. See [docs/providers/meta.md](./docs/providers/meta.md) and [meta_text.py](./examples/text/meta_text.py). Muse image, video and voice models and SAM segmentation are covered in the [media guide](./docs/providers/media.md#meta-media-beta).

vLLM usage targets its OpenAI-compatible server:

```python
import asyncio

from zhivex_ai import create_vllm, generate_text


async def main() -> None:
    provider = create_vllm(base_url="http://localhost:8000/v1")
    result = await generate_text(
        model=provider("NousResearch/Meta-Llama-3-8B-Instruct"),
        prompt="Explain vLLM in one sentence.",
    )
    print(result.text)


asyncio.run(main())
```

`create_vllm()` reads `VLLM_API_KEY` and `VLLM_BASE_URL`; local development can omit the API key and use the default compatibility token `vllm`. The tier-1 guarantee covers the SDK primitives vLLM exposes through OpenAI-compatible routes: text generation, streaming, structured output/tools, embeddings, transcription, and realtime ASR. Realtime ASR takes mono 16 kHz PCM16 audio; see the [January 1 refresh](docs/MODEL_REFRESH_2027_01_01.md#adapter-corrections). Model-specific tasks still matter: embeddings require an embedding model, transcription/realtime require ASR-capable vLLM setup, and vLLM custom endpoints such as tokenize, rerank, classify, and score are intentionally outside the SDK surface for now. A Qwen2.5 server that should execute automatic tool calls must enable vLLM's parser explicitly with `--enable-auto-tool-choice --tool-call-parser hermes`; the SDK agent smoke fails closed when the server only returns unparsed tool-call text.

Kimi/Moonshot native usage:

```python
import asyncio

from zhivex_ai import ImagePart, ReasoningConfig, create_kimi, generate_text, user


async def main() -> None:
    kimi = create_kimi()  # MOONSHOT_API_KEY, then KIMI_API_KEY

    result = await generate_text(
        model=kimi.native.language_model("kimi-k3"),
        messages=[
            user(
                [
                    ImagePart(image="data:image/png;base64,..."),
                ]
            )
        ],
        reasoning=ReasoningConfig(effort="high"),
    )
    print(result.text)


asyncio.run(main())
```

Kimi files, batch jobs, token estimation, and official tools are native-only:

```python
kimi = create_kimi()

uploaded = await kimi.files().upload(
    data=b'{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{"model":"kimi-k3","messages":[{"role":"user","content":"hi"}]}}\n',
    filename="batch.jsonl",
    media_type="application/jsonl",
    purpose="batch",
)

batch = await kimi.batches().create(
    {
        "input_file_id": uploaded.id,
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
    }
)

tokens = await kimi.tokens().count(model_id="kimi-k3", prompt="hello")
tools = await kimi.formulas().toolset(["moonshot/web-search:latest"])
```

DeepSeek V4.1 Flash usage:

```python
import asyncio

from zhivex_ai import ReasoningConfig, create_deepseek, generate_text


async def main() -> None:
    deepseek = create_deepseek()  # DEEPSEEK_API_KEY
    result = await generate_text(
        model=deepseek("deepseek-flash"),
        prompt="Explain the portable DeepSeek integration in one sentence.",
        reasoning=ReasoningConfig(effort="high"),
    )
    print(result.text)


asyncio.run(main())
```

DeepSeek thinking is enabled by default. The current `deepseek-flash` route and the provider-redirected legacy Flash IDs accept user images. Every model maps minimal/low to low, medium/high/xhigh to high, and max/ultra to max. Native `top_p` in [0.95, 1] works with thinking; custom values with thinking disabled are rejected. Temperature and forced tool choice retain the existing non-thinking selection. `tool_choice="auto"` and `"none"` keep thinking on. `deepseek-flash` accepts documents uploaded with `provider.files()` as `FilePart(file_id=...)`. V4 Pro keeps its separate text contract. See `examples/text/deepseek_native.py` and [the September 16 refresh](docs/MODEL_REFRESH_2026_09_16.md).

Local Ollama usage follows the same native escape hatch:

```python
import asyncio

from zhivex_ai import generate_text
from zhivex_ai.experimental import create_ollama


async def main() -> None:
    provider = create_ollama(base_url="http://localhost:11434/v1")
    result = await generate_text(
        model=provider.native.language_model("llama3.2"),
        prompt="Explain Zhivex AI SDK in one sentence.",
    )
    print(result.text)


asyncio.run(main())
```

For local Ollama installs, `api_key="ollama"` is the default compatibility token and is usually sufficient. `OLLAMA_API_KEY` is read only when `base_url` is `https://ollama.com/v1`. For a proxy or another hosted gateway, pass `api_key` explicitly.

Adapters may also expose optional factories such as:

- `provider.native.realtime_model("gpt-realtime-2.1")`
- `provider.files()`
- `provider.images()`
- `provider.videos()`
- `provider.media()`
- `provider.uploads()`
- `provider.tokens()`
- `provider.file_search_stores()`
- `provider.batches()`
- `provider.interactions()`
- `provider.formulas()`
- `provider.responses()`
- `provider.conversations()`

OpenAI and Azure OpenAI providers may additionally expose low-level lifecycle clients:

- `provider.responses()` for raw Responses API operations such as `create`, `create_background`, `retrieve`, `wait`, `cancel`, `compact`, and `list_input_items`
- `provider.conversations()` for raw Conversations API operations such as `create`, `retrieve`, `update`, `create_item`, and `list_items`
- `provider.file_search_stores()` for Vector Store / File Search lifecycle operations such as `create`, `update`, `search`, `upload`, `list_documents`, `get_operation`, and `wait_operation`
- `provider.images()` for standalone image generation and edit flows
- `provider.uploads()` for multi-part uploads that complete into reusable OpenAI Files
- `provider.moderations()` for raw Moderations API requests
- `provider.batches()` for raw Batch API lifecycle operations such as `create`, `retrieve`, `list`, and `cancel`
- `provider.containers()` for container lifecycle and container-file management
- `provider.skills()` for skill lifecycle and skill-version management

OpenAI helper builders cover the modern hosted-tool surface, including file search filters, code-interpreter containers, shell environments, MCP servers, inline skills, skill references, custom tools, namespaces, and tool search.

### Capability Matrix

The canonical matrix now lives in runtime metadata:

- `provider.portable_support`
- `provider.native_support`
- `provider.tier`
- `default_model_catalog` is a source-backed Beta snapshot with per-entry review dates (latest refresh on 2027-01-01). It tracks OpenAI/Azure GPT-5.6, GPT Image and Realtime as distinct API IDs; Claude 5 and 4.x versions separately; Gemini/Vertex 3.7 Flash, GA Gemini Omni 1.2 Flash, Transcribe, media, and lifecycle replacements; Qwen3.8 Max/Flash plus distinct snapshots and embedding versions; Kimi K3/K2.x; DeepSeek V4; Meta Muse; and hosted routes. Every entry carries reviewed capabilities, lifecycle, sources, and a verification date. Only true provider aliases resolve to a canonical ID—older versions and previews are never silently remapped. When explicitly passed to `GatewayConfig.model_catalog`, the metadata drives fallback ranking and route evidence; it remains guidance rather than live certification.
- Catalog recommendations affect ranking, not capability authorization. Retired or non-language entries fail closed in text routing. Source-backed `ModelPricing` is available from `zhivex_ai.catalog`; it preserves per-million input/output rates, per-minute, per-image and per-request rates, and effective dates, while regional/tiered prices remain application-owned overrides.

To regenerate the markdown tables used above:

```bash
.venv/bin/python scripts/generate_support_matrix.py
```

Notes:

- `provider("model-id")` is shorthand for the portable namespace.
- `provider.native.*` is the only place where provider-specific request shapes belong.
- Meta Model API is Stable and tier-1 only for `create_meta()` with Standard `muse-spark-1.2` portable text, streaming, structured output, callable tools, agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`. This retrieval capability injects bounded `PortableDocument` text and does not use Meta Files, hosted search, or raw Responses. `meta_hosted_tool()`, `meta_web_search_tool()`, and `meta_tool_search_tool()` remain Beta; forced, disabled, and named tool choice are rejected because the current API accepts only `auto`.
- Some providers support a capability only for specific model IDs even when the adapter exposes the factory.
- `create_gemini().files()` exposes the Gemini Files API. `create_vertex()` does not expose a hosted files client; on Vertex, pass `FilePart(file_uri="gs://...")` or inline media instead.
- `create_anthropic().tokens()` exposes Anthropic message token counting.
- Anthropic defaults to 16000 output tokens on thinking models, and `anthropic_version="2026-10-21"` opts in to the newer API version. See [defaults and content mapping](docs/providers/tier-1.md#defaults-and-content-mapping) for this and for Gemini media and history handling.
- `anthropic_web_search_tool(...)`, `anthropic_web_fetch_tool(...)`, `anthropic_mcp_server(...)`, and `anthropic_code_execution_tool(...)` build the current hosted-tool payloads for Claude-native runs.
- `create_gemini().tokens()` and `create_vertex().tokens()` expose token counting clients.
- `create_gemini().caches()` exposes Gemini explicit context caching through `cachedContents`; pass the returned cache name with `provider_options={"cached_content": cache.name}` or `provider_options={"cachedContent": cache.name}`.
- `create_gemini().file_search_stores()` exposes Gemini File Search store management.
- `embed_content(...)` and `embed_content_many(...)` accept text plus `TextPart`, `ImagePart`, and `FilePart` values for Gemini Embedding 2 style multimodal embeddings; `embed(...)` and `embed_many(...)` remain text-compatible.
- `create_gemini().images()` covers current Gemini/Nano Banana image models such as `gemini-nano-banana-3`, `gemini-3.1-flash-lite-image`, and `gemini-3-pro-image` through `generateContent`. The default is `gemini-3.1-flash-lite-image` (1K output). Retired `imagen-*` IDs raise `UnsupportedFeatureError`.
- `create_vertex().images()` mirrors Google image routes through Vertex publisher model endpoints.
- `create_gemini().videos()` and `create_vertex().videos()` expose Veo long-running operation creation, polling, and download helpers, including the current `veo-3.1-*` model IDs where available.
- `create_gemini().media()` and `create_vertex().media()` expose Lyria-style native audio/music generation where the Google model route supports it, including `lyria-3-pro-preview` and `lyria-3-clip-preview`.
- `create_gemini().realtime_model("gemini-3.5-live-translate-preview")` exposes Gemini Live Translate with typed `RealtimeSessionConfig(translation_target_language_code="es", translation_echo_target_language=True, input_audio_media_type="audio/pcm;rate=16000", output_audio_media_type="audio/pcm")` setup. Live Translate is audio-only; text input, tools, and instructions fail fast for that model. The catalog tracks `gemini-3.7-flash` as the latest regular-generation reference while retaining exact evidence for `gemini-3.6-flash` and `gemini-3.5-flash-lite`.
- `create_gemini().batches()` exposes Gemini Batch API generation and embedding jobs. Generation batches default to `gemini-3.5-flash-lite`.
- `create_gemini().interactions()` exposes Gemini Interactions and Deep Research polling/streaming helpers as a raw beta client, including GA `gemini-omni-1.2-flash` payloads on the Gemini Developer API. The deprecated `gemini-omni-flash-preview` remains a separate lifecycle record through its announced shutdown window. Deep Research payloads default to background storage; Vertex supports Omni 1.2 through native Interactions and retains the older Preview ID; see the [Vertex guide](docs/providers/vertex.md).
- `create_openai().file_search_stores()` exposes OpenAI Vector Store / File Search management.
- `create_azure_openai().file_search_stores()` exposes Azure OpenAI Vector Store / File Search management through the versionless `/openai/v1` endpoint and works with either API key or Entra ID authentication.
- `create_vertex()` now exports native grounding helpers such as `vertex_google_search_tool(...)`, `vertex_google_maps_tool(...)`, `vertex_vertex_ai_search_tool(...)`, and `vertex_external_search_tool(...)`.
- `create_vertex().native.language_model(...)` and `create_vertex().native.grounded_language_model(...)` also accept `provider_options={"vertex_ai_search": {...}}` and `provider_options={"external_search": {...}}`, which are normalized into the Vertex tool payloads automatically.
- `create_openai().images()` and `create_openai().uploads()` expose standalone OpenAI Images and Uploads APIs, including GPT Image 2 via `model="gpt-image-2"`.
- `create_openai().containers()` and `create_openai().skills()` expose the raw OpenAI Containers and Skills APIs.
- OpenAI/Azure Sora or video-generation lifecycle clients are intentionally not exposed in this SDK release.
- `create_vertex().realtime_model(...).create_browser_token()` is intentionally unsupported. Vertex realtime sessions use server-side authentication instead of OpenAI/Gemini-style ephemeral browser tokens in this SDK.
- OpenAI and Azure OpenAI browser bootstrap now follows the official `realtime/client_secrets` flow, while Gemini browser tokens still come from `v1alpha/authTokens`.
- Realtime sessions emit `realtime-response-complete` when a model turn finishes and reserve `realtime-end` for actual session shutdown or transport closure.
- `Gemini` and `Vertex` speech generation return PCM audio in the current examples, so the demo writes a `.wav` container around the bytes.

## Why not use provider SDKs directly?

Using provider SDKs directly is totally reasonable when:

- you only target one provider
- you are comfortable rewriting message, tool, and streaming logic per vendor
- you do not need fallback routing or a shared abstraction layer

Zhivex AI SDK is a better fit when:

- you want one contract across multiple model vendors
- you expect to switch providers over time
- you want tools, structured output, caching, telemetry, and routing to live above the provider layer
- you want application code that reads the same whether the model is OpenAI, Anthropic, Gemini, or local

## Middleware

Zhivex AI SDK includes middleware helpers similar to the TypeScript SDK:

- `wrap_language_model(...)`
- `create_telemetry_middleware(...)`
- `create_cached_generate_middleware(...)`
- `create_in_memory_generate_cache()`
- `create_file_generate_cache(...)`
- `create_circuit_breaker_middleware(...)`

These let you keep cross-cutting concerns outside provider adapters and application prompts.

`create_cached_generate_middleware(...)` also coalesces concurrent requests that resolve to the same cache key: one downstream generation is shared by all waiters, while distinct keys continue independently. In-flight entries are process-local, are removed after success or failure, and are shielded so cancelling one waiter does not cancel shared provider work.

`create_file_generate_cache(...)` publishes each value through a unique temporary file in the configured directory, flushes and syncs the file, then uses same-filesystem `os.replace(...)`; readers therefore observe the previous complete JSON document or the new one. Corrupt, truncated, incompatible, symlinked, or non-regular entries fail closed with the top-level `ValidationError` instead of being treated as cache misses. A failed write removes its own temporary immediately. Each later write also scans at most 256 directory entries and removes at most 32 cache-owned temporaries older than 24 hours; fresh temporaries and unrelated files are retained.

Use the file cache only on an application-owned local filesystem whose same-directory `os.replace(...)` is atomic. Cache keys are SHA-256-derived and cannot select paths, and POSIX readers use `O_NOFOLLOW` when available, but the configured directory must not be writable by untrusted users. Linux is the CI-validated support target for this cache; macOS uses the same local-filesystem path, while Windows and network/distributed mounts require deployment-specific atomicity and crash-recovery validation.

`wrap_language_model(...)` keeps the portable contract of the wrapped model and runs the same middleware chain for `generate(...)` and `stream(...)`. During a stream, events reach the consumer as they arrive and `next()` resolves with the aggregated `GenerateResult` when the provider finishes. A result returned without calling `next()`, such as a cache hit, is replayed as stream events. Changes that custom middleware makes to the result after a live stream are not reflected in the events already sent. Streams read and fill the cache but are not coalesced. A stream that ends without a finish event raises `ParseError` from `next()`, so telemetry reports `generate-error` and the circuit breaker counts a failure. The cache skips those streams and results with `finish_reason="error"`.

`create_circuit_breaker_middleware(...)` tracks failures separately for each provider and model. While a circuit is open, calls raise a `CircuitBreakerOpenError`, which is both a `ZhivexAIError` and a `RuntimeError` and includes `retry_after_ms`. Catch `ZhivexAIError` to handle it.

Pass `observer=create_otel_agent_observer()` to `generate_text(...)` or `stream_text(...)` to emit an OpenTelemetry span for that call.

For production logging, request correlation, gateway attempt tracing, and OpenTelemetry guidance, see [docs/OBSERVABILITY.md](./docs/OBSERVABILITY.md).

## UI And Transport

The Python SDK now includes helpers for UI and transport-oriented flows:

- `to_ui_message(...)`, `to_ui_messages(...)`
- `from_ui_message(...)`, `from_ui_messages(...)`
- `serialize_ui_message(...)`, `deserialize_ui_message(...)`
- `parse_ui_message_request(...)`
- `create_ui_message_json_response(...)`
- `create_ui_message_lines_response(...)`
- `to_sse_stream(...)`, `to_sse_response(...)`
- `to_text_stream_response(...)`
- `to_ui_message_stream_response(...)`

These are useful when wiring the SDK into web servers, SSE endpoints, or custom chat frontends. `to_text_stream_response(...)` raises stream failures while its body is consumed. `to_sse_stream(...)` encodes error events as `{"type": ..., "message": "Stream failed."}`, plus `status` and `retryable` for provider HTTP errors.

`parse_ui_message_request(...)`, `deserialize_ui_message(...)`, `from_ui_message(...)` and `from_ui_messages(...)` accept the `user`, `assistant` and `tool` roles by default. Supply system instructions on the server with `system=`. Use `allowed_roles` to narrow the set, for example `allowed_roles=["user"]`, or to include `"system"` for trusted input. Malformed input raises `ParseError`; a rejected role in `from_ui_message(...)` raises `ValidationError`.

`to_ui_message_stream(...)` and `to_ui_message_stream_response(...)` replace stream errors with a generic message. Pass `error_mapper=` to return a client-safe message and log the original error. Pass the `stream_object(...)` result itself so that JSON and schema failures also produce an error chunk. `collect_ui_message(...)` returns the latest assistant message of the current turn.

For production-style FastAPI integration patterns, see [PRODUCTION_APIS.md](./PRODUCTION_APIS.md) and the reference apps in [`examples/integrations/`](./examples/integrations/).

## Agents

The Python SDK now exposes an agent-first runtime on top of the core model contract:

The stable agent slice covers the run/result/stream lifecycle, local tools, direct handoffs, sessions, Postgres persistence, replay, and durable approvals. Stable workflow orchestration is documented separately below. Items explicitly described as beta—including native subagent tools, named external workflow-engine factories, local agent run stores, evaluation helpers, and trace artifacts—may still evolve between minor releases.

- `Agent(...)`
- `AgentCancellationToken`
- `AgentContext`, `AgentHooks`, `AgentMiddleware`, `AgentRunRequest`
- `AgentRuntime(...)`
- `AgentRegistry(...)`
- `ToolRegistry(...)`
- `AgentSession`
- `run_agent(...)`
- `resume_agent(...)`
- `resume_agent_run(...)`
- `stream_agent(...)`
- `create_in_memory_agent_memory_store()`
- `create_in_memory_checkpoint_store()`
- `create_in_memory_agent_run_store()`
- `create_sqlite_agent_memory_store(...)`
- `create_sqlite_checkpoint_store(...)`
- `create_sqlite_agent_run_store(...)`
- `create_postgres_agent_memory_store(...)`
- `create_postgres_checkpoint_store(...)`
- `create_postgres_agent_run_store(...)`
- `create_otel_agent_observer()`
- `create_agent_trace_artifact(...)`
- `create_agent_trace_collector(...)`
- `summarize_agent_trace(...)`
- `create_agent_run_snapshot(...)`
- `replay_agent_run(...)`
- `run_agent_evaluation(...)`
- `run_agent_evaluation_experiment(...)`
- `create_agent_evaluation_report(...)`
- `create_safety_policy(...)`
- `apply_safety_policy_to_agent(...)`
- `load_agent_session(...)`
- `ApprovalDecision`, `ToolApprovalRequest`
- `PendingApproval`, `get_pending_agent_approvals(...)`
- `GuardrailResult`, `InputGuardrailRequest`, `OutputGuardrailRequest`
- `ToolGuardrailResult`, `ToolInputGuardrailRequest`, `ToolOutputGuardrailRequest`
- `permission_allowlist_approval_policy(...)`
- input and output guardrails on `Agent(...)`
- annotation-derived `@tool` schemas and input/output guardrails on each tool
- `handoff_to(...)`
- `create_subagent_tool(...)`
- `prepare_subagents_for_agent(...)`
- `run_agent_group(...)`
- `remote_tool(...)`
- `skill(...)`
- `load_skill(...)`
- `discover_skills(...)`
- `discover_mcp_tools(...)`
- `mcp_stdio_server(...)`
- `mcp_http_server(...)`
- `create_mcp_tool_registry(...)`

This layer is intended for stateful, tool-using, multi-agent assistants where you want typed dependencies and outputs, dynamic instructions, lifecycle hooks, run middleware, executable handoffs, native subagent tools, shared sessions, transcript + summary memory, durable pending approvals, cooperative cancellation, replay/evaluation, traces, durable run state, and MCP-backed tool registries without rewriting the lower-level loop yourself.

For production semantics, persistence, approvals, tool registries, event ordering, and recovery guidance, see [docs/AGENTS.md](./docs/AGENTS.md) and [docs/PRODUCTION.md](./docs/PRODUCTION.md).

Durable workflow graphs are available when coordination is known ahead of time and execution needs branching, per-transition checkpoints, interruption, resume, or fork:

```python
from zhivex_ai.workflows import (
    WorkflowBuilder,
    WorkflowStep,
    create_sqlite_workflow_checkpoint_store,
    resume_workflow,
)

store = create_sqlite_workflow_checkpoint_store("./workflow-checkpoints.sqlite3")
pipeline = (
    WorkflowBuilder("loan_pipeline", definition_version="1")
    .add_step(
        WorkflowStep("extract", extractor, prompt="Extract the application", output_key="application"),
        entrypoint=True,
    )
    .add_step(WorkflowStep("review", reviewer, input_template="Review {application}", output_key="review"))
    .add_step(WorkflowStep("decide", decider, input_template="Decide with {review}", output_key="decision"))
    .add_edge("extract", "review")
    .add_edge("review", "decide")
    .interrupt_before("review", reason="Human review")
    .build(checkpoint_store=store)
)

suspended = await pipeline.run(idempotency_key="loan-123")
pending = suspended.checkpoint.pending_interrupt
result = await resume_workflow(
    pipeline,
    suspended.run_id,
    interrupt_id=pending.interrupt_id,
    resume_value={"approved": True},
)
```

`WorkflowGraph` validates an acyclic definition, runs ready nodes in bounded parallel waves, and persists routing decisions before downstream dispatch. `WorkflowCheckpoint` is the canonical durable record; `WorkflowRunResult.state_snapshot` remains an agent-run projection for replay compatibility. Use step/edge `definition_revision` values for application configuration that callable source inspection cannot capture. Optional in-memory, SQLite, and Postgres lease managers add TTL, heartbeat, monotonic fencing, and atomic stale-owner rejection when paired with the matching checkpoint backend. Postgres also supports bounded or application-owned pools, namespaces, server-clock lease decisions, and checked schema metadata; validate it against the actual deployment database.

`fork_workflow(...)` creates a new run with explicit source lineage, while `cancel_workflow(...)` appends cooperative cancellation. `WorkflowRetryPolicy` retries a complete logical step separately from the existing model/provider `max_retries`. Applications must still deduplicate external writes and supply runtime dependencies again after resume. In `0.20.0` these workflow graph, declarative agent, checkpoint/store/lease, resume/fork/cancel, migration, and generic callback-envelope APIs are Stable.

Checkpoint schema v2 adds auditable migration history. Use `migrate_workflow_checkpoint(...)` for an in-memory or payload migration and `migrate_workflow_run_checkpoint(...)` to append a migrated latest checkpoint with compare-and-swap protection. Published schema-v1 checkpoints remain readable and canonically serializable; pause active workers before an operational migration. Terminal v1 runs remain readable and are not rewritten.

Re-entering a still-running idempotent workflow fails closed. With a lease manager, `recover_running=True` can take over only after expiry and increments the fence; without one, it remains an operator-reconciled operation. Recovery cannot make unknown external effects safe without destination idempotency or reconciliation.

Graph steps may use an `Agent` or a sync/async functional `executor`. Functional steps receive `WorkflowFunctionContext` with ephemeral dependencies and a stable idempotency key, then return a finite JSON value or `WorkflowFunctionResult` with an output, state patch, and metadata. They are graph-only and do not change the existing declarative agents.

The DBOS, Temporal, Prefect, and Restate adapter factories remain Beta. They create versioned callback contracts and conservative capability metadata, but do not install or operate those engines and are not certified integrations. See [docs/WORKFLOWS.md](./docs/WORKFLOWS.md) for graph validation, branching, persistence, security, migration, retry, resume/fork, and adapter boundaries.

For a runnable offline durable-graph flow, see [`examples/agents/durable_graph_workflow.py`](./examples/agents/durable_graph_workflow.py). The broader references in [`examples/agents/small_business_loan_agent.py`](./examples/agents/small_business_loan_agent.py), [`examples/agents/hr_candidate_selection_agent.py`](./examples/agents/hr_candidate_selection_agent.py), and the focused workflow examples model regulated review, structured validation, document artifacts, and research reports. The SDK owns orchestration primitives; applications keep credit/hiring policy, authorization, persistence, approval UI, external systems, artifact storage, and compliance controls behind replaceable interfaces.

Durable run state can be attached directly to an agent:

```python
from zhivex_ai import Agent, create_in_memory_agent_run_store, run_agent

store = create_in_memory_agent_run_store()
agent = Agent(name="assistant", model=model, run_store=store)
result = await run_agent(agent=agent, prompt="Draft a reply", idempotency_key="reply-1")
state = await store.load(result.run_id)
```

Built-in stores use optimistic revisions and atomic idempotency/cancellation claims. Pair `AgentCancellationToken` with `cancel_agent_run_tree(..., cancellation_token=token)` when the same process should also interrupt an active provider wait and signal cooperative tools. If an operator cancellation wins while a worker is still active, the durable state remains `cancelled` and the worker raises `AgentRunCancelled` instead of publishing or persisting a late success.

Tools can suspend a run for human approval by returning `ApprovalDecision.require_human(...)` from `approval_policy`. A tool with `requires_approval=True` fails closed if the agent has no approval policy. Load the pending request with `get_pending_agent_approvals(...)`, then call `resume_agent_run(...)` after the user approves or denies the tool call. Built-in run stores atomically claim the approval before executing it, so concurrent resume attempts cannot invoke the same tool twice.

Agent memory sends the full history until a summary is due and then the most recent turns; see [context window and summaries](./docs/agents/durable-state.md#context-window-and-summaries). Approval resume continues the original session, keeping its history, summary, and state, and inherits the suspended agent's `tool_execution` defaults. When enabling whole-step retries, read [workflow idempotency](./docs/WORKFLOWS.md#step-retries-and-idempotency) before upgrading or retrying writes.

Safety policies compose approval, redaction, and budget defaults without mutating the original agent. An existing `approval_policy` stays in force alongside the safety policy, and `review_sensitive` suspends sensitive calls for human review when the agent has a `run_store` (see [built-in policies](./docs/agents/approvals.md#built-in-policies)). Redacted prompt/messages, tool results, and retained session history are used for persistence and summaries as well as provider input. Runtime instructions remain separate from the saved transcript. Budget checks run between model/tool operations and accumulate across handoffs; local children share the budget when `include_child_runs=True`. See [budget limits and overshoot](docs/OPERATIONS.md#cost-and-budgets).

```python
from zhivex_ai import apply_safety_policy_to_agent, create_safety_policy

safe_agent = apply_safety_policy_to_agent(agent, create_safety_policy(preset="review_sensitive"))
```

Evaluation and trace helpers work from persisted state:

```python
from zhivex_ai import create_agent_trace_artifact, replay_agent_run, summarize_agent_trace

trace = create_agent_trace_artifact(state)
timeline = replay_agent_run(state)
summary = summarize_agent_trace(state)
```

The beta evaluation layer also supports repeated, bounded-concurrency trials with strict JSON/JUnit artifacts, finite pass-rate confidence intervals, latency/token/application-cost metrics, redacted trajectories, and baseline-aware CI gates:

```python
from zhivex_ai.evals import AgentEvaluationGate, run_agent_evaluation_experiment

experiment = await run_agent_evaluation_experiment(
    variants={"baseline": baseline_agent, "candidate": candidate_agent},
    baseline="baseline",
    dataset=dataset,
    gates=[AgentEvaluationGate("pass_rate", minimum=0.95, max_regression=0.01)],
    repetitions=5,
    max_concurrency=4,
)
```

Protocol adapters remain beta. A2A delegates wire semantics to the official SDK and accepts application task/context/queue infrastructure; AG-UI carries trusted run options and safe errors; Responses strictly validates the documented text subset and can inject application-owned result/event replay. Protocol IDs never authorize access. `create_agent_playground_app(...)` is development-only and `zhivex playground` refuses non-loopback binds. See [docs/PROTOCOLS.md](./docs/PROTOCOLS.md), [docs/EVALUATIONS.md](./docs/EVALUATIONS.md), and [docs/CLI.md](./docs/CLI.md).

Agent skills are also available across the agent runtime. These are provider-agnostic workflow packs that inject task-specific instructions and optional tool dependencies before a run starts. They are distinct from the raw OpenAI Skills API:

- `Agent(..., skills=...)` activates provider-agnostic runtime skills
- `skill(...)`, `load_skill(...)`, and `discover_skills(...)` help define or load skills from `SKILL.md`
- `set_agent_session_skills(...)`, `get_agent_session_skills(...)`, and `clear_agent_session_skills(...)` manage sticky session skills explicitly
- `provider.skills()` remains the native OpenAI lifecycle client for hosted OpenAI skills
- activated skills stick to the agent session through `session.metadata["sticky_skills"]`
- the runtime emits `AgentSkillActivatedEvent` and `AgentSkillSkippedEvent` for observability

Runtime skills follow the Codex-style `SKILL.md` layout: frontmatter with `name` and `description`, instruction body, and optional `agents/openai.yaml` metadata for display text, implicit-invocation policy, and MCP tool dependencies.

The SDK now also includes a beta skill-package layer for Anthropic-style packaged skills. This adds `skill.yaml`, installable skill packages, a static HTTPS registry flow, direct `run_skill(...)`, artifacts, and the `zhivex-skills` CLI. The packaged-skill APIs are:

- `load_skill_package(...)`
- `validate_skill(...)`
- `install_skill(...)`
- `list_installed_skills(...)`
- `run_skill(...)`
- `publish_skill(...)`

Packaged skills can declare:

- versioned entrypoints
- local Python or binary dependencies
- produced artifacts
- explicit read/write/network permissions

Skill entrypoints are executable Python loaded into your application process. Agent tools generated from package entrypoints carry `code-execution` permission and require an approval policy; direct `run_skill(...)` is an explicit trusted-code call. Permission declarations validate declared path inputs and the network policy provides a runtime guard, but neither is an OS sandbox. Registry installs therefore fail closed until `trust_remote_code=True` (or CLI `--trust-remote-code`) is supplied. Use that opt-in only after reviewing and trusting the registry/package, and isolate untrusted code in an app-owned container or VM. Registry transport, same-origin artifact URLs, checksums, archive paths/links, download and extraction sizes, and installed content hashes are validated before execution. Legacy remote-package locks without `content_checksum` must be reviewed and reinstalled; legacy local-package locks remain compatible.

The first official packaged skill is the beta `docx` skill under `zhivex_ai/official_skills/docx`, designed around `python-docx`.

The runtime also supports production-oriented policy metadata:

- `priority` to resolve competing implicit skills
- `triggers` and `anti_triggers` for deterministic activation rules
- `allowed_providers` and `allowed_models` to constrain where a skill can run
- `persist_to_session` to opt out of sticky reuse
- `dependency_failure_mode` set to `"skip"` or `"fail"`

```python
import asyncio

from zhivex_ai import (
    Agent,
    clear_agent_session_skills,
    create_agent_session,
    create_openai,
    get_agent_session_skills,
    run_agent,
    set_agent_session_skills,
    skill,
)


async def main() -> None:
    openai = create_openai()
    release_notes = skill(
        name="release-notes",
        description="Use when a user asks for changelog summaries or release notes.",
        instructions="Write highlights, breaking changes, and migration notes when needed.",
    )
    agent = Agent(
        name="assistant",
        instructions="You are a careful SDK assistant.",
        model=openai("gpt-5.6-terra"),
        skills={"release-notes": release_notes},
    )
    session = create_agent_session()

    set_agent_session_skills(session, "release-notes")
    result = await run_agent(agent=agent, session=session, prompt="Summarize the latest SDK updates.")
    print(result.text)
    print(result.session.metadata["active_skills"])
    print(get_agent_session_skills(session))
    clear_agent_session_skills(session)


asyncio.run(main())
```

For new MCP integrations, prefer the higher-level helpers:

```python
import asyncio
from pathlib import Path

from zhivex_ai import (
    Agent,
    ApprovalDecision,
    ToolApprovalRequest,
    create_mcp_tool_registry,
    create_openai,
    mcp_stdio_server,
    run_agent,
)


READ_ONLY_FILESYSTEM_TOOLS = {
    "directory_tree",
    "get_file_info",
    "list_allowed_directories",
    "list_directory",
    "list_directory_with_sizes",
    "read_file",
    "read_media_file",
    "read_multiple_files",
    "read_text_file",
    "search_files",
}


async def approve_read_only_filesystem(request: ToolApprovalRequest) -> ApprovalDecision:
    remote_name = str(request.tool_metadata.get("mcp_tool_name") or "")
    if request.tool_source == "mcp" and remote_name in READ_ONLY_FILESYSTEM_TOOLS:
        return ApprovalDecision(approved=True)
    return ApprovalDecision(approved=False, reason="Only read-only filesystem MCP tools are allowed.")


async def main() -> None:
    allowed_root = (Path.cwd() / "examples").resolve()
    async with await create_mcp_tool_registry(
        mcp_stdio_server(
            name="fs",
            command="bunx",
            args=["@modelcontextprotocol/server-filesystem@2026.7.10", str(allowed_root)],
        )
    ) as tools:
        openai = create_openai()
        agent = Agent(
            name="assistant",
            instructions="Use the filesystem MCP tools when needed.",
            model=openai("gpt-5.6-terra"),
            tools=tools,
            approval_policy=approve_read_only_filesystem,
        )

        result = await run_agent(agent=agent, prompt="List the Python files in the allowed examples directory.")
        print(result.text)


asyncio.run(main())
```

The example pins the MCP server package, limits its filesystem root, and denies every tool outside an explicit read-only allowlist. Review and pin MCP servers before use; broader filesystem, network, write, or delete capabilities require an application-owned sandbox and approval policy. `discover_mcp_tools(...)` remains available when you want raw tool definitions or full control over prefixes and registry composition. `ToolRegistry` supports `async with` so MCP-backed runtimes can be closed cleanly after use.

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

For real provider validation, the repo also includes a live smoke runner:

```bash
export ZHIVEX_SMOKE_OPENAI_MODEL=your-openai-model
export ZHIVEX_SMOKE_GEMINI_MODEL=your-gemini-model
export ZHIVEX_SMOKE_ANTHROPIC_MODEL=claude-opus-5
export ZHIVEX_SMOKE_AZURE_OPENAI_MODEL=your-azure-openai-deployment
export ZHIVEX_SMOKE_VERTEX_MODEL=your-vertex-model
export ZHIVEX_SMOKE_QWEN_MODEL=qwen3.8-max
export ZHIVEX_SMOKE_KIMI_MODEL=your-kimi-model
export ZHIVEX_SMOKE_DEEPSEEK_MODEL=deepseek-v4-flash
export ZHIVEX_SMOKE_META_MODEL=muse-spark-1.2
export ZHIVEX_SMOKE_VLLM_MODEL=your-vllm-model
export ZHIVEX_SMOKE_OLLAMA_MODEL=your-local-ollama-model
export ZHIVEX_SMOKE_QWEN_REGION=intl
make smoke
```

It only runs providers that have the required credentials and model IDs configured, and you can scope it with `ZHIVEX_SMOKE_PROVIDERS=openai,anthropic,azure-openai,gemini,vertex,qwen,kimi,deepseek,meta,vllm`. Run `ZHIVEX_SMOKE_PROVIDERS=openai make smoke-agents` for the strict agent-first gate: every explicitly selected provider must execute its generation smoke and a real `run_agent(...)` loop that calls a local nonce-validation tool exactly once, consumes its result, and finishes successfully. Without a selector, strict mode keeps the local-development rule that at least one configured provider must execute. `ZHIVEX_SMOKE_PORTABLE_CERTIFICATION=1` executes streaming and structured output with synthetic markers; vLLM also executes portable retrieval, while Qwen, Kimi, and DeepSeek record retrieval as unsupported rather than successful. Secret values, authenticated URLs, paths, query strings, prompts, and model responses are excluded from retained evidence; protected certification logs use allowlisted diagnostic codes. PyPI and TestPyPI publication additionally require the protected `release-smoke` GitHub environment; its configured provider subset runs from the exact verified wheel before the Trusted Publisher job can start. The separate manual `Tier-1 provider certification` workflow covers both cohorts one target at a time from the exact published wheel: HU7 (OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex) and HU8 (Qwen, Kimi, DeepSeek, Meta Standard, vLLM). Missing credentials or deployments are retained as explicit blockers and do not remove providers from Tier-1 or invalidate successful targets. The 0.32.0 release policy pins `gpt-6-luna` and Standard `muse-spark-1.2` for synthetic canaries. Earlier Contributor evidence cannot certify Standard. Local HU8 exact-wheel results remain integration evidence until the protected workflow runs. Tier-1 setup details live in [docs/providers/tier-1.md](./docs/providers/tier-1.md), and the evidence contract lives in [docs/PROVIDER_CERTIFICATION.md](./docs/PROVIDER_CERTIFICATION.md). Optional Google media smoke checks are gated behind `ZHIVEX_SMOKE_GOOGLE_MEDIA=1` and model IDs such as `ZHIVEX_SMOKE_GEMINI_IMAGE_MODEL`, `ZHIVEX_SMOKE_GEMINI_VIDEO_MODEL`, `ZHIVEX_SMOKE_GEMINI_MEDIA_MODEL`, `ZHIVEX_SMOKE_VERTEX_IMAGE_MODEL`, `ZHIVEX_SMOKE_VERTEX_VIDEO_MODEL`, and `ZHIVEX_SMOKE_VERTEX_MEDIA_MODEL`. Ollama smoke runs default to `http://localhost:11434/v1` and can be redirected with `ZHIVEX_SMOKE_OLLAMA_BASE_URL`. Qwen smoke uses `DASHSCOPE_API_KEY` or `QWEN_API_KEY`, supports `ZHIVEX_SMOKE_QWEN_BASE_URL` and `ZHIVEX_SMOKE_QWEN_RESPONSES_BASE_URL` overrides, and can optionally validate embeddings, ASR, and TTS with `ZHIVEX_SMOKE_QWEN_EMBEDDING_MODEL`, `ZHIVEX_SMOKE_QWEN_ASR_MODEL` plus `ZHIVEX_SMOKE_QWEN_ASR_AUDIO_PATH`, and `ZHIVEX_SMOKE_QWEN_TTS_MODEL`. Kimi smoke uses `MOONSHOT_API_KEY` or `KIMI_API_KEY`, with optional `MOONSHOT_BASE_URL` or `ZHIVEX_SMOKE_KIMI_BASE_URL`. DeepSeek smoke uses `DEEPSEEK_API_KEY` and `ZHIVEX_SMOKE_DEEPSEEK_MODEL`, with optional `DEEPSEEK_BASE_URL` or `ZHIVEX_SMOKE_DEEPSEEK_BASE_URL`. Meta smoke uses `MODEL_API_KEY` and an explicit `ZHIVEX_SMOKE_META_MODEL`; use `muse-spark-1.2` Standard for sensitive smoke data and do not infer formal certification until that exact protected run is recorded.

If realtime examples fail on macOS with `ssl.SSLCertVerificationError: CERTIFICATE_VERIFY_FAILED`, the issue is usually the local Python certificate bundle rather than the SDK. Two practical fixes are:

```bash
SSL_CERT_FILE="$(".venv/bin/python" -c 'import certifi; print(certifi.where())')" \
GOOGLE_API_KEY=... \
.venv/bin/python examples/realtime/gemini_realtime.py
```

or, for a permanent fix with the official python.org installer:

```bash
"/Applications/Python 3.14/Install Certificates.command"
```

## License

MIT. See [LICENSE](./LICENSE).

## Adoption features from 0.24.0 and 0.25.0

Version `0.25.0`, published on 2026-09-18, adds Qwen3.8 Omni Flash multimodal support. See the [0.25.0 release plan](docs/releases/0.25.0.md).

Version `0.24.0`, published on 2026-09-16, adds Beta `zhivex init` and an [installed durable walkthrough](docs/QUICKSTART.md#installed-durable-walkthrough),
[OTLP recipes](docs/OBSERVABILITY.md#verified-otlp-recipe-hu16) and
[reproducible performance evidence](docs/PERFORMANCE.md). See the [0.24.0 release plan](docs/releases/0.24.0.md). The scaffold composes existing APIs. CLI and observability remain Beta; local
storage is promoted separately under the guarantees documented above.

## September 16 provider update

DeepSeek V4.1 Flash and Meta `muse-spark-1.3` have explicit offline contracts. The Meta 1.3 model extension remains Beta; the existing 1.2 Stable cohort and its certification records are unchanged. OpenAI image 2.5 and Lyria 3.5 use existing native media clients. Gemini Live 3.8 and GPT-Live remain Experimental SDK integrations even though the upstream models are GA.

New native entrypoints are `openai.native.agent_sessions()` (Beta managed Agents sessions), `openai.native.live()` (Experimental GPT-Live WebSocket/WebRTC), and `anthropic.native.messages()` (Beta Messages/compaction). These do not replace the portable `Agent` runtime. See [usage, sources and evidence boundaries](docs/MODEL_REFRESH_2026_09_16.md). New model contracts do not certify a release wheel.

Published version `0.25.0` adds the September provider refresh and native session APIs. See the [release plan](docs/releases/0.25.0.md) for migration and validation notes.

Realtime event consumers can import every normalized event variant from
`zhivex_ai.live`, including `RealtimeGoAwayEvent` and
`RealtimeSessionResumptionEvent`; these notifications are Stable.

GPT-Live `gpt-live-1.1` uses a separate native WebSocket path with durable Agent client delegation. See the [GPT-Live contract and certification scope](docs/agents/gpt-live.md); `realtime_model("gpt-live-*")` opens a narrower Beta audio session on the same endpoint.

Vertex's catalog distinguishes restricted targets: Gemini 3.8 Flash Cyber is
`limited` and has no function/hosted tool support; Robotics ER 2 remains
early-access Preview. These entries do not imply project access or live
certification. See the [Vertex guide](docs/providers/vertex.md).

For the Beta native Vertex Responses API, see
[`examples/integrations/vertex.py`](examples/integrations/vertex.py) with
`--adc --project PROJECT --responses`. This requires access to a compatible model;
Grok 4.6 is not live-verified in the current integration project.

Vertex also catalogs the global Preview endpoint `gemini-3.1-pro-preview-customtools`; see the [Vertex guide](docs/providers/vertex.md#gemini-pro-custom-tools-endpoint) for scope and integration evidence.

Vertex also routes `openai/gpt-oss-120b-maas` (or `gpt-oss-120b-maas`) through Google's global Chat Completions endpoint. See the [coverage and integration evidence](docs/providers/vertex.md#openai-gpt-oss-120b-on-google).

Vertex Mistral Medium 3 has Beta normalized text/streaming routing through regional raw prediction endpoints. See [setup and current live limitations](docs/providers/vertex.md#mistral-partner-models).

Native Model Garden also exposes Beta endpoint lifecycle and explicit deploy/undeploy operations; see the [endpoint guide](docs/providers/vertex.md#endpoint-lifecycle-and-deployment-beta) for operation handling and validation limits.
It also provides a separate [project model registry](docs/providers/vertex.md#project-model-registry-beta) for registering existing cloud artifacts and managing model metadata.

Beta `vertex.native.rag()` exposes native RAG corpus/file management and retrieval; [scope and limitations](docs/providers/vertex.md#native-rag-engine-beta).

## September 2026 model refresh

The [September 30 refresh guide](docs/MODEL_REFRESH_2026_09_30.md) covers GPT-6 Sol/Luna and GPT-6.1 Sol, Claude Opus/Sonnet 5.5, Gemini 3.8 TTS/Voices, and Qwen 3.7 text reranking. OpenAI hosted multi-agent uses `provider.native.language_model(...)` with native provider options. Gemini Voices and Qwen rerank are Beta native clients; their contracts do not expand portable support. Azure and Bedrock support are unchanged.
