# Examples

For the [0.32.0 release](../docs/releases/0.32.0.md), start with `agents/quickstart_offline.py`, which needs no API key. Run `audio/generate_speech.py` and then `TRANSCRIBE_PROVIDER=gemini python examples/audio/transcribe_audio.py` from the project root. Try `text/shared_decisions.py` or `text/gemini_decisions.py` for Beta classification. The realtime example defaults to Live 1. Only select `GEMINI_LIVE_MODEL=gemini-live-duplex-1` for a billable session that sends silence during pauses. Set `GEMINI_LIVE_FRAME=photo.jpg` to send one JPEG frame.

This folder contains runnable Python examples for the core agent journey and the SDK's optional extensions. If you are new to the SDK, start with one portable agent; workflows, protocols, skills, and realtime are separate adoption choices.

## Layout

- `agents/`: the core agent runtime, tools, streaming, handoffs, approvals, durable state, replay, traces, memory, remote tools, and MCP integration; it also contains optional workflow examples.
- `text/`: foundation text generation, streaming, structured output, embeddings, and grounded responses.
- `audio/`: transcription and speech generation. Set `SPEECH_PROVIDER=openai` to synthesize with `gpt-realtime-2.1-mini`.
- [Flash pricing](integrations/model_catalog.py) compares Developer API and Vertex EU rates across January 1 and prints scheduled cache-write and unit rates without network calls.
- `integrations/`: UI message helpers, HTTP responses, middleware, gateway fallback, model catalog helpers, FastAPI reference APIs, and observability patterns.
- `production/`: production-style API and worker boundaries for durable agents, idempotency, gateway attempts, and release-ready operational defaults.
- `realtime/`: experimental provider realtime sessions plus a live agent example.
- `dev/`: provider-specific smoke tests used while iterating locally.
- Tier-1 providers: `text/tier1_providers.py` runs the portable text path for whichever tier-1 provider credentials and `ZHIVEX_EXAMPLE_*_MODEL` values are configured. Set `ZHIVEX_EXAMPLE_AZURE_OPENAI_BASE_MODEL` to map a custom Azure deployment through the Beta `zhivex_ai.model_profiles` API.

Focused extension APIs are imported from `zhivex_ai.workflows`, `zhivex_ai.evals`, `zhivex_ai.integrations`, `zhivex_ai.beta`, and `zhivex_ai.experimental`. Top-level imports remain available for compatibility.

## Live Smoke

There is also a repository-level smoke runner for real provider validation:

```bash
export ZHIVEX_SMOKE_OPENAI_MODEL=your-openai-model
export ZHIVEX_SMOKE_GEMINI_MODEL=your-gemini-model
export ZHIVEX_SMOKE_ANTHROPIC_MODEL=your-anthropic-model
export ZHIVEX_SMOKE_AZURE_OPENAI_MODEL=your-azure-openai-deployment
export ZHIVEX_SMOKE_VERTEX_MODEL=your-vertex-model
export ZHIVEX_SMOKE_QWEN_MODEL=qwen3.8-max
export ZHIVEX_SMOKE_KIMI_MODEL=your-kimi-model
export ZHIVEX_SMOKE_DEEPSEEK_MODEL=deepseek-flash
export ZHIVEX_SMOKE_META_MODEL=muse-spark-1.2
export ZHIVEX_SMOKE_OLLAMA_MODEL=your-local-ollama-model
export ZHIVEX_SMOKE_VLLM_MODEL=your-local-vllm-model
export ZHIVEX_SMOKE_QWEN_REGION=intl
make smoke
```

It only runs providers that have the required credentials and model IDs in the environment. You can restrict the run with `ZHIVEX_SMOKE_PROVIDERS=openai,anthropic,azure-openai,gemini,vertex,qwen,kimi,deepseek,meta,vllm`.
Optional Gemini/Vertex media smoke checks are gated behind `ZHIVEX_SMOKE_GOOGLE_MEDIA=1` plus the matching image, video, or media model ID environment variable, such as `gemini-3.1-flash-lite-image`, Vertex `gemini-3.1-flash-image`, Vertex `veo-3.1-generate-001`, Vertex `veo-3.1-fast-generate-001`, `lyria-3-pro-preview`, or `lyria-3-clip-preview`.
Ollama uses `http://localhost:11434/v1` by default for smoke runs and can be pointed elsewhere with `ZHIVEX_SMOKE_OLLAMA_BASE_URL`.
vLLM uses `http://localhost:8000/v1` by default and can be pointed elsewhere with `ZHIVEX_SMOKE_VLLM_BASE_URL` and `ZHIVEX_SMOKE_VLLM_API_KEY`.
Qwen uses `DASHSCOPE_API_KEY` or `QWEN_API_KEY`; optional checks are enabled by `ZHIVEX_SMOKE_QWEN_EMBEDDING_MODEL`, `ZHIVEX_SMOKE_QWEN_ASR_MODEL` plus `ZHIVEX_SMOKE_QWEN_ASR_AUDIO_PATH`, and `ZHIVEX_SMOKE_QWEN_TTS_MODEL`.
Meta uses `MODEL_API_KEY` plus an explicit `ZHIVEX_SMOKE_META_MODEL`; `muse-spark-1.2` Standard remains the recommended Tier-1 target for sensitive data. Both 0.32.0 publication workflows require Standard. Meta retired the Contributor API route.

It only runs providers that have the required credentials and model IDs configured, and you can scope it with `ZHIVEX_SMOKE_PROVIDERS=openai,anthropic,azure-openai,gemini,vertex,qwen,kimi,deepseek,meta,vllm`. Run `ZHIVEX_SMOKE_PROVIDERS=openai make smoke-agents` for the strict agent-first gate: every explicitly selected provider must execute its generation smoke and a real `run_agent(...)` loop that calls a local nonce-validation tool exactly once, consumes its result, and finishes successfully. Without a selector, strict mode keeps the local-development rule that at least one configured provider must execute. `ZHIVEX_SMOKE_PORTABLE_CERTIFICATION=1` executes streaming and structured output with synthetic markers; vLLM also executes portable retrieval, while Qwen, Kimi, and DeepSeek record retrieval as unsupported rather than successful. Secret values, authenticated URLs, paths, query strings, prompts, and model responses are excluded from retained evidence; protected certification logs use allowlisted diagnostic codes. PyPI and TestPyPI publication additionally require the protected `release-smoke` GitHub environment; its configured provider subset runs from the exact verified wheel before the Trusted Publisher job can start. The separate manual `Tier-1 provider certification` workflow covers both cohorts one target at a time from the exact published wheel: HU7 (OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex) and HU8 (Qwen, Kimi, DeepSeek, Meta Standard, vLLM). Missing credentials or deployments are retained as explicit blockers and do not remove providers from Tier-1 or invalidate successful targets. The 0.32.0 release policy pins `gpt-6-luna` and Standard `muse-spark-1.2` for synthetic canaries. Earlier Contributor evidence cannot certify Standard. Local HU8 exact-wheel results remain integration evidence until the protected workflow runs. Tier-1 setup details live in [docs/providers/tier-1.md](../docs/providers/tier-1.md), and the evidence contract lives in [docs/PROVIDER_CERTIFICATION.md](../docs/PROVIDER_CERTIFICATION.md). Optional Google media smoke checks are gated behind `ZHIVEX_SMOKE_GOOGLE_MEDIA=1` and model IDs such as `ZHIVEX_SMOKE_GEMINI_IMAGE_MODEL`, `ZHIVEX_SMOKE_GEMINI_VIDEO_MODEL`, `ZHIVEX_SMOKE_GEMINI_MEDIA_MODEL`, `ZHIVEX_SMOKE_VERTEX_IMAGE_MODEL`, `ZHIVEX_SMOKE_VERTEX_VIDEO_MODEL`, and `ZHIVEX_SMOKE_VERTEX_MEDIA_MODEL`. Ollama smoke runs default to `http://localhost:11434/v1` and can be redirected with `ZHIVEX_SMOKE_OLLAMA_BASE_URL`. Qwen smoke uses `DASHSCOPE_API_KEY` or `QWEN_API_KEY`, supports `ZHIVEX_SMOKE_QWEN_BASE_URL` and `ZHIVEX_SMOKE_QWEN_RESPONSES_BASE_URL` overrides, and can optionally validate embeddings, ASR, and TTS with `ZHIVEX_SMOKE_QWEN_EMBEDDING_MODEL`, `ZHIVEX_SMOKE_QWEN_ASR_MODEL` plus `ZHIVEX_SMOKE_QWEN_ASR_AUDIO_PATH`, and `ZHIVEX_SMOKE_QWEN_TTS_MODEL`. Kimi smoke uses `MOONSHOT_API_KEY` or `KIMI_API_KEY`, with optional `MOONSHOT_BASE_URL` or `ZHIVEX_SMOKE_KIMI_BASE_URL`. DeepSeek smoke uses `DEEPSEEK_API_KEY` and `ZHIVEX_SMOKE_DEEPSEEK_MODEL`, with optional `DEEPSEEK_BASE_URL` or `ZHIVEX_SMOKE_DEEPSEEK_BASE_URL`. Meta smoke uses `MODEL_API_KEY` and an explicit `ZHIVEX_SMOKE_META_MODEL`; use `muse-spark-1.2` Standard for sensitive smoke data and do not infer formal certification until that exact protected run is recorded.

If a realtime example fails on macOS with `ssl.SSLCertVerificationError: CERTIFICATE_VERIFY_FAILED`, that usually means the local Python install is missing CA roots. You can work around it per-command with:

```bash
SSL_CERT_FILE="$(".venv/bin/python" -c 'import certifi; print(certifi.where())')" \
GOOGLE_API_KEY=... \
.venv/bin/python examples/realtime/gemini_realtime.py
```

For a permanent fix on python.org installs, run:

```bash
"/Applications/Python 3.14/Install Certificates.command"
```

## Run

From the repository root:

```bash
make dev
.venv/bin/python examples/text/openai_text.py
```

Most examples require provider credentials in environment variables. The files show which provider setup they expect.

The FastAPI examples also require:

```bash
pip install "zhivex-ai-sdk[api]"
```

Suggested core path if you are new to the SDK. The first example runs offline; CI rejects examples that use retired or deprecated catalog models (`make example-models-check`):

```bash
.venv/bin/python examples/agents/quickstart_offline.py
.venv/bin/python examples/agents/quickstart_agent.py
.venv/bin/python examples/agents/agent_basic.py
.venv/bin/python examples/agents/typed_agent.py
.venv/bin/python examples/agents/stream_agent.py
.venv/bin/python examples/agents/multi_agent_handoff.py
.venv/bin/python examples/agents/human_approval.py
.venv/bin/python examples/agents/durable_state_resume.py
.venv/bin/python examples/agents/replay_and_trace.py
```

Foundation and provider portability:

```bash
.venv/bin/python examples/text/openai_text.py
.venv/bin/python examples/text/tier1_providers.py
.venv/bin/python examples/text/stream_text.py
.venv/bin/python examples/text/structured_output.py
.venv/bin/python examples/text/bedrock_reasoning.py
.venv/bin/python examples/text/shared_decisions.py
```

Optional Stable workflow and Beta integration examples:

```bash
.venv/bin/python examples/agents/sequential_workflow.py
.venv/bin/python examples/agents/parallel_workflow.py
.venv/bin/python examples/agents/loop_workflow.py
.venv/bin/python examples/agents/durable_graph_workflow.py
.venv/bin/python examples/agents/structured_workflow_outputs.py
.venv/bin/python examples/agents/workflow_resume.py
.venv/bin/python examples/agents/artifact_document_workflow.py
.venv/bin/python examples/agents/research_report_workflow.py
.venv/bin/python examples/agents/provider_managed_approvals.py
.venv/bin/python examples/agents/kimi_official_tools.py
.venv/bin/python examples/agents/mcp_tools.py
.venv/bin/python examples/production/worker_resume.py
```

Experimental realtime example:

```bash
.venv/bin/python examples/realtime/openai_realtime.py
```

## By Category

### Text

```bash
.venv/bin/python examples/text/openai_text.py
.venv/bin/python examples/text/tier1_providers.py
.venv/bin/python examples/text/meta_text.py
.venv/bin/python examples/text/kimi_native.py
.venv/bin/python examples/text/qwen_native.py
.venv/bin/python examples/text/ollama_text.py
.venv/bin/python examples/text/stream_text.py
.venv/bin/python examples/text/stream_object.py
.venv/bin/python examples/text/structured_output.py
.venv/bin/python examples/text/embeddings.py
.venv/bin/python examples/text/grounded_text.py
.venv/bin/python examples/text/native_hosted_tools.py
```

### Agents

```bash
.venv/bin/python examples/agents/quickstart_offline.py
.venv/bin/python examples/agents/quickstart_agent.py
.venv/bin/python examples/agents/agent_basic.py
.venv/bin/python examples/agents/typed_agent.py
.venv/bin/python examples/agents/stream_agent.py
.venv/bin/python examples/agents/resume_agent.py
.venv/bin/python examples/agents/messages_and_tools.py
.venv/bin/python examples/agents/remote_tool.py
.venv/bin/python examples/agents/multi_agent_handoff.py
.venv/bin/python examples/agents/human_approval.py
.venv/bin/python examples/agents/durable_state_resume.py
.venv/bin/python examples/agents/replay_and_trace.py
.venv/bin/python examples/agents/small_business_loan_agent.py
.venv/bin/python examples/agents/hr_candidate_selection_agent.py
.venv/bin/python examples/agents/sequential_workflow.py
.venv/bin/python examples/agents/parallel_workflow.py
.venv/bin/python examples/agents/loop_workflow.py
.venv/bin/python examples/agents/durable_graph_workflow.py
.venv/bin/python examples/agents/structured_workflow_outputs.py
.venv/bin/python examples/agents/workflow_resume.py
.venv/bin/python examples/agents/artifact_document_workflow.py
.venv/bin/python examples/agents/research_report_workflow.py
.venv/bin/python examples/agents/provider_managed_approvals.py
.venv/bin/python examples/agents/kimi_official_tools.py
.venv/bin/python examples/agents/mcp_tools.py
.venv/bin/python examples/agents/skills.py
```

### Realtime

```bash
.venv/bin/python examples/realtime/openai_realtime.py
.venv/bin/python examples/realtime/azure_realtime.py
.venv/bin/python examples/realtime/gemini_realtime.py
.venv/bin/python examples/realtime/bedrock_realtime.py
.venv/bin/python examples/realtime/live_agent_realtime.py
```

### Audio

```bash
.venv/bin/python examples/audio/transcribe_audio.py
.venv/bin/python examples/audio/generate_speech.py
```

### Integrations

```bash
.venv/bin/python examples/integrations/ui_messages.py
.venv/bin/python examples/integrations/http_responses.py
.venv/bin/python examples/integrations/middleware.py
.venv/bin/python examples/integrations/gateway_fallback.py
.venv/bin/python examples/integrations/model_catalog.py
.venv/bin/python examples/integrations/observability.py
.venv/bin/python examples/integrations/operations_hardening.py
```

FastAPI reference apps:

```bash
uvicorn examples.integrations.fastapi_chat_api:app --reload
uvicorn examples.integrations.fastapi_streaming_api:app --reload
uvicorn examples.integrations.fastapi_gateway_api:app --reload
```

### Production

```bash
.venv/bin/python examples/production/worker_resume.py
```

FastAPI production boundary:

```bash
DATABASE_URL=postgres://user:pass@localhost:5432/app \
ZHIVEX_AGENT_API_TOKEN='replace-with-a-secret' \
ZHIVEX_TENANT_ID='tenant-a' \
ZHIVEX_AGENT_TABLE_PREFIX='tenant_a_zhivex_agent' \
ZHIVEX_AGENT_MODEL='gpt-5.6-terra' \
uvicorn examples.production.fastapi_agent_api:app --reload
```

### Dev

```bash
.venv/bin/python examples/dev/dev_gemini_grounded_search.py
.venv/bin/python examples/dev/dev_agent_gemini_search_tool.py
```

## Verification Index

| Example | Mode | Requirements | Command | Verification |
| --- | --- | --- | --- | --- |
| `agents/quickstart_offline.py` | offline | dev env | `.venv/bin/python examples/agents/quickstart_offline.py` | `make test-examples` |
| `agents/quickstart_agent.py` | live | `OPENAI_API_KEY` | `.venv/bin/python examples/agents/quickstart_agent.py` | `ZHIVEX_SMOKE_PROVIDERS=openai ZHIVEX_SMOKE_AGENTS=1 make smoke` |
| `agents/durable_graph_workflow.py` | offline | dev env | `.venv/bin/python examples/agents/durable_graph_workflow.py` | `make test-examples` |
| `agents/structured_workflow_outputs.py` | offline | dev env | `.venv/bin/python examples/agents/structured_workflow_outputs.py` | `make test-examples` |
| `agents/workflow_resume.py` | offline | dev env | `.venv/bin/python examples/agents/workflow_resume.py` | `make test-examples` |
| `agents/artifact_document_workflow.py` | offline | dev env | `.venv/bin/python examples/agents/artifact_document_workflow.py` | `make test-examples` |
| `agents/research_report_workflow.py` | offline | dev env | `.venv/bin/python examples/agents/research_report_workflow.py` | `make test-examples` |
| `agents/small_business_loan_agent.py` | offline | dev env | `.venv/bin/python examples/agents/small_business_loan_agent.py` | `make test-examples` |
| `agents/hr_candidate_selection_agent.py` | offline | dev env | `.venv/bin/python examples/agents/hr_candidate_selection_agent.py` | `make test-examples` |
| `text/tier1_providers.py` | live optional | one tier-1 provider credential and model env | `.venv/bin/python examples/text/tier1_providers.py` | `ZHIVEX_SMOKE_PROVIDERS=openai make smoke` |
| `text/deepseek_native.py` | live optional | `DEEPSEEK_API_KEY`; optional `DEEPSEEK_MODEL`, `DEEPSEEK_API_MODE`, `DEEPSEEK_SEARCH` | `.venv/bin/python examples/text/deepseek_native.py` | `ZHIVEX_SMOKE_PROVIDERS=deepseek make smoke` |
| `text/meta_text.py` | live optional | `MODEL_API_KEY`; optional `ZHIVEX_EXAMPLE_META_MODEL`, `ZHIVEX_EXAMPLE_META_IMAGE` | `.venv/bin/python examples/text/meta_text.py` | `ZHIVEX_SMOKE_PROVIDERS=meta make smoke` |
| `integrations/fastapi_chat_api.py` | live optional | `zhivex-ai-sdk[api]` and provider env | `uvicorn examples.integrations.fastapi_chat_api:app --reload` | manual HTTP smoke |
| `integrations/fastapi_streaming_api.py` | live optional | `zhivex-ai-sdk[api]` and provider env | `uvicorn examples.integrations.fastapi_streaming_api:app --reload` | manual streaming smoke |
| `integrations/fastapi_gateway_api.py` | live optional | `zhivex-ai-sdk[api]` and provider env | `uvicorn examples.integrations.fastapi_gateway_api:app --reload` | manual HTTP smoke |
| `production/worker_resume.py` | offline | dev env | `.venv/bin/python examples/production/worker_resume.py` | `make test-examples` |
| `production/fastapi_agent_api.py` | live optional | `zhivex-ai-sdk[api,otel,postgres]`, `DATABASE_URL`, auth/tenant env, and provider env | `uvicorn examples.production.fastapi_agent_api:app --reload` | auth/body-limit tests plus manual HTTP smoke |
| `agents/mcp_tools.py` | optional extra | `zhivex-ai-sdk[mcp]` and MCP server | `.venv/bin/python examples/agents/mcp_tools.py` | manual MCP smoke |
| `integrations/observability.py` | live optional | provider env, optional `zhivex-ai-sdk[otel]` | `.venv/bin/python examples/integrations/observability.py` | manual log review |
| `integrations/operations_hardening.py` | offline | dev env | `.venv/bin/python examples/integrations/operations_hardening.py` | `make test-examples` |

## Notes

- OpenAI and Azure OpenAI currently expose the richest Python feature surface for grounded text and realtime session bootstrap, including current GPT Realtime 2 model IDs where available.
- Speech generation is currently available through OpenAI, Azure OpenAI, Gemini, Vertex, OpenRouter, Qwen, and Ollama adapters in this repo. Qwen also exposes native Qwen Audio transcription through `provider.native.transcription_model("qwen-audio-4-asr")`; vLLM exposes transcription and realtime ASR when served with compatible ASR models.
- `ollama_text.py` shows the recommended local path for Ollama: `create_ollama(...)` plus `provider.native.language_model(...)`. Set `OLLAMA_SPEECH_MODEL=phonon` to also synthesize speech and transcribe it back.
- `vllm_text.py` shows the recommended local path for vLLM's OpenAI-compatible server: `create_vllm(...)` plus the portable `provider("model-id")` path, with capabilities declared through the Beta `zhivex_ai.model_profiles` API.
- `kimi_native.py` shows the native Kimi/Moonshot Chat Completions path plus Files, Batch, token estimation, and image/video input examples. Kimi also participates in the portable tier-1 text/tool contract through `provider("model-id")`; it expects `MOONSHOT_API_KEY` or `KIMI_API_KEY`.
- `deepseek_native.py` shows current DeepSeek V4 reasoning and JSON structured output through the dedicated Chat Completions adapter, with optional Responses routing and standalone search. DeepSeek also participates in the portable tier-1 text/tool contract and expects `DEEPSEEK_API_KEY`.
- `qwen_native.py` shows GA Qwen3.8 Max text/reasoning, JSON Schema output, optional video input, hosted web search, embeddings, optional Qwen Audio transcription, and optional Qwen Audio speech. Qwen also participates in the portable tier-1 text/tool contract through `provider("model-id")`; it expects `DASHSCOPE_API_KEY` or `QWEN_API_KEY`.
- The new agent runtime is provider-agnostic, but it works best with models that support tools and streaming.
- `small_business_loan_agent.py` is an offline reference app for regulated, multi-step workflows: the SDK handles orchestration, repair/resume, approvals, traces, and replay, while the example keeps credit rules, pricing, persistence, and approval UI as application-owned components behind replaceable interfaces.
- `hr_candidate_selection_agent.py` is an offline reference app for human-centered HR workflows: the SDK handles resume intake orchestration, interview steps, recruiter review, fairness checks, traces, and replay, while ATS integrations, hiring policy, and compliance systems stay application-owned.
- `durable_graph_workflow.py` is the offline v0.15 reference for a validated graph backed by SQLite, process-style reconstruction, explicit interrupt resume, and fork lineage. `structured_workflow_outputs.py`, `workflow_resume.py`, `artifact_document_workflow.py`, and `research_report_workflow.py` retain the earlier declarative-agent patterns for Pydantic validation, application records, document artifacts, parallel research, report synthesis, and replay.
- `skills.py` shows the provider-agnostic agent-skill runtime, which is separate from the native OpenAI Skills API.
- `native_hosted_tools.py` is the compact production-style example for mixing local callable tools with provider-managed hosted tools on OpenAI or Azure OpenAI native models.
- `provider_managed_approvals.py` is the compact production-style example for OpenAI/Azure remote MCP approvals with `stream_agent(...)` and `approval_policy`.
- `kimi_official_tools.py` loads Moonshot official Formulas tools through `provider.formulas().toolset(...)` and runs them inside the normal local tool loop.
- The realtime API is experimental. OpenAI, Azure OpenAI, Gemini, Vertex, Bedrock, and vLLM now expose `provider.realtime_model(...)`.
- The FastAPI examples are the recommended reference starting point for production-style API wiring in this repository.
- `production/fastapi_agent_api.py` is the recommended starting point for backend agent APIs that need fail-closed bearer authentication, fixed tenant storage, bounded bodies and fields, rate limiting, request IDs, idempotency keys, durable run storage, pending approval endpoints, sanitized errors, and fail-fast gateway adapter configuration. Its limiter is process-local; use a shared gateway/Redis limiter across replicas.
- `production/worker_resume.py` is the recommended offline worker pattern for queue idempotency, checkpoint resume, and replay evidence.
- `observability.py` is the recommended starting point for request IDs, telemetry middleware, and gateway attempt logging.
- Realtime examples need the runtime dependencies installed in the environment you use to run them. If you see a missing `websockets` error, run `make dev` or `pip install -e .` first.
- The Bedrock realtime example needs Python 3.12+, `pip install "aws-sdk-bedrock-runtime[awscrt]~=0.16.0"` and AWS credentials. See the [Bedrock guide](../docs/providers/bedrock.md).
- `shared_decisions.py` uses the Beta `zhivex_ai.decisions` API. Choose a provider with `DECISION_PROVIDER` and set `DECISION_MODEL` for Ollama and vLLM.
- `resume_agent.py` and `mcp_tools.py` require optional extras if you want to run them against real backends.
- `mcp_tools.py` shows the recommended high-level MCP flow with `mcp_stdio_server(...)` plus `create_mcp_tool_registry(...)`.
- Some providers do not support every capability. The examples follow the actual adapter capabilities in this repo.
- Structured output examples use `pydantic`.
- Examples that read `.env` files use `python-dotenv` when available, but they still work if you export environment variables manually.
- `transcribe_audio.py` expects a WAV file at `examples/audio/sample.wav`.
- `dev_gemini_grounded_search.py` and `dev_agent_gemini_search_tool.py` are handy local smoke tests when iterating on Gemini search support without publishing a package.
- `make smoke` runs a stricter live pass against OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex, Qwen, Kimi, DeepSeek, vLLM, and optional local Ollama when the corresponding credentials and model IDs are configured.

## Qwen live translation

Run `realtime/qwen_live_translate.py` with a mono PCM16/16 kHz WAV to translate speech to text or a 24 kHz WAV. Optional JPEG context and voice cloning use the Beta native session. See [configuration](../docs/providers/qwen-live-translate.md).

## September 2026 provider examples

- [OpenAI hosted multi-agent](text/openai_multi_agent.py): native GPT-6.1 Sol with final-answer collection and continuation history.
- [Claude 5.5 and 5.6 reasoning](text/anthropic_55.py): direct Opus adaptive and Sonnet between-tools behavior.
- [Gemini Voices](audio/gemini_voices.py): voice design, 3.8 TTS synthesis and cleanup.
- [Qwen rerank](retrieval/qwen_rerank.py): native Beijing text ranking and document indices.

These require exported provider credentials and model access. The offline test suite covers request contracts; examples are not live-certification evidence.
