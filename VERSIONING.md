# Versioning

## 0.32.0 compatibility

The [0.32.0 release](docs/releases/0.32.0.md) keeps every Stable export and adds `ZhivexAIError`, `ProviderConnectionError` and `ProviderResponseError`. It corrects observable behavior in agent approvals and memory, stream failures, forced tool choice, structured output validation, finish reasons and token counts. These corrections ship in a minor release of the Beta line with [migration guidance](docs/releases/0.32.0.md#upgrading). `create_azure_openai(api_version=...)` is deprecated, and the removed Imagen route follows Google's retirement of those models. The sections below describe each change.

`ModelPricing.per_minute`, `per_image` and `per_request` are optional trailing fields that default to `None`. Existing constructor calls and serialized records remain valid. A price may now carry only a unit rate, so `conservative_cost_per_1k_tokens()` can return `None` inside an active window. See [unit pricing](docs/MODEL_REFRESH_2027_01_01.md#unit-pricing).

`ModelCatalogEntry.retirement_date` is an optional trailing field that defaults to `None`. Existing constructor calls and serialized records remain valid.

The [January 1 refresh](docs/MODEL_REFRESH_2027_01_01.md) changes how unprofiled model IDs are handled. General GPT-6.2 and later IDs now accept tools and structured output, and later Kimi K3, Claude and Gemini IDs follow their family's request rules. Requests to those IDs that relied on the older handling may now be validated before dispatch.

Vertex `<publisher>/<model>` IDs that used to reach the Gemini endpoint now follow the [third-party routing rules](docs/providers/vertex-partner-models.md#behavior-changes) or fail before dispatch.

`create_bedrock` gains optional keyword arguments. Recognized model families change some request behavior, listed under [Bedrock behavior changes](docs/providers/bedrock.md#behavior-changes).

The [shared decisions contract](docs/DECISIONS.md) is additive and Beta, and ships only in the new `zhivex_ai.decisions` namespace. The raw Gemini decisions client keeps its behavior.

The same release adds model profiles and the Beta catalog surface `decisions`. Consumers matching `ModelApiSurface` exhaustively should handle this value. Exact IDs can now trigger model-specific validation. Legacy model IDs remain distinct catalog records. The SDK catalog alias `gemini-flash-latest` now resolves to 3.8 on both hosts.

`ModelPricing.next_pricing` is an optional trailing field. Existing single-window prices and serialized records remain valid. Use `for_date()` to get the active window. The original fields still describe the first window. A successor must use the same currency and start the day after the previous inclusive end date.

The [0.31.0 release](docs/releases/0.31.0.md) adds optional gateway replay
limits. The tool key format changes for agent steps with whole-step retries.
[Reconcile pending effects](docs/releases/0.31.0.md#upgrading) before switching versions.

The [0.30.0 release](docs/releases/0.30.0.md) preserves the Stable root
imports and adds optional catalog fields. Consumers that exhaustively match
gateway attempt errors should handle `cancelled`. Check the optional dependency
minimums before refreshing an application lockfile.

The published 0.29.0 release adds an **Experimental**, application-owned OpenAI Responses GA
computer executor and verification wrapper in `zhivex_ai.experimental`. Existing
preview declarations remain unchanged; unhandled computer calls now fail closed.
See [computer execution contracts and limitations](docs/COMPUTER_USE.md). Publication
does not claim native computer parity across providers.

Vertex Gemma MaaS model routing is additive. Existing Gemini IDs retain their
protocol; Gemma uses its documented Chat Completions ID. Native Model Garden
language-model clients remain Beta and require explicit deployment capabilities.

Zhivex AI SDK follows a strict versioning policy for the documented stable surface even while the package remains in the `0.x` range.

Related documents:

- [README.md](./README.md)
- [STABILITY.md](./STABILITY.md)
- [SUPPORT.md](./SUPPORT.md)
- [CHANGELOG.md](./CHANGELOG.md)

## UI, CLI and middleware hardening

The Stable `to_ui_message_stream_response(...)` no longer forwards exception text or provider response bodies to clients. Error chunks keep their shape and carry a generic message. The additive `error_mapper` option selects a client-safe message; applications that need the original text can pass `error_mapper=str` at their own risk.

The Beta UI message parsers reject `system` messages unless `allowed_roles` includes that role, and report malformed input with `ParseError`. The Beta `zhivex serve` command requires a bearer token or `--allow-unauthenticated` on non-loopback hosts. Beta model middleware now covers streams and keeps circuit breaker state per model. The file cache JSON format is unchanged.

The Stable `generate_text(...)` and `stream_text(...)` add an optional `observer` keyword. Calls that omit it behave as before. `AgentTraceArtifact.tool_errors` is an optional trailing field, and the Beta `AgentTraceCollector` is bounded by default.

## Policy

- Stable APIs must not change in silently breaking ways.
- Breaking changes to stable APIs require advance deprecation notice.
- Breaking changes to stable APIs require an entry in [CHANGELOG.md](./CHANGELOG.md).
- Breaking changes to stable APIs require migration guidance in release notes.
- Beta APIs may evolve between minor releases, but user-visible changes must still be documented in the changelog.
- Experimental APIs may change without strong compatibility guarantees, but they must remain clearly labeled in documentation.

## Stable surface rules

Internal agent extraction preserves public symbol identity paths and persistence formats. Execution budgets, retry jitter, trace limits and PostgreSQL pool injection are additive options; existing per-call timeouts, positional constructors and unlimited replay defaults remain compatible.

The stable surface is defined in [STABILITY.md](./STABILITY.md) and enforced by `src/zhivex_ai/api_stability.py`. For that surface:

- Prefer additive changes over behavioral changes.
- Do not rename, remove, or repurpose public stable exports without a deprecation path.
- Keep top-level imports from `zhivex_ai` as the primary public entrypoint.
- Update `src/zhivex_ai/api_stability.py` and its drift tests whenever `zhivex_ai.__all__` changes.
- New stable provider factories are additive public API changes and must land with provider contracts, support metadata, docs, examples, and artifact-install verification. `create_deepseek` follows that policy; `0.19.0` applies it to `create_meta` with a deliberately narrow Standard `muse-spark-1.2` portable text/tool/application-supplied retrieval contract.
- Stable gateway cost routing keeps `provider_costs_per_1k_tokens` as a deprecated compatibility fallback. New configurations should use provider/model rates or a reviewed catalog; removal of the provider-wide map requires the normal stable deprecation workflow. The fail-closed behavior applies only when a caller explicitly supplies `max_cost_per_1k_tokens`.
- Stable gateway ordering preserves the caller's primary target first. Configuring the Stable `ModelCatalog` changes only fallback scoring and capability evidence: cataloged targets use typed metadata, while uncataloged targets retain the legacy name heuristic. Removing that compatibility path or changing primary-first semantics requires the normal stable deprecation workflow.
- Stable gateway attempt telemetry preserves the `on_attempt` callback and existing payload field names. The `0.22.0` terminal-event correction removes the undocumented premature success-shaped callback, adds `attemptId`, `phase`, `terminal`, and `errorType`, and emits one terminal payload per executed retry or skipped target. Consumers must count only terminal payloads and must not use observer exceptions as provider control flow.
- Additive fields on `Agent`, `AgentContext`, `AgentRunRequest`, `AgentRunResult`, and `ToolExecutionContext` must preserve existing positional construction and string-only `result.text` behavior. Generic typing and `result.output` are additive in `0.14.0`.
- Stable workflow changes must preserve definition identity, checkpoint append ordering, schema-v1 readability, typed failures, resume/fork/cancel semantics, and the public callback envelope. New serialized fields require an explicit versioned migration and compatibility evidence.
- `create_azure_openai(api_version=...)` is deprecated because requests use the versionless `/openai/v1` API. Passing it emits a `DeprecationWarning`; migrate by removing the argument. Removal follows the deprecation workflow below.
- Provider certification is versioned operational evidence, not an API stability classification. Evidence is target-, model-, operation-, artifact-, commit-, workflow-, and time-specific; expiry or failure removes `release-certified` status without changing the provider factory's compatibility level.

## Namespace policy

The package root is a compatibility aggregator for the current Beta release line, while focused namespaces expose optional product areas:

- `zhivex_ai.evals`
- `zhivex_ai.model_profiles`
- `zhivex_ai.decisions`
- `zhivex_ai.workflows`
- `zhivex_ai.integrations.protocols`
- `zhivex_ai.integrations.responses`
- `zhivex_ai.beta.*`
- `zhivex_ai.live`
- `zhivex_ai.experimental`

Existing top-level imports keep their documented stability level. Recommending a focused namespace is not a removal or promotion. New Beta or Experimental symbols should not be added to the package root by default; adding one requires an explicit compatibility rationale, stability-manifest entry, changelog coverage, documentation, and contract tests.

If a legacy top-level Beta or Experimental import is eventually retired, it must first receive a documented replacement and a deprecation period. Stable top-level imports continue to follow the stricter deprecation workflow below.

## Deprecation workflow

When a stable API needs to change:

1. Mark the API as deprecated in docs and release notes.
2. Provide the replacement path.
3. Record the change in [CHANGELOG.md](./CHANGELOG.md).
4. Include migration guidance for downstream users.
5. Remove the deprecated API only in a planned breaking release after the warning period.

## Beta and experimental expectations

Beta APIs are intended for early adoption with documented change management. The packaged-skill layer, native subagent tools, named DBOS/Temporal/Prefect/Restate workflow-adapter factories, evaluation helpers/experiments, A2A and AG-UI adapters, Responses-compatible hosting, the general CLI/local playground, trace artifacts, redaction policies, budget guards, and UI approval chunks follow this beta policy.

The current beta-only areas are narrower than the full agent story. Foundation model middleware helpers and the maintained `default_model_catalog` snapshot remain beta. The agent runtime—including typed context/output contracts, dynamic instructions, lifecycle hooks, run middleware, and the observer protocol—session helpers, agent skills, MCP helpers, MCP-backed registries, Postgres-backed agent stores, run-state serialization, cancellation, replay, run-snapshot helpers, and durable local-tool approval resume are now part of the documented stable surface and follow the stable-surface rules above.

Model-catalog updates may add entries, change recommendations, capabilities, lifecycle, sources, regions, or dated prices in a minor release when upstream providers change. They must not repurpose an API ID as an alias for a different version or model. Retired IDs remain explicit lifecycle records when they are operationally relevant, and pricing with an expired effective window resolves as unknown. Applications needing a fixed production policy should construct and pin their own reviewed `ModelCatalog`.

The `0.22.0` `create_file_generate_cache(...)` hardening is a compatible Beta correction: the serialized JSON shape and factory signature remain unchanged, while writes move from direct truncation to synced temporary-file publication with `os.replace(...)`. Invalid on-disk entries now fail deterministically with the existing top-level `ValidationError`; applications that previously relied on raw `JSONDecodeError`, `UnicodeDecodeError`, or `TypeError` should catch `ValidationError` instead.

`AgentRunStore.save(...)` remains compatible with implementations returning `None`; built-in stores return the authoritative persisted state and revision. Atomic capabilities such as `claim_idempotency_key(...)`, `claim_pending_approval(...)`, `cancel_run(...)`, and `fail_resume_claim(...)` are checked only when the corresponding feature is used. Custom production stores must implement those operations transactionally to enable those features.

The workflow APIs introduced in `0.15.0` become Stable in `0.20.0`. Existing `WorkflowStep`, `SequentialAgent`, `ParallelAgent`, `LoopAgent`, `run_workflow(...)`, and string-output behavior remain compatible. `WorkflowStep.max_retries` continues to configure retries inside `run_agent(...)`; complete logical step retries use the separate Stable `WorkflowRetryPolicy` contract. An optional functional `executor` is valid only in `WorkflowGraph`; existing declarative workflow agents continue to require an `Agent`.

Durable workflow compatibility is bound to both `definition_version` and the computed definition digest. Resume and fork reject drift rather than re-evaluating a possibly different graph. Applications must choose a new definition version whenever steps, routing conditions, interrupt points, retry behavior, or executor identities change. `0.20.0` adds explicit checkpoint schema migration: pure value/payload helpers preserve the source, while `migrate_workflow_run_checkpoint(...)` appends a v2 checkpoint with migration history and compare-and-swap protection. It does not migrate graph definitions or third-party engine state.

`WorkflowStep.definition_revision` and edge `definition_revision` are Stable identity fields for configuration that Python source inspection cannot see reliably, such as agent settings, closure values, prompt-template versions, or application policy revisions. When omitted, the legacy `0.16.0` digest is preserved exactly. Set them deliberately and change them whenever that hidden behavior changes; a changed revision fails resume and fork closed through `WorkflowDefinitionMismatchError`.

`WORKFLOW_CHECKPOINT_SCHEMA_VERSION` and `WORKFLOW_ADAPTER_SCHEMA_VERSION` version the Stable serialized contracts independently from the package version. Checkpoint schema v2 adds `migration_history`; the compatibility suite keeps a real `0.15.0` schema-v1 fixture and proves canonical reserialization, direct resume/fork, explicit v1→v2 migration, and post-migration resume. Future versions and invalid downgrades fail closed. Postgres workflow stores retain a separate checked backend schema-version ledger. Callback-adapter factories for DBOS, Temporal, Prefect, and Restate do not create a compatibility guarantee for those third-party runtimes; only the Stable Zhivex request/outcome envelope is versioned here.

The `0.16.0` protocol surfaces track explicit upstream lines: A2A protocol v1 through `a2a-sdk>=1.1.2,<2`, and AG-UI through `ag-ui-protocol>=0.1.19,<0.2`. A future Zhivex minor may follow an upstream minor contract change with changelog and migration guidance. The Responses-compatible host covers the documented text/message create, streaming, stored-result, and event-replay subset only when an application-owned `ResponsesEventStore` is configured; it does not establish compatibility for every OpenAI Responses request item, tool, background operation, cancellation, or provider-native continuation endpoint. Protocol run-option, limit, error, event, and storage contracts remain Beta.

Evaluation experiment artifacts are beta application contracts identified by `AGENT_EVALUATION_ARTIFACT_SCHEMA_VERSION`. Variant, metric, gate, trial, usage, cost, latency, and redacted-trajectory fields may gain additive metadata between minor releases. Trial ordering is dataset order then repetition order. Existing single-trial callers retain the `repetitions=1` and `max_concurrency=1` behavior; `0.16.0` adds repeated trials and experiments additively.

Workflow lease managers and `cancel_workflow(...)` are Stable in `0.20.0`. Lease tokens are opaque ownership credentials and are never serialized into checkpoints; monotonic fencing tokens are correlation and stale-writer controls, not secrets. Matching built-in checkpoint and lease backends validate ownership and append progress atomically, Postgres uses server time and checked backend schema metadata, and operational failures have typed subclasses of `ValidationError`. Operators should pause active workers before appending a schema migration; CAS rejects stale concurrent writers, but cannot reconcile external side effects.

Experimental APIs are intended for evaluation. They should be consumed behind an application-owned abstraction if production teams need to try them before they graduate.

## Current maturity target

This policy governs the current `Beta` phase of the SDK. The goal is to keep the documented stable surface predictable while release evidence is captured from built artifacts before a future stable release.

## Resource lifecycle and replay compatibility

`HTTPTransport` and `aclose_default_clients` are additive Stable root exports. Default HTTP pools are owned by the running event loop and request timeouts no longer create additional pools. Applications must close the default pool before closing its event loop, or use an application-owned `HTTPTransport` lifespan. Borrowed httpx clients remain caller-owned.

Built-in text/object/agent stream results add `aclose()` and async context management. Full replay remains the default; `stream_buffer_size` opts into bounded event retention with an explicit `ValidationError` on overrun. Existing `collect()` output and single-subscriber detachment semantics are preserved. Internal persistence extraction keeps the original `zhivex_ai` and `zhivex_ai.agent` names available.

Gateway replay limits are additive. Existing calls keep full replay, and object streams reconstruct partial events per reader. For workflow agent steps configured for whole-step retries, the tool key now survives regenerated provider call IDs. Complete or reconcile active retryable steps before upgrading so an operation cannot straddle two key formats. Existing approval records remain readable. See [workflow step keys](docs/WORKFLOWS.md#step-retries-and-idempotency).

The September model refresh adds distinct API IDs, not replacements for previous IDs. Claude Fable/Mythos 5.1 forced tool selection and GPT-6 Astra unsupported sampling/reasoning options now fail before dispatch. Gemini 3.8 Flash rejects `minimal` thinking. The Qwen September snapshot retains the same operation-aware routing as Qwen3.8-Max. DeepSeek vision remains model-specific Experimental support.

## Dependency compatibility update

Development and CI use a reviewed uv lock with independent minimum/latest range tests. Normalized realtime APIs are Stable and its default websocket transport now requires `zhivex-ai-sdk[realtime]`; core/provider imports remain available without websockets. See [dependency compatibility](./docs/DEPENDENCY_COMPATIBILITY.md) for migration and update commands.

## Local persistence and catalog compatibility

Optional `context_window_tokens`, `max_input_tokens` and `max_output_tokens` on `ModelCatalogEntry`, and `cache_write_per_1m_tokens` on `ModelPricing`, default to `None`. Existing positional constructor arguments keep their meaning. Older serialized catalog records load with these defaults.

The local persistence and application-owned catalog cohorts are Stable from `0.24.0`. Existing imports and calls require no migration. Factory signatures and returned memory/checkpoint operations, run-state revision and claim semantics, and readability of previously supported SQLite data follow the Stable deprecation policy. Memory saves replace a session snapshot; callers serialize concurrent session updates. InMemory values are process-local and may share nested mutable objects; they are not durable snapshots.

Corrections in `0.32.0` change what agent memory sends to the model without changing signatures or stored formats. Full history is sent until a summary is due, the recent window keeps tool calls with their results, and the default summary keeps the newest content once. Existing stored sessions need no migration. See [context window and summaries](./docs/agents/durable-state.md#context-window-and-summaries).

Catalog construction and lookup, metadata fields and literal values, identifier collision rejection, defensive copies, and `ModelPricing` units and date-window behavior now follow the Stable compatibility policy. Capability types are Stable schemas; provider discovery helpers and the default catalog content remain Beta. Catalog metadata changes do not certify a model or alter this compatibility contract.

## September 16 compatibility notes

The `ModelApiSurface` literal additively accepts `"live"`. Native provider capabilities add `messages`, `agent_sessions`, and `live` flags; existing fields and defaults remain compatible. Native clients are accessed through `provider.native`, without new package-root exports.

DeepSeek's upstream Flash aliases now resolve to V4.1. The SDK does not rewrite IDs on the wire: it updates their vision/reasoning contracts and marks their catalog entries deprecated in favor of `deepseek-flash`. V4 Pro keeps its existing contract. No API-level deprecation or removal is introduced. See [migration details](docs/MODEL_REFRESH_2026_09_16.md).

## Stable live-agent promotion

Normalized realtime and live-agent exports move from Experimental to Stable without signature changes. New code should import from `zhivex_ai.live`; root imports and `zhivex_ai.experimental.realtime` remain identity-preserving aliases. No persisted schema changes are introduced. Abrupt EOF, session closure before response completion, provider errors, failed/incomplete/cancelled responses, and event-history overruns now fail explicitly. Repeated identical tool-call IDs execute only once per live run; conflicting reuse fails. Native provider transports retain their own classification.

The realtime preparation adds root compatibility aliases for the already emitted
`RealtimeSessionResumptionEvent` and `RealtimeGoAwayEvent` variants, alongside their
focused `zhivex_ai.live` imports. This is an additive contract change; existing
imports and event discriminators remain unchanged.

GPT-Live native WebSocket helpers are additive; raw event payloads remain provider-owned. The certified Stable WebSocket subset is documented in [GPT-Live](docs/agents/gpt-live.md), separately from Experimental WebRTC/resource operations. Five-second send/cleanup bounds and explicit rejection of competing readers prevent indefinite ownership conflicts.

Google platform branding uses Gemini Enterprise Agent Platform while preserving
`create_vertex` and provider ID `vertex`. API key/ADC configuration is additive;
existing explicit access-token calls remain supported. New Cloud-native clients
remain Beta and do not promote partner models to the Stable Google contract.

## Qwen LiveTranslate compatibility

`create_qwen` additively accepts `workspace_id`, `realtime_url` and `realtime_connection_factory`. Existing calls and normalized realtime event types are unchanged. New Qwen native model/session types live in `zhivex_ai.experimental.qwen` with Beta guarantees; no new root exports or Stable provider capability promises are introduced.

## September 2026 model compatibility

The latest-model refresh adds catalog entries, optional native support flags, optional stream metadata and long-context pricing fields without renaming root exports. Provider requests remain subject to each model's upstream contract. GPT-6 Sol/Luna reject `minimal` effort; Astra/GPT-6.1 Sol reject `none` and `minimal`. Sampling requires a model supporting effort `none`. Replace GPT-6 `prompt_cache_retention` with native `prompt_cache_options.ttl`. Claude 5.5 rejects manual thinking budgets and forced tool selection; Sonnet 5.5 maps normalized effort `none` to upstream `between_tools`. Invalid combinations now fail before HTTP dispatch. These checks do not change Azure or Bedrock adapter contracts.

## Generation and streaming reliability

These fixes keep every Stable signature and export. They correct failure handling and multi-step behavior:

- `stream_text(...).text_stream()` and `to_text_stream(...)` raise the error that ended the stream. Catch it around the loop, or read `event_stream()` to keep receiving failures as events.
- Streams without a terminal event fail with `ParseError` instead of `finish_reason="stop"`. Custom `LanguageModel.stream` implementations and scripted mock events must end with `StreamFinishEvent`.
- Forced `tool_choice` applies only to the first step. To force a tool on every step, call `generate_text` once per step with `max_steps=1` and pass the returned messages forward.
- Parallel `stop_on_error=True` cancels running sibling tools. Set `parallel=False` when no started tool may be interrupted.

## Structured output validation

- Replace `except pydantic.ValidationError` around `generate_object`, `stream_object(...).collect()` and typed agent output with `except zhivex_ai.ValidationError`. Handlers for `ValueError` keep working, and `__cause__` holds the original error.
- `mode` must be `"auto"`, `"native"` or `"prompted"`. Other values previously behaved like `"prompted"` and now raise `ValidationError`.
- Dict JSON Schemas were previously returned unchecked. Loosen or correct schemas whose constraints callers relied on being ignored. Valid values are returned unchanged.

## Normalized finish reasons and transport errors

`ProviderConnectionError` and `ProviderResponseError` are additive Stable root exports. They live beside `ProviderHTTPError` because Stable generation calls raise them. Errors from the built-in transport keep their former `httpx` or `json.JSONDecodeError` base class, so existing `except` clauses still match; code comparing `type(error).__name__` should switch to `isinstance`.

The `FinishReason` values are unchanged, but several provider outcomes now map to a more accurate value. Tool-calling turns on OpenAI Responses and Gemini report `"tool-calls"` where they reported `"stop"`, OpenAI refusals report `"refusal"`, and outcomes that were `"unknown"` or `None` may now be `"stop"`, `"length"`, `"content-filter"` or `"error"`. Applications and evaluation expectations that compare exact values should accept the new mapping or compare `provider_finish_reason`, which is unchanged. Agent runs ending in a newly mapped `"error"` are recorded as failed.

The gateway records `"content-filter"` results as refusals. `GatewayConfig.stream_idle_timeout_ms` is an additive trailing field that defaults to `None`. Opt-in `max_retries` now takes effect on adapters that ignored it, and waits requested by `Retry-After` above 60 seconds end retrying early.

## Token usage breakdown

`TokenUsage` adds `cached_input_tokens`, `cache_write_input_tokens` and `reasoning_tokens` as trailing optional fields that default to `None`. Existing constructors and persisted payloads keep working, and older readers ignore the extra keys. `dataclasses.asdict(usage)` now returns six keys. `TokenPricing` adds two trailing optional cache rates.

`input_tokens` and `output_tokens` are inclusive on every provider. For Gemini and Vertex, `output_tokens` now includes thinking tokens. For Anthropic and Bedrock, `input_tokens` and `total_tokens` now include cached input. To recover the earlier exclusive counts, subtract `reasoning_tokens` from Gemini `output_tokens`, or subtract `cached_input_tokens` and `cache_write_input_tokens` from Anthropic and Bedrock `input_tokens`. Usage stored before this change keeps its original counts.

## Media migration

OpenAI `gpt-realtime-*` IDs passed to `speech_model()` now use the Realtime API, which needs the `realtime` extra and returns WAV by default. Legacy TTS IDs keep their route. `gpt-live-*` IDs passed to `realtime_model()` now use `/live/sessions`. See the [media guide](docs/providers/media.md).

`qwen-audio-3*` and later IDs now use the DashScope media APIs, whose `provider_options` differ from Qwen3-TTS and Qwen3-ASR. Older IDs keep their routes.

DeepSeek keeps Chat Completions by default. `create_deepseek(api_mode="responses")` opts into the Responses route, which rejects strict tools, prefix completion and Chat-only options such as `stop`.

OpenRouter speech for dedicated TTS models now uses `/audio/speech` and defaults to PCM; replace `provider_options["audio"]["format"]` with `response_format`. `openai/*` and `google/lyria*` keep the previous route. Later Gemini media IDs inherit their family contract, so a live-only ID such as `gemini-live-2` is rejected on text routes.

## Provider factory controls and reasoning continuity

`create_gemini(store=...)` and `create_anthropic(prefix_mismatch_behavior=...)` are additive keyword-only arguments. Existing calls keep working.

- `create_gemini()` now sends `store=false` on Generate Content requests. Pass `store=None` to omit the field and follow the project setting, as before.
- `prefix_mismatch_behavior` defaults to `None`, which leaves Anthropic requests unchanged.
- OpenAI, Azure OpenAI, OpenRouter, Meta, Qwen, vLLM and Ollama replay reasoning from earlier turns, which adds input tokens. Drop reasoning parts from history to avoid that.
- On GPT-6.2 and later, `system` travels as a `developer` message. Set `provider_options["instructions"]` on a native model to keep the top-level field.
- Meta Muse tool loops use stateless Responses. Set `provider_options={"api_mode": "chat"}` on a native model to keep Chat Completions.

## Focused Beta namespaces

The `zhivex_ai.beta` submodules re-export the Beta root exports that had no focused namespace. They return the same objects, change no stability level, and leave every root import working without warnings. [STABILITY.md](./STABILITY.md) lists the recommended namespace for each export, generated from `src/zhivex_ai/api_stability.py`.

## SDK base error

`ZhivexAIError` is now a Stable root export. About 100 failures in the agent runtime, tools, evaluations, skills, observability, protocols, optional dependencies and the CLI now derive from both `ZhivexAIError` and their original `RuntimeError` or `ValueError`. `GuardrailTripwireTriggered` and `ToolGuardrailTripwireTriggered` also derive from `ZhivexAIError`.

Existing `except RuntimeError` and `except ValueError` handlers keep working. Messages, the reported class name in error codes and telemetry, and retry behavior stay the same. These errors are not `ValidationError` instances, so handlers for specific SDK errors are unaffected. Use `except ZhivexAIError` to catch every SDK error.
