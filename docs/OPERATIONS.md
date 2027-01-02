# Production Operations

This guide is the single runbook for exposing Zhivex AI SDK through an HTTP API and operating agent services in production.

Related examples:

- [`examples/integrations/fastapi_chat_api.py`](../examples/integrations/fastapi_chat_api.py)
- [`examples/integrations/fastapi_streaming_api.py`](../examples/integrations/fastapi_streaming_api.py)
- [`examples/integrations/fastapi_gateway_api.py`](../examples/integrations/fastapi_gateway_api.py)
- [`examples/integrations/operations_hardening.py`](../examples/integrations/operations_hardening.py)

## Install

Install the SDK and the API integration extras:

```bash
pip install "zhivex-ai-sdk[api]"
```

For local work inside this repository, `make dev` installs every extra.

## Recommended Pattern

For production-facing API servers:

- authenticate every non-health route and fail closed when credentials are not configured
- bind authenticated identities to a tenant-owned data partition; never trust a tenant header by itself
- enforce request-body, field-length, concurrency, and rate limits before invoking a provider
- import supported APIs from `zhivex_ai`
- prefer the current tier-1 providers for stable production API paths: OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex, Qwen, Kimi/Moonshot, DeepSeek, Meta Model API, and vLLM
- for Meta Model API, pin Standard `muse-spark-1.2`; keep Contributor models and provider-native extensions behind an application-owned allowlist and privacy-tier policy
- validate request bodies with Pydantic
- pass `timeout_ms` explicitly from the API layer into SDK calls
- map SDK exceptions into stable HTTP error responses
- keep provider construction and fallback policy in one place
- put the SDK behind your own service layer before exposing it to clients

Start with the portable foundation or agent runtime. Workflow engines, protocol hosting, evaluation suites, packaged-skill distribution, and realtime are extension areas; add them only when the application has a concrete operational requirement and keep them behind an application-owned boundary.

Authenticate and authorize before constructing an agent or gateway request. Bind each credential to a server-owned tenant partition and provider/model policy; do not treat `X-Tenant-ID`, model IDs, tool names, or run IDs supplied by a client as authorization. Enforce request-body and field-size limits while the body is read, plus distributed rate/concurrency limits before provider work begins. The production FastAPI example demonstrates a fail-closed single-tenant bearer boundary and an in-process limiter; replace the limiter with a shared gateway or datastore implementation across replicas.

## Correlation IDs

Carry one application request ID through every boundary. Use stable field names so logs, traces, human approval UIs, and gateway dashboards can be joined.

| Field | Owner | Use |
| --- | --- | --- |
| `request_id` | application | inbound HTTP request, job, or user action |
| `session_id` | application or SDK session | conversation and checkpoint grouping |
| `run_id` | SDK agent runtime | one agent execution or resumed run |
| `gateway_attempt_id` | application log field | one gateway target attempt; derive from request ID, provider, model, target rank, and retry |
| `idempotency_key` | application | safe client/job retries for the same user action |

Put these IDs in agent metadata, gateway `on_attempt` logs, OpenTelemetry spans, approval records, and support tickets.

Create one application request id per inbound request and carry it through:

- HTTP logs
- agent `metadata`
- approval records
- trace exports
- run-store metadata

Use `idempotency_key` with `run_agent(...)` or `stream_agent(...)` when a user action can be retried by the client or job runner. Built-in stores claim the key atomically: the SDK returns the existing completed or in-progress run identity when the key already exists and does not start a second model loop. Custom production stores must implement atomic `claim_idempotency_key(...)`.

## Provider Error Normalization

Map SDK errors consistently at the API boundary. The examples in this repository use these HTTP statuses:

| Error | Meaning | Default HTTP status |
| --- | --- | --- |
| `ValidationError`, `ParseError` | invalid request or payload | `400` |
| `UnsupportedFeatureError` | unsupported request or disabled capability | `400` |
| `ProviderHTTPError(retryable=True)` | retryable upstream failure | `503` |
| `ProviderHTTPError(retryable=False)` | non-retryable upstream failure | `502` |
| `ProviderConnectionError` | upstream timeout when `timed_out`, otherwise unavailable upstream | `504` on timeout, `503` when retryable, otherwise `502` |
| `ProviderResponseError` | invalid upstream response | `502` |
| `ConfigurationError` | deployment/configuration failure | `500` |
| `AgentRunCancelled` | terminal cancelled job or conflict | application-defined |
| `AgentEventDeliveryError` | event-pipeline incident; inspect `durable_state_committed` before any retry | application-defined |
| `ToolExecutionOutcomeUnknown` | manual/idempotency reconciliation before retry | application-defined |
| any unexpected exception | internal failure | `500` |

Every SDK error derives from `ZhivexAIError`. Agent limit, tool and evaluation argument failures also remain `RuntimeError` or `ValueError` instances; map them explicitly when an endpoint expects them, because they otherwise fall through to the unexpected-exception case.

`examples/integrations/fastapi_chat_api.py` shows the `ProviderConnectionError` and `ProviderResponseError` mapping.

This keeps the public API stable even when upstream providers return provider-specific response shapes or status codes.

If you need a pass-through proxy instead of an application API, you can expose upstream status codes directly. For most product APIs, the safer default is to normalize them.

Do not return raw provider response bodies to end users. UI message streams send a generic error message by default. Log redacted provider error details with request ID and provider/model metadata.

## Timeouts

The examples default to `30_000 ms` and pass that timeout into SDK calls. That gives the API layer one place to define request budgets.

For production services, prefer:

- one timeout budget per endpoint
- shorter timeouts for interactive chat routes
- longer timeouts only for explicitly long-running operations

`timeout_ms` remains the timeout passed to individual model calls. Use `total_timeout_ms=30_000` on foundation or agent APIs for an endpoint-wide monotonic budget, including tools and retry waits. Configure `GatewayConfig(total_timeout_ms=30_000)` to share that budget across fallback targets. Nested operations inherit the remaining budget and cannot extend it. Set `retry_jitter=0.2` when distributing retry waits; the gateway preserves its linear backoff and adapters preserve exponential backoff by default. Both respect provider `Retry-After`.

Budget expiry cancels awaited work and raises `TimeoutError`. Closing streams still requires the ownership pattern below. Cancellation cannot roll back an external side effect; reconcile using the tool idempotency key before retrying a write.

Set endpoint-level timeout budgets in the API layer and pass them into `run_agent(...)`, `stream_agent(...)`, or the underlying model calls. Treat provider retries as upstream resilience, not as a substitute for API request budgets.

## Retry And Backoff

Provider adapters normalize HTTP failures into `ProviderHTTPError` where possible. `retryable` is true for transient statuses such as 408, 429, and 5xx unless the provider adapter overrides it. `retry_after_ms` is parsed from `Retry-After` headers when available.

Passing `max_retries` to a generation call retries retryable `ProviderHTTPError` and `ProviderConnectionError` failures. Automatic waits are capped at 60 seconds. If `Retry-After` asks for longer, the call raises at once and the gateway moves to its next target; the error keeps the full `retry_after_ms` so a job queue can reschedule the work.

`ProviderConnectionError` covers failures in transit. `retryable` is true when the connection could not be opened or was dropped. Read and write timeouts set `timed_out=True` and `retryable=False`, because the provider may still be processing the request. `ProviderResponseError` covers response bodies that cannot be decoded and is never retried. Both remain catchable as the original `httpx` exception or `json.JSONDecodeError`. Custom `fetch` implementations can raise `ProviderConnectionError` to opt into the same retries.

Recommended pattern:

- keep an endpoint-level timeout budget in the application
- use bounded retries with backoff for provider calls and gateway fallbacks
- honor `retry_after_ms` when present
- do not retry validation errors, unsupported feature errors, auth failures, or policy denials
- do not automatically retry `ToolExecutionOutcomeUnknown`; reconcile the downstream operation by `ToolExecutionContext.idempotency_key` first
- make user actions idempotent before enabling client or worker retries

Gateway routing exposes `max_retries`, `retry_backoff_ms`, `retryable`, `retry`, and target rank through `GatewayConfig(on_attempt=...)`.

Gateway calls expose `max_retries`, `retry_backoff_ms`, retry number, target rank, and retryability through `GatewayConfig(on_attempt=...)`. Pair gateway retries with an application idempotency key when the user action can be submitted more than once.

## Circuit Breakers

Use `create_circuit_breaker_middleware(...)` around expensive or flaky model calls. Record state transitions with provider, model, request ID, status, and failure count.

One breaker instance can wrap several models. It keeps separate state for each provider and model and covers both generated and streamed calls. An open circuit raises `CircuitBreakerOpenError`, a `ZhivexAIError` that also subclasses `RuntimeError` and reports `retry_after_ms`.

Circuit breakers should protect:

- provider outages
- repeated gateway target failures
- model deployments with intermittent capacity
- downstream services called by tools

Keep the breaker threshold low enough to reduce cascading failures but high enough to avoid opening on a single isolated user error.

## Streaming

The SDK already exposes transport helpers that map cleanly to FastAPI:

- `to_text_stream_response(...)` for plain text streaming
- `to_ui_message_stream_response(...)` for SSE-style UI message streams

The streaming example adapts those helpers into `fastapi.responses.StreamingResponse` so the API layer stays thin.

`stream_text(...)` returns before the provider responds. `to_text_stream(...)` and the body of `to_text_stream_response(...)` raise the original error when a text, object, agent or gateway stream fails. The example waits for the first chunk inside the handler, so an early failure becomes an HTTP error. A later failure aborts the connection. Use `to_ui_message_stream_response(...)` when clients need an in-band error event.

`to_sse_stream(result.event_stream())` encodes error events with the exception class and a generic `message`, plus `status` and `retryable` for `ProviderHTTPError` and `retryable` for `ProviderConnectionError` and `ProviderResponseError`. Log the full error on the server through `collect()` or `on_event`.

A provider stream that ends without its terminal event raises `ParseError`. Adapters that already rejected truncated streams keep their earlier error types.

UI stream error chunks contain a generic message. To log the cause and choose what clients see, pass `error_mapper`:

```python
def client_error(error):
    logger.error("stream failed", exc_info=error)
    return "The assistant is unavailable. Try again."

response = to_ui_message_stream_response(result, error_mapper=client_error)
```

### Client-supplied UI messages

Parse request bodies with `parse_ui_message_request(...)` and map `ParseError` to HTTP 400. The parser rejects `system` messages, so add instructions on the server. Clients can still forge `assistant` and `tool` history, `provider-data` parts and `provider_metadata`. For untrusted clients, store history on the server, accept only `allowed_roles=["user"]`, and check the part types you expect.

### Stream and HTTP shutdown

For request-owned streams, use `async with stream_text(..., stream_buffer_size=4096) as result`, or call `await result.aclose()` in the response generator's `finally` block. Closing only `result.text_stream()` or `result.event_stream()` does not stop shared production. The same explicit ownership applies to `stream_object` and `stream_agent`. Finite retention bounds event count; enforce model token/output limits separately. Consumers falling behind the retained history receive `ValidationError`; use durable application storage for unlimited replay.

Set `GatewayConfig(stream_buffer_size=4096, adapters=adapters)` to bound gateway replay. Individual streams can override that value. JSON snapshots are reconstructed per reader. See [stream retention](GATEWAY.md#stream-retention).

For agent streams, set `Agent(trace_event_limit=4096, ...)` to limit the trace and inherit a finite stream buffer when `stream_buffer_size` is omitted. `trace.events` remains a list, and `trace.events_dropped` records evicted events. An explicit stream buffer can override event replay retention independently. Export events incrementally through the existing observer/emit hooks if full history is required. Event limits do not bound full response text, messages, artifacts or payload bytes; combine them with model output and run limits.

Initialize PostgreSQL memory, checkpoint and run stores in the application lifespan with `await store.initialize()`, then call `await store.close()` on shutdown. `async with store` initializes and closes an owned pool; injected `pool=` remains application-owned. Pool sizes are configurable through `pool_min_size` and `pool_max_size`; the default is 1–5 per store, so share an application pool when using multiple stores. Schema setup runs once per store instance, with transactional schema locking between instances.

SQLite run operations execute their entire transaction in a worker thread. Use `await SQLiteAgentRunStore.open(path)` for asynchronous construction/migration; instantiate the legacy constructor before entering the request loop. Worker-thread cancellation does not roll back a transaction already executing: reload the persisted revision or claim before deciding whether to retry.

For reusable connections, own one `HTTPTransport` per application lifespan and event loop, pass it through provider `fetch=`, and close it after in-flight streams end. An injected httpx client is borrowed. Without an owned transport, `await aclose_default_clients()` closes the current loop's default pool during application shutdown. Request timeouts are applied independently on each request while sharing that pool.

## Gateway APIs

When you want fallback routing in the API layer:

- create the gateway once at request time or through a dependency
- keep primary and fallback targets explicit
- return the selected provider and model in the JSON response
- treat routing as application policy, not client policy
- provide reviewed provider/model rates when setting `max_cost_per_1k_tokens`; unknown or invalid pricing is skipped fail-closed

The gateway example uses OpenAI as primary and Anthropic as fallback, but the pattern is the same for any supported provider set. DeepSeek can participate through `create_deepseek()`; gateway vision requests skip targets that do not accept images rather than dropping image inputs.

Use `GatewayConfig.model_costs_per_1k_tokens` or a reviewed `model_catalog` for budgeted routes. A configured catalog also drives fallback scoring without model-name heuristics and exposes recommendation, capability, lifecycle, source-backed price, and effective-window evidence in `result.route_decision.target_evidence`. Retired and non-language catalog targets are skipped before provider invocation. The provider-only pricing map is a deprecated compatibility fallback and cannot represent price differences between models. `ModelPricing` preserves published input/output rates per million tokens; the gateway converts the highest known rate conservatively to a per-1,000 routing ceiling and treats expired prices as unknown. Regional/tiered prices and refresh policy remain application responsibilities; this does not calculate the final provider invoice.

For direct Anthropic Opus 5 routes, use the fixed `claude-opus-5` ID and let adaptive thinking remain the default unless the endpoint deliberately selects a supported effort. Do not configure non-default sampling, assistant prefill, server-side Web Fetch, or Priority Tier for this model. Keep Bedrock routing separate because the [Bedrock adapter](providers/bedrock.md) remains Experimental.

For the strongest compatibility story, prefer tier-1 providers for the API paths you want to treat as part of your long-term contract.

For DeepSeek-backed APIs, pin a current V4 model ID and let the adapter own thinking/tool compatibility. Do not expose arbitrary `provider_options` to clients, and keep Stable routes within the text contract. Image input, files, audio tools and Responses hosted tools are Beta DeepSeek extensions; embeddings and moderation are outside this SDK's DeepSeek contract.

For vLLM-backed APIs, keep the app contract tied to SDK primitives rather than vLLM custom endpoints. Text, streaming, structured output/tools, embeddings, transcription, and realtime ASR are supported through the OpenAI-compatible server when the served model/task supports them; custom endpoints such as tokenize, rerank, classify, and score should stay behind app-owned code if needed.

For direct Meta Model API routes, the tier-1 Stable boundary is `create_meta()` with Standard `muse-spark-1.2` for portable text, streaming, structured output, callable tools, agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`. That retrieval path injects bounded `PortableDocument` text into Chat Completions; it does not call Meta Files, hosted search, or raw Responses. Keep `tool_choice` on `auto` and validate tool arguments in the application. Contributor models, hosted-tool helpers, Files, raw Responses/continuation, hosted tools, and multimodal/native extras remain Beta and require an explicit application policy. Do not route embeddings, speech output, or grounding to Meta through this SDK. Transcription, Realtime, image generation, and video generation are Beta native features. Contract support does not become release certification until the exact provider, model, operation set, built artifact, and source revision have matching recorded evidence.

For production gateway routes, set `GatewayConfig(fail_on_missing_adapter=True)` when every configured provider target is expected to have an adapter at startup. This prevents an accidentally missing primary adapter from being hidden by a successful fallback. Skipped targets now emit `on_attempt` payloads, so missing adapters, capability skips, vision skips, and cost-budget skips can be correlated with request logs.

Gateway routes do not fall back on provider refusals by default. A result with `finish_reason="refusal"` or `"content-filter"` is recorded as an attempt and returned from the selected target; set `GatewayConfig(fallback_on_refusal=True)` when an application should explicitly retry refusals on fallback targets.

## Catalog Pricing

Application-owned `ModelCatalog` construction, lookup and metadata types are Stable. Pin reviewed entries and effective pricing windows for production routing. The maintained `default_model_catalog` snapshot and provider capability discovery remain Beta; metadata does not establish live certification.

Run `make catalog-freshness-check` to detect prices expiring within 30 days without a scheduled successor. `make catalog-drift-check` compares the bundled catalog with upstream sources; see [upstream drift checks](providers/catalog-refresh.md#upstream-drift-checks). Use `price.for_date()` for the active window. Set `next_pricing` for a published rate starting the next day. The gateway resolves the window on each route decision. The command exits nonzero for upcoming or expired prices; `--as-of YYYY-MM-DD` makes audits reproducible. Add `--retirements` to list models whose `retirement_date` is near or has passed. It does not fetch or invent replacement prices. Tiered routes such as `gpt-6-astra` use their highest token rate for routing. DeepSeek entries use peak rates. Per-minute, per-image and per-request rates never feed token-based routing, so a route with only unit rates counts as unknown cost. Configure reviewed application rates for unpriced regional routes before imposing a cost ceiling.

## Agent APIs

For agent-backed API servers, keep application policy outside the SDK:

- construct authenticated, tenant-scoped clients in the request/worker layer and pass them through `deps=`
- supply dependencies again when resuming a suspended run; they are intentionally not persisted
- use `output_type` for response-shape validation, while keeping regulated decisions and business policy in application-owned services
- keep lifecycle hooks bounded and redacted; use approval policy for authorization and `AgentObserver` for tracing
- use `idempotency_key` for retryable user actions
- attach memory/checkpoint stores when sessions need recovery
- attach run stores when you need replay, snapshots, cancellation records, or pending approvals
- keep human authorization, notification, and audit policy in application storage
- pass request ids through agent metadata and logs

The production agent example requires `ZHIVEX_AGENT_API_TOKEN`, `ZHIVEX_TENANT_ID`, and a server-owned `ZHIVEX_AGENT_MODEL`; it uses a fixed server-side Postgres table prefix, limits request bodies and Pydantic fields, and applies a small process-local rate limit. Put a distributed limiter at the API gateway when running more than one process or replica. Clients must send both `Authorization: Bearer ...` and the matching `X-Tenant-ID`; a user-controlled tenant header is not an authorization mechanism on its own, and clients do not select provider model IDs.

See [AGENTS.md](./AGENTS.md) for the full runtime guidance.

## Storage Defaults

Use Postgres for production memory and checkpoint persistence:

```python
from zhivex_ai import create_postgres_agent_memory_store, create_postgres_checkpoint_store

memory = create_postgres_agent_memory_store(dsn)
checkpoints = create_postgres_checkpoint_store(dsn)
```

Use run stores when you need idempotency, cancellation-tree records, replay, audit snapshots, or pending approvals. SQLite stores are Stable for single-host persistence; InMemory stores are Stable for process-local tests and demos. See [storage guarantees](./agents/durable-state.md#local-storage-guarantees).

Local agent run stores and memory/checkpoint factories have Stable contracts: InMemory for process-local tests/demos, SQLite for persistent files on a single host. Applications serialize session memory updates and reconcile external effects after failures. See [the storage guarantees](agents/durable-state.md#local-storage-guarantees).

## Approval Ownership

The SDK emits approval requests, applies `approval_policy`, and can persist suspended runs with pending approvals in the configured run store. Your application owns:

- the user/admin approval UI
- role checks
- audit records
- escalation and timeout policy

For synchronous policies, return an `ApprovalDecision` or bool from `approval_policy`. A tool marked `requires_approval=True` is denied when no policy is configured. For asynchronous HITL systems, return `ApprovalDecision.require_human(...)`, load the pending approval with `get_pending_agent_approvals(...)`, and call `resume_agent_run(...)` when the user responds. Built-in run stores claim that pending approval atomically before any tool execution; duplicate workers are rejected instead of repeating a side effect. Custom stores used for approval resume must implement the same atomic claim contract.

## Cost And Budgets

Persist provider, model, `run_id`, `session_id`, input tokens, output tokens, and total tokens when `TokenUsage` is available. Use those fields for app-owned billing and tenant reporting.

`input_tokens` and `output_tokens` are inclusive totals on every provider. The optional breakdown fields describe parts of those totals, so do not add them again:

| Field | Included in | Meaning |
| --- | --- | --- |
| `cached_input_tokens` | `input_tokens` | Input read from a prompt cache |
| `cache_write_input_tokens` | `input_tokens` | Input written to a prompt cache |
| `reasoning_tokens` | `output_tokens` | Output spent on reasoning or thinking |

A breakdown field is `None` when the provider does not report it. Across multi-step runs, reported values are summed. `estimate_token_cost(...)` bills cached input at the normal input rate unless `TokenPricing` sets `cached_input_cost_per_1k_tokens` or `cache_write_input_cost_per_1k_tokens`.

Use `create_budget_guard(...)` and `create_safety_policy(...)` for agent-level ceilings. These budget guards can stop runaway runs before they become cost incidents:

- max steps
- max tool calls
- max tool errors
- max input, output, or total tokens

Token ceilings count cached input and reasoning tokens.

Budget guards check cumulative reported usage after each normalized model response and before further model or tool dispatch. Tool errors are checked as each local execution completes, including within a sequential batch. Direct handoffs retain the root budget. With `include_child_runs=True` (the default), local child and descendant runs in the same execution context share the counters; `False` excludes them from the parent's counters. Concurrent root invocations have independent counters even when they reuse one policy. The existing `RunLimits` step and tool-call ceilings remain in effect.

A final answer exactly at a token ceiling may complete; further dispatch stops when that ceiling is exhausted. A provider call or parallel child/tool already started can overshoot a limit before its usage or outcome becomes available. Missing usage and provider-internal execution cannot establish a hard token or monetary ceiling. Use provider output limits, bounded tool concurrency, timeouts, and application-owned persistent quotas as well. Counters cover the current invocation; they are not a durable billing ledger across separately resumed invocations.

Budget guards are runtime tripwires. They do not replace billing meters, prepaid balances, tenant quotas, or app-owned cost allocation.

## Concurrency And Cancellation

The SDK is async-first. Keep concurrency bounded per provider/model and give every production call a timeout budget. Tool implementations should accept cancellation from the worker or HTTP layer and avoid unbounded network calls.

Use one cooperative token for the active run tree and pair it with the durable operator action:

```python
from zhivex_ai import (
    AgentCancellationToken,
    AgentRunStartEvent,
    cancel_agent_run_tree,
    stream_agent,
)

token = AgentCancellationToken()
stream = stream_agent(agent=agent, prompt=prompt, cancellation_token=token)
async for event in stream.event_stream():
    if isinstance(event, AgentRunStartEvent):
        run_id = event.run_id
        break

# On disconnect, job revocation, or operator cancellation:
await cancel_agent_run_tree(
    agent.run_store,
    run_id,
    reason="request disconnected",
    cancellation_token=token,
)
```

The token interrupts cancellable provider/event waits and is propagated to `ToolExecutionContext`; tool code should call `context.raise_if_cancelled()` around its own long-running boundaries. A durable cancellation performed by another process is observed at runtime boundaries, while the local token provides immediate same-process signaling. Cancellation cannot stop an already-running synchronous callable in a worker thread or undo an external write.

For beta fan-out coordination, `run_agent_group(..., max_concurrency=..., timeout_ms=..., fail_fast=True)` bounds active members, applies a per-member timeout, and reports every member in input order. Use a stable group `idempotency_key` plus unique member names or explicit member keys; fail-fast cancellation still cannot prove that an external effect was rolled back.

Tool timeouts are an uncertainty boundary, not proof that an external action was rolled back. The SDK raises `ToolExecutionOutcomeUnknown` and stops the agent loop when a tool exceeds `ToolExecutionOptions.timeout_ms`. Use `ToolExecutionContext.idempotency_key` with the downstream service to reconcile the operation before retrying; Python cannot terminate a synchronous callable that is already running in a worker thread.

With parallel tools and `ToolExecutionOptions(stop_on_error=True)`, the first failure prevents queued tools from starting and cancels siblings still running. The same reconciliation guidance applies to those cancelled tools.

- set request and job timeouts before calling `run_agent(...)`, `stream_agent(...)`, `generate_text(...)`, or gateway calls
- propagate cancellation from HTTP disconnects or worker shutdowns
- keep tool implementations cooperative and timeout-aware
- use run stores when cancellation, replay, idempotency, pending approvals, or auditability matters
- stop new child dispatch, then use `cancel_agent_run_tree(...)` to mark the currently visible stored tree as cancelled and reconcile again after active workers settle

Stored cancellation records do not stop already-running provider calls or arbitrary app tools by themselves. Workers must check their own cancellation signals.

Use run stores when you need cancellation records, idempotency, replay, or auditability. Built-in stores cancel atomically and use state revisions so a late worker completion cannot overwrite `cancelled`. A store record alone does not terminate a thread or external side effect already in flight; workers and tools must still cooperate to stop promptly.

When an atomic stored cancellation beats a worker's final write, the worker raises `AgentRunCancelled` and does not replace the durable record with `completed` or `failed`. Treat it as a terminal cancelled job; inspect `run_id` and `reason` for reconciliation.

## Recovery

Use `resume_agent(...)` for session/checkpoint recovery. Use `resume_agent_run(...)` to continue a suspended run after a pending approval is approved or denied. For Stable durable workflow graphs, reconstruct the exact definition with the same persistent store, then use `resume_workflow(...)` for one suspended run or `fork_workflow(...)` for an auditable new lineage from a selected checkpoint. Migrate a non-terminal schema-v1 run explicitly with `migrate_workflow_run_checkpoint(...)` while workers are stopped. Re-entering a still-running idempotent graph fails closed; set `recover_running=True` only after lease/operator reconciliation proves the previous worker is gone.

Use `replay_agent_run(...)` to inspect the agent-state projection without re-running providers. Use workflow checkpoint history for authoritative graph recovery and routing decisions. Use `cancel_agent_run_tree(...)` to cancel the root and descendants visible while it traverses the agent run store. Each stored transition is atomic, but external effects and multi-record traversal are not a distributed transaction: stop new dispatch, use stable destination idempotency keys, and reconcile again after workers settle.

## Serverless And Workers

Serverless handlers fit short request/response generation, gateway calls, and small agent runs. Use durable workers for long-running agents, tool-heavy workflows, human approval handoffs, large file processing, and resumable jobs.

Serverless defaults:

- short endpoint timeout
- no in-memory run store for production state
- request-scoped provider clients
- trace/log export before returning

Worker defaults:

- durable run store, pending approval resume, and checkpoint store
- idempotency key per job
- cooperative cancellation
- bounded concurrency per provider/model
- dead-letter and retry policy owned by the queue

## Observability

Record:

- `run_id`
- `session_id`
- `agent.name`
- provider/model
- idempotency key
- request id
- approval ids
- tool names and permission tags

Use `create_otel_agent_observer(...)` for OpenTelemetry spans on agent runs and on `generate_text(..., observer=...)` or `stream_text(..., observer=...)` calls, and `create_agent_trace_artifact(...)` / `summarize_agent_trace(...)` for persisted run-state analysis.

See [OBSERVABILITY.md](./OBSERVABILITY.md) for the full telemetry contract.

## Protocol APIs

The SDK includes beta A2A v1, AG-UI, and Responses-compatible adapters. Use them behind the same production controls as any other public agent API:

- Resolve A2A skills and Responses `model` values to a server-owned allowlist of configured agents. Never construct providers from caller input.
- Authenticate before agent execution and derive tenant/task/thread/run ownership from the authenticated tenant and subject. A protocol ID, model alias, or tenant header is not authorization.
- Inject an official A2A task store, request-context builder/owner resolver, and queue manager for multi-process or durable deployments.
- Treat the Responses endpoint as a strict text/message create and stream subset. Optional GET/event replay exists only with an application-owned, tenant-scoped `ResponsesEventStore`; do not promise unsupported tool, background, retrieval, cancellation, or continuation endpoints.
- Resolve `HostedAgentRunOptions` from authenticated application state so sessions, dependencies, runtime, and idempotency never come from caller-controlled serialized objects.
- Use the official AG-UI encoder and keep UI state, resume/interrupt authorization, and reconnect persistence in the application.
- Apply request, field, concurrency, rate, provider-token, and output limits before public exposure. Redact protocol payloads and tool results in logs.
- Correlate external A2A task/context IDs, AG-UI thread/run IDs, or Responses IDs with the internal agent run ID and authenticated identity.

`create_agent_playground_app(...)` and `zhivex playground` are local development tools. The CLI refuses non-loopback binds; neither surface supplies authentication, TLS, distributed limits, tenant persistence, or approval UI. Do not deploy them as a public console.

See [PROTOCOLS.md](PROTOCOLS.md) for supported routes, extras, wire boundaries, and limitations.

## Workflow APIs

Durable workflow graphs were introduced in `0.15.0` and their SDK-owned core is Stable in `0.20.0`. Still expose them behind an application-owned API contract rather than returning SDK checkpoint objects directly; Stable API compatibility is not authentication, tenant isolation, retention policy, or a distributed transaction.

Recommended endpoint boundaries:

- A start endpoint validates the business request, supplies a server-owned workflow definition and idempotency key, and returns the workflow `run_id`, status, and an application status URL.
- A status endpoint loads the latest checkpoint through a tenant-scoped repository and returns an allowlisted projection. Workflow state, prompts, model output, interrupt payloads, and metadata may contain sensitive data.
- A resume endpoint authorizes the specific pending action and acknowledges the exact `interrupt_id` or agent `approval_id`. Do not treat possession of a run id as authorization.
- A fork endpoint is a privileged operation. Record the source run/checkpoint, caller, reason, state overrides, and new run id in the business audit log.
- A cancellation endpoint authorizes the specific run and records caller/reason before invoking cooperative `cancel_workflow(...)`.

Use a stable application idempotency key for start and fork requests. `WorkflowCheckpointStore.append(...)` protects checkpoint ordering with an expected sequence, but it does not make an external business write transactional with workflow progress. Side-effecting nodes must use destination-supported idempotency, an outbox, or explicit reconciliation/compensation.

Functional graph executors receive ephemeral `deps` plus a stable logical step idempotency key and may return only finite JSON durable results. Treat them like retryable activities: a database or API write must consume that key or use an outbox. Do not place credentials, clients, transactions, or authorization objects in `WorkflowFunctionResult`.

`InMemoryWorkflowCheckpointStore` and `InMemoryWorkflowLeaseManager` are suitable only for tests and one-process demos. SQLite survives local process reconstruction but is not the recommended shared boundary for multiple API replicas. Pair the optional Postgres checkpoint and lease managers, or application implementations of both protocols, for shared workers and run contention/expiry/takeover tests against the actual deployment database.

Reconstruct the same `WorkflowGraph` definition before resume or fork. The SDK rejects mismatched workflow names, definition versions, and definition digests. Supply runtime `deps` again; never place database clients, credentials, authorization objects, or other runtime dependencies into checkpoint state.

When upgrading a stored schema-v1 run, stop its workers and call `migrate_workflow_run_checkpoint(...)` before resuming it. The migration appends a schema-v2 checkpoint with a `workflow-checkpoint-schema-migrated` transition and auditable migration history under the same CAS sequence boundary. Concurrent writers fail with `WorkflowConflictError`; terminal v1 history remains readable and immutable. Migration does not change the graph definition or reconcile an external write whose outcome is unknown.

Idempotent re-entry does not take over a `running` workflow automatically. It fails closed unless `recover_running=True`. With a `WorkflowLeaseManager`, takeover succeeds only after lease expiry and increments a fencing token; without one, the operator must prove the previous worker is gone. Recovery records `workflow-recovered`, but external writes still require the logical step idempotency key, destination-supported fencing, or reconciliation.

The DBOS, Temporal, Prefect, and Restate adapter factories remain Beta and expose versioned callback request/outcome contracts only. They do not start those engines or certify their persistence, retry, signal, or worker behavior. Keep the real engine client and worker integration in the application layer and test it end to end.

See [WORKFLOWS.md](WORKFLOWS.md) for the complete Stable core and Beta named-engine boundary, and [`examples/agents/durable_graph_workflow.py`](../examples/agents/durable_graph_workflow.py) for an offline SQLite reconstruction/resume/fork example.

## Native Provider Extensions

Computer execution remains Experimental and application-owned. Use a separate
isolated session, review provider warnings, retain effect receipts, and reconcile
unknown outcomes before retrying. See [computer execution](COMPUTER_USE.md);
no production desktop driver is provided.

Keep managed OpenAI Agents and GPT-Live behind an application-owned API boundary. Use `provider.native.agent_sessions()` or `provider.native.live()`; never place a project API key in a browser. For WebRTC, the trusted backend calls `live().create(session=..., transport={"type": "webrtc", "sdp": offer})` and returns the provider's answer. Authorization, approval decisions, event persistence and reconciliation remain application responsibilities. These native create/input operations do not automatically retry, because delivery may already have caused work.

For Anthropic on-demand compaction, retain full history until the response contains a non-null signed block. Replace only the summarized prefix, preserve the block and signature exactly, and retain the same system/tools when replaying thinking. The SDK does not compact `Agent` memory automatically. See [the full guide](MODEL_REFRESH_2026_09_16.md).

For Google Gemini Enterprise Agent Platform (Vertex), prefer the optional `[vertex]`
extra and ADC for renewable service credentials. Explicit bearer tokens remain
caller-managed. API key Express Mode is useful for scoped inference verification;
it does not grant standard Cloud administrative permissions. See
[the Vertex guide](providers/vertex.md).

### Qwen LiveTranslate session ownership

For native Qwen speech translation, keep the account key on the server, consume events concurrently with input, and await `aclose()` to drain `session.finish` through `session.finished`. A timeout or provider error means the final segment is not confirmed; do not report success. Pace PCM input, enforce request budgets, and use application persistence for long transcripts. See [the native Beta guide](providers/qwen-live-translate.md).

### Multi-agent, voices and rerank (Beta)

Use the [September 30 refresh guide](MODEL_REFRESH_2026_09_30.md) before adopting OpenAI hosted multi-agent, [Claude 5.5](providers/anthropic-5-5.md), [Gemini Voices](providers/gemini-voices.md) or [Qwen rerank](providers/qwen-rerank.md). Keep provider-specific options on native paths. For stateless OpenAI continuation replay complete SDK messages, including opaque collaboration items; do not reconstruct history from final text alone. Only the root `final_answer` contributes normalized text, while client functions from subagents retain the application's existing execution/approval rules. Native hosted collaboration is provider-owned execution; local tool approvals do not govern provider-internal operations.

Voice replication requires explicit source and consent audio; stored voices require explicit deletion when no longer needed. Qwen rerank returns native document indices and scores, not embeddings. No credentialed release certification was added by this refresh.

## Release Evidence

For release candidates, run `make release-evidence` to write the local release gate output to `docs/releases/<version>-evidence.md`. Generated evidence replaces repository, home, temporary, and Python installation paths with portable placeholders. To repair an existing file without rerunning its gates, run `python scripts/collect_release_evidence.py --sanitize-existing --output <path>`. Treat live provider smoke as a separate environment-dependent record and list every skipped provider with its missing credential or model environment variable.

## Related Guides

- [AGENTS.md](./AGENTS.md)
- [GATEWAY.md](./GATEWAY.md)
- [OBSERVABILITY.md](./OBSERVABILITY.md)
- [PROTOCOLS.md](./PROTOCOLS.md)
- [SCOPE.md](./SCOPE.md)
- [SECURITY.md](../SECURITY.md) for secrets, data retention, MCP, hosted tools, file access, shell-like capabilities, and secure tool defaults
