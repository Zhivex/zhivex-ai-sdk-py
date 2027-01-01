# Production APIs

This guide shows the recommended starting point for exposing Zhivex AI SDK through an HTTP API.

Related examples:

- [`examples/integrations/fastapi_chat_api.py`](./examples/integrations/fastapi_chat_api.py)
- [`examples/integrations/fastapi_streaming_api.py`](./examples/integrations/fastapi_streaming_api.py)
- [`examples/integrations/fastapi_gateway_api.py`](./examples/integrations/fastapi_gateway_api.py)
- [docs/GATEWAY.md](./docs/GATEWAY.md)
- [docs/OBSERVABILITY.md](./docs/OBSERVABILITY.md)
- [docs/OPERATIONS.md](./docs/OPERATIONS.md)
- [docs/PROTOCOLS.md](./docs/PROTOCOLS.md)
- [SECURITY.md](./SECURITY.md)
- [docs/SCOPE.md](./docs/SCOPE.md)

## Install

Install the SDK and the API integration extras:

```bash
pip install "zhivex-ai-sdk[api]"
```

For local work inside this repository:

```bash
make dev
.venv/bin/python -m pip install fastapi uvicorn
```

Computer execution remains Experimental and application-owned. Use a separate
isolated session, review provider warnings, retain effect receipts, and reconcile
unknown outcomes before retrying. See [computer execution](docs/COMPUTER_USE.md);
no production desktop driver is provided.

## Recommended pattern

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

## Error mapping

The examples in this repository use the following default mapping:

- `ValidationError`, `ParseError`, `UnsupportedFeatureError` -> `400`
- `ProviderHTTPError` -> `503` when retryable, otherwise `502`
- `ProviderConnectionError` -> `504` on timeout, `503` when retryable, otherwise `502` (shown in `examples/integrations/fastapi_chat_api.py`)
- `ProviderResponseError` -> `502` (shown in the same example)
- `ConfigurationError` -> `500`
- any unexpected exception -> `500`

This keeps the public API stable even when upstream providers return provider-specific response shapes or status codes.

If you need a pass-through proxy instead of an application API, you can expose upstream status codes directly. For most product APIs, the safer default is to normalize them.

## Timeouts

The examples default to `30_000 ms` and pass that timeout into SDK calls. That gives the API layer one place to define request budgets.

For production services, prefer:

- one timeout budget per endpoint
- shorter timeouts for interactive chat routes
- longer timeouts only for explicitly long-running operations

`timeout_ms` remains the timeout passed to individual model calls. Use `total_timeout_ms=30_000` on foundation or agent APIs for an endpoint-wide monotonic budget, including tools and retry waits. Configure `GatewayConfig(total_timeout_ms=30_000)` to share that budget across fallback targets. Nested operations inherit the remaining budget and cannot extend it. Set `retry_jitter=0.2` when distributing retry waits; the gateway preserves its linear backoff and adapters preserve exponential backoff by default. Both respect provider `Retry-After`.

Budget expiry cancels awaited work and raises `TimeoutError`. Closing streams still requires the ownership pattern below. Cancellation cannot roll back an external side effect; reconcile using the tool idempotency key before retrying a write.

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

Set `GatewayConfig(stream_buffer_size=4096, adapters=adapters)` to bound gateway replay. Individual streams can override that value. JSON snapshots are reconstructed per reader. See [stream retention](docs/GATEWAY.md#stream-retention).

For agent streams, set `Agent(trace_event_limit=4096, ...)` to limit the trace and inherit a finite stream buffer when `stream_buffer_size` is omitted. `trace.events` remains a list, and `trace.events_dropped` records evicted events. An explicit stream buffer can override event replay retention independently. Export events incrementally through the existing observer/emit hooks if full history is required. Event limits do not bound full response text, messages, artifacts or payload bytes; combine them with model output and run limits.

Initialize PostgreSQL memory, checkpoint and run stores in the application lifespan with `await store.initialize()`, then call `await store.close()` on shutdown. `async with store` initializes and closes an owned pool; injected `pool=` remains application-owned. Pool sizes are configurable through `pool_min_size` and `pool_max_size`; the default is 1–5 per store, so share an application pool when using multiple stores. Schema setup runs once per store instance, with transactional schema locking between instances.

SQLite run operations execute their entire transaction in a worker thread. Use `await SQLiteAgentRunStore.open(path)` for asynchronous construction/migration; instantiate the legacy constructor before entering the request loop. Worker-thread cancellation does not roll back a transaction already executing: reload the persisted revision or claim before deciding whether to retry.

For reusable connections, own one `HTTPTransport` per application lifespan and event loop, pass it through provider `fetch=`, and close it after in-flight streams end. An injected httpx client is borrowed. Without an owned transport, `await aclose_default_clients()` closes the current loop's default pool during application shutdown. Request timeouts are applied independently on each request while sharing that pool.

Run `make catalog-freshness-check` to detect prices expiring within 30 days without a scheduled successor. `make catalog-drift-check` compares the bundled catalog with upstream sources; see [upstream drift checks](docs/providers/catalog-refresh.md#upstream-drift-checks). Use `price.for_date()` for the active window. Set `next_pricing` for a published rate starting the next day. The gateway resolves the window on each route decision. The command exits nonzero for upcoming or expired prices; `--as-of YYYY-MM-DD` makes audits reproducible. Add `--retirements` to list models whose `retirement_date` is near or has passed. It does not fetch or invent replacement prices. Tiered routes such as `gpt-6-astra` use their highest token rate for routing. DeepSeek entries use peak rates. Per-minute, per-image and per-request rates never feed token-based routing, so a route with only unit rates counts as unknown cost. Configure reviewed application rates for unpriced regional routes before imposing a cost ceiling.

## Gateway APIs

When you want fallback routing in the API layer:

- create the gateway once at request time or through a dependency
- keep primary and fallback targets explicit
- return the selected provider and model in the JSON response
- treat routing as application policy, not client policy
- provide reviewed provider/model rates when setting `max_cost_per_1k_tokens`; unknown or invalid pricing is skipped fail-closed

The gateway example uses OpenAI as primary and Anthropic as fallback, but the pattern is the same for any supported provider set. DeepSeek can participate in text-only routes through `create_deepseek()`; gateway vision requests skip it rather than dropping image inputs.

Use `GatewayConfig.model_costs_per_1k_tokens` or a reviewed `model_catalog` for budgeted routes. A configured catalog also drives fallback scoring without model-name heuristics and exposes recommendation, capability, lifecycle, source-backed price, and effective-window evidence in `result.route_decision.target_evidence`. Retired and non-language catalog targets are skipped before provider invocation. The provider-only pricing map is a deprecated compatibility fallback and cannot represent price differences between models. `ModelPricing` preserves published input/output rates per million tokens; the gateway converts the highest known rate conservatively to a per-1,000 routing ceiling and treats expired prices as unknown. Regional/tiered prices and refresh policy remain application responsibilities; this does not calculate the final provider invoice.

For direct Anthropic Opus 5 routes, use the fixed `claude-opus-5` ID and let adaptive thinking remain the default unless the endpoint deliberately selects a supported effort. Do not configure non-default sampling, assistant prefill, server-side Web Fetch, or Priority Tier for this model. Keep Bedrock routing separate because the [Bedrock adapter](docs/providers/bedrock.md) remains Experimental.

For the strongest compatibility story, prefer tier-1 providers for the API paths you want to treat as part of your long-term contract.

For DeepSeek-backed APIs, pin a current V4 model ID and let the adapter own thinking/tool compatibility. Do not expose arbitrary `provider_options` to clients, and do not route image, embedding, audio, moderation, or hosted-tool workloads to DeepSeek because those surfaces are outside this SDK's DeepSeek contract.

For vLLM-backed APIs, keep the app contract tied to SDK primitives rather than vLLM custom endpoints. Text, streaming, structured output/tools, embeddings, transcription, and realtime ASR are supported through the OpenAI-compatible server when the served model/task supports them; custom endpoints such as tokenize, rerank, classify, and score should stay behind app-owned code if needed.

For direct Meta Model API routes, the tier-1 Stable boundary is `create_meta()` with Standard `muse-spark-1.2` for portable text, streaming, structured output, callable tools, agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`. That retrieval path injects bounded `PortableDocument` text into Chat Completions; it does not call Meta Files, hosted search, or raw Responses. Keep `tool_choice` on `auto` and validate tool arguments in the application. Contributor models, hosted-tool helpers, Files, raw Responses/continuation, hosted tools, and multimodal/native extras remain Beta and require an explicit application policy. Do not route embeddings, speech output, transcription, grounding, Realtime, image generation, or video generation to Meta through this SDK. Contract support does not become release certification until the exact provider, model, operation set, built artifact, and source revision have matching recorded evidence.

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

See [docs/AGENTS.md](./docs/AGENTS.md) and [docs/PRODUCTION.md](./docs/PRODUCTION.md) for the full runtime and production guidance.

## Protocol APIs

The current `0.22.0` line includes beta A2A v1, AG-UI, and Responses-compatible adapters. Use them behind the same production controls as any other public agent API:

- Resolve A2A skills and Responses `model` values to a server-owned allowlist of configured agents. Never construct providers from caller input.
- Authenticate before agent execution and derive tenant/task/thread/run ownership from the authenticated tenant and subject. A protocol ID, model alias, or tenant header is not authorization.
- Inject an official A2A task store, request-context builder/owner resolver, and queue manager for multi-process or durable deployments.
- Treat the Responses endpoint as a strict text/message create and stream subset. Optional GET/event replay exists only with an application-owned, tenant-scoped `ResponsesEventStore`; do not promise unsupported tool, background, retrieval, cancellation, or continuation endpoints.
- Resolve `HostedAgentRunOptions` from authenticated application state so sessions, dependencies, runtime, and idempotency never come from caller-controlled serialized objects.
- Use the official AG-UI encoder and keep UI state, resume/interrupt authorization, and reconnect persistence in the application.
- Apply request, field, concurrency, rate, provider-token, and output limits before public exposure. Redact protocol payloads and tool results in logs.
- Correlate external A2A task/context IDs, AG-UI thread/run IDs, or Responses IDs with the internal agent run ID and authenticated identity.

`create_agent_playground_app(...)` and `zhivex playground` are local development tools. The CLI refuses non-loopback binds; neither surface supplies authentication, TLS, distributed limits, tenant persistence, or approval UI. Do not deploy them as a public console.

See [docs/PROTOCOLS.md](./docs/PROTOCOLS.md) for supported routes, extras, wire boundaries, and limitations.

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

See [docs/WORKFLOWS.md](./docs/WORKFLOWS.md) for the complete Stable core and Beta named-engine boundary, and [`examples/agents/durable_graph_workflow.py`](./examples/agents/durable_graph_workflow.py) for an offline SQLite reconstruction/resume/fork example.

The production agent example requires `ZHIVEX_AGENT_API_TOKEN`, `ZHIVEX_TENANT_ID`, and a server-owned `ZHIVEX_AGENT_MODEL`; it uses a fixed server-side Postgres table prefix, limits request bodies and Pydantic fields, and applies a small process-local rate limit. Put a distributed limiter at the API gateway when running more than one process or replica. Clients must send both `Authorization: Bearer ...` and the matching `X-Tenant-ID`; a user-controlled tenant header is not an authorization mechanism on its own, and clients do not select provider model IDs.

## Stable local storage and reviewed catalogs

Local agent run stores and memory/checkpoint factories have Stable contracts: InMemory for process-local tests/demos, SQLite for persistent files on a single host. Applications serialize session memory updates and reconcile external effects after failures. See [the storage guarantees](./docs/agents/durable-state.md#local-storage-guarantees).

Application-owned `ModelCatalog` construction, lookup and metadata types are Stable. Pin reviewed entries and effective pricing windows for production routing. The maintained `default_model_catalog` snapshot and provider capability discovery remain Beta; metadata does not establish live certification.

## Native September extensions

Keep managed OpenAI Agents and GPT-Live behind an application-owned API boundary. Use `provider.native.agent_sessions()` or `provider.native.live()`; never place a project API key in a browser. For WebRTC, the trusted backend calls `live().create(session=..., transport={"type": "webrtc", "sdp": offer})` and returns the provider's answer. Authorization, approval decisions, event persistence and reconciliation remain application responsibilities. These native create/input operations do not automatically retry, because delivery may already have caused work.

For Anthropic on-demand compaction, retain full history until the response contains a non-null signed block. Replace only the summarized prefix, preserve the block and signature exactly, and retain the same system/tools when replaying thinking. The SDK does not compact `Agent` memory automatically. See [the full guide](docs/MODEL_REFRESH_2026_09_16.md).

For Google Gemini Enterprise Agent Platform (Vertex), prefer the optional `[vertex]`
extra and ADC for renewable service credentials. Explicit bearer tokens remain
caller-managed. API key Express Mode is useful for scoped inference verification;
it does not grant standard Cloud administrative permissions. See
[the Vertex guide](./docs/providers/vertex.md).

## Qwen LiveTranslate session ownership

For native Qwen speech translation, keep the account key on the server, consume events concurrently with input, and await `aclose()` to drain `session.finish` through `session.finished`. A timeout or provider error means the final segment is not confirmed; do not report success. Pace PCM input, enforce request budgets, and use application persistence for long transcripts. See [the native Beta guide](docs/providers/qwen-live-translate.md).

## Latest native provider extensions (Beta)

Use the [September 30 refresh guide](docs/MODEL_REFRESH_2026_09_30.md) before adopting OpenAI hosted multi-agent, [Claude 5.5](docs/providers/anthropic-5-5.md), [Gemini Voices](docs/providers/gemini-voices.md) or [Qwen rerank](docs/providers/qwen-rerank.md). Keep provider-specific options on native paths. For stateless OpenAI continuation replay complete SDK messages, including opaque collaboration items; do not reconstruct history from final text alone. Only the root `final_answer` contributes normalized text, while client functions from subagents retain the application's existing execution/approval rules. Native hosted collaboration is provider-owned execution; local tool approvals do not govern provider-internal operations.

Voice replication requires explicit source and consent audio; stored voices require explicit deletion when no longer needed. Qwen rerank returns native document indices and scores, not embeddings. No credentialed release certification was added by this refresh.
