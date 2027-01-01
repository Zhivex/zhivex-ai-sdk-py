# Production Operations

This guide is the operations runbook for services built on the Zhivex AI SDK.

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

## Circuit Breakers

Use `create_circuit_breaker_middleware(...)` around expensive or flaky model calls. Record state transitions with provider, model, request ID, status, and failure count.

One breaker instance can wrap several models. It keeps separate state for each provider and model and covers both generated and streamed calls. An open circuit raises `CircuitBreakerOpenError`, a `ZhivexAIError` that also subclasses `RuntimeError` and reports `retry_after_ms`.

Circuit breakers should protect:

- provider outages
- repeated gateway target failures
- model deployments with intermittent capacity
- downstream services called by tools

Keep the breaker threshold low enough to reduce cascading failures but high enough to avoid opening on a single isolated user error.

## Cost And Budgets

Use `TokenUsage` from model and agent results for cost reporting. Persist provider, model, input tokens, output tokens, total tokens, and run ID.

Use `create_budget_guard(...)` and `create_safety_policy(...)` for agent-level ceilings. These budget guards can stop runaway runs before they become cost incidents:

- max steps
- max tool calls
- max tool errors
- max input, output, or total tokens

Budget guards check cumulative reported usage after each normalized model response and before further model or tool dispatch. Tool errors are checked as each local execution completes, including within a sequential batch. Direct handoffs retain the root budget. With `include_child_runs=True` (the default), local child and descendant runs in the same execution context share the counters; `False` excludes them from the parent's counters. Concurrent root invocations have independent counters even when they reuse one policy. The existing `RunLimits` step and tool-call ceilings remain in effect.

A final answer exactly at a token ceiling may complete; further dispatch stops when that ceiling is exhausted. A provider call or parallel child/tool already started can overshoot a limit before its usage or outcome becomes available. Missing usage and provider-internal execution cannot establish a hard token or monetary ceiling. Use provider output limits, bounded tool concurrency, timeouts, and application-owned persistent quotas as well. Counters cover the current invocation; they are not a durable billing ledger across separately resumed invocations.

Budget guards are runtime tripwires. They do not replace billing meters, prepaid balances, tenant quotas, or app-owned cost allocation.

## Concurrency And Cancellation

The SDK is async-first. Production services should:

- set request and job timeouts before calling `run_agent(...)`, `stream_agent(...)`, `generate_text(...)`, or gateway calls
- propagate cancellation from HTTP disconnects or worker shutdowns
- keep tool implementations cooperative and timeout-aware
- use run stores when cancellation, replay, idempotency, pending approvals, or auditability matters
- stop new child dispatch, then use `cancel_agent_run_tree(...)` to mark the currently visible stored tree as cancelled and reconcile again after active workers settle

Stored cancellation records do not stop already-running provider calls or arbitrary app tools by themselves. Workers must check their own cancellation signals.

When an atomic stored cancellation beats a worker's final write, the worker raises `AgentRunCancelled` and does not replace the durable record with `completed` or `failed`. Treat it as a terminal cancelled job; inspect `run_id` and `reason` for reconciliation.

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

## Provider Error Normalization

Map SDK errors at your API boundary:

- `ValidationError` -> client error
- `UnsupportedFeatureError` -> client or configuration error
- `ConfigurationError` -> deployment/configuration error
- `AgentRunCancelled` -> terminal cancelled job or conflict response
- `AgentEventDeliveryError` -> event-pipeline incident; inspect `durable_state_committed` before any retry
- `ToolExecutionOutcomeUnknown` -> manual/idempotency reconciliation before retry
- `ProviderHTTPError(retryable=True)` -> retryable upstream error
- `ProviderHTTPError(retryable=False)` -> non-retryable upstream error
- `ProviderConnectionError` -> upstream timeout when `timed_out`, otherwise unavailable upstream
- `ProviderResponseError` -> invalid upstream response

Do not return raw provider response bodies to end users. UI message streams send a generic error message by default. Log redacted provider error details with request ID and provider/model metadata.

## Related Guides

- [PRODUCTION.md](./PRODUCTION.md)
- [OBSERVABILITY.md](./OBSERVABILITY.md)
- [../SECURITY.md](../SECURITY.md)
