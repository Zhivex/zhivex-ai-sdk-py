# Observability

This guide covers the operational observability hooks in Zhivex AI SDK and the recommended way to use them in production services.

Related examples:

- `examples/integrations/observability.py`
- `examples/integrations/operations_hardening.py`
- [../PRODUCTION_APIS.md](../PRODUCTION_APIS.md)
- [../STABILITY.md](../STABILITY.md)
- [AGENTS.md](./AGENTS.md)
- [OPERATIONS.md](./OPERATIONS.md)

## Install

```bash
pip install "zhivex-ai-sdk[otel]"
```

For local repo work:

```bash
make dev
```

For Experimental computer execution, log call/run/session IDs and approval/effect
receipts rather than raw transcripts: screenshots and typed text can contain
secrets. An unknown outcome is not a retry instruction. See
[computer execution](COMPUTER_USE.md).

## Foundation Telemetry

`create_telemetry_middleware(...)` emits lifecycle events around generated and streamed model calls. For streams, latency covers the whole stream and `output` is the aggregated result. The event payload includes model identity, input, start time, finish time, latency, output, or error.

The telemetry middleware is a Beta API. It is suitable for evaluated production adoption behind an application-owned observability boundary, but its exact event ergonomics may change between minor releases with changelog coverage.

Recommended log fields:

- `request_id` from your HTTP or worker layer
- provider and model ID
- event type
- latency
- finish reason or exception class

Do not log raw prompts, tool inputs, provider payloads, or response bodies unless your application has redacted and classified them.

### Generation spans

Pass an observer to trace one `generate_text(...)`, `stream_text(...)`, `generate_object(...)` or `stream_object(...)` call, including all of its tool steps:

```python
from zhivex_ai import create_otel_agent_observer, generate_text, stream_text

observer = create_otel_agent_observer(tracer_name="zhivex_ai.generation")
result = await generate_text(model=model, prompt="Hello", observer=observer)

async with stream_text(model=model, prompt="Hello", observer=observer) as stream:
    result = await stream.collect()
```

The `zhivex.generate_text`, `zhivex.stream_text`, `zhivex.generate_object` and `zhivex.stream_object` spans record provider, model, duration, status, finish reason and token usage. Structured output spans fail when the response is not valid JSON or does not match the schema. Failures record only the exception class. The span is current while the provider and tools run, so spans they create become its children. A stream span ends when generation finishes, fails or is cancelled. Observer failures are ignored. Tracing is off unless `observer` is given; agent runs keep their own `zhivex.agent.*` spans. Put request and session IDs on a parent application span.

## Retained agent events

`Agent(trace_event_limit=4096, ...)` retains only the latest trace events and supplies the default agent stream replay limit. `trace.events_dropped` reports evictions; run IDs, session IDs and event payloads retain their existing shapes. Stream consumers exceeding retained history fail explicitly. Export complete histories incrementally through observer/emit hooks; a retained trace is not an audit archive. Final text/messages and individual payload sizes require their own application limits.

### Collecting events in memory

The Beta `create_agent_trace_collector(...)` groups agent events by run. Pass it as `emit` to `AgentRuntime.run(...)`, where concurrent runs stay separate, or feed it the events of one stream:

```python
collector = create_agent_trace_collector(max_runs=100, max_events_per_run=4096)
async with stream_agent(agent=agent, prompt="Hello") as stream:
    async for event in stream.event_stream():
        await collector(event)
    result = await stream.collect()
events = collector.get_events(result.run_id)
```

Most events have no `run_id`. Outside `AgentRuntime.run(...)`, the collector assigns them to the latest run it saw, so use one collector per concurrent stream or pin a group with `run_id=`. Events seen before any run go to `"unknown"`. The oldest events and least recently used runs are evicted at the limits, and `events_dropped` counts them. `None` disables a limit. Collected events contain raw prompts, text and tool payloads.

## OpenTelemetry

Install the optional extra when exporting OpenTelemetry spans:

```bash
pip install "zhivex-ai-sdk[otel]"
```

Use `create_otel_agent_observer(...)` to connect agent runs, guardrails, tools, handoffs, summaries, and errors to your tracer. Your service should set resource attributes such as service name, deployment environment, tenant, and region through the OpenTelemetry SDK. The SDK-level observer should receive already-approved metadata, not secrets.

Per-tool guardrail events use the existing `guardrail` event with `scope="tool"`, `tool_name`, `tool_stage`, and whether a replacement occurred. They intentionally omit tool input, tool output, runtime dependencies, and underlying policy exception details; keep any additional guardrail metadata low-cardinality and non-sensitive.

`create_otel_agent_observer(...)` and its concrete observer type are Beta. Keep exporter configuration and your durable telemetry schema application-owned rather than treating SDK span names or attributes as an independently stable storage contract.

Recommended span attributes:

- `request_id`
- `session_id`
- `run_id`
- `agent.name`
- provider and model
- idempotency key
- tool name and permission tags
- approval ID when a tool waits for human review

## Gateway Attempts

For catalog pricing, `target_evidence` reports the source URL and inclusive `pricing_effective_from` and `pricing_effective_until` of the window selected at routing time. An open-ended successor has no end date. The cost is a conservative rate per 1,000 tokens.

Streaming attempt latency covers the provider stream through completion or failure. Once the gateway publishes an event, it keeps that route for the rest of the stream. The consumer may receive chunks before the terminal attempt callback. Closing an active stream records `errorType="cancelled"`.

After a stream cancellation or deadline, the gateway waits up to 100 ms for the asynchronous attempt observer during cleanup. Use a local queue for telemetry that needs a longer delivery window.

`GatewayConfig(on_attempt=...)` emits exactly one terminal payload per executed retry or skipped target. Every payload has `phase="finished"`, `terminal=True`, a locally deterministic `attemptId="{targetRank}:{retry}"`, provider, model, success status, provider latency, retryability, retry number, target rank, typed `errorType`, sanitized error text, and a machine-readable `reason`. Combine `attemptId` with the application request ID; it is not globally unique by itself.

Executed attempts report at least one millisecond and exclude observer execution time; targets skipped before provider invocation report zero. Success uses `ok=True`. Timeout, refusal, transport/provider errors, and policy skips use `ok=False`; refusals remain failed attempts even when the gateway returns the refusal response because fallback is disabled. Policy skips/refusals use `missing_adapter`, `model_unavailable`, `unsupported_api_surface`, `vision_unsupported`, `capability_mismatch`, `cost_unknown`, `cost_exceeds_budget`, or `provider_refusal`; ordinary executions and transport/provider failures use `reason=None`. Use `errorType` and `reason` for metrics and the redacted error text only for human diagnosis.

Both synchronous and asynchronous observers are supported. Observer exceptions are non-authoritative and do not change the provider result or trigger retries. Wrap the observer in application-owned delivery/error monitoring if telemetry loss must be alerted. The SDK does not emit a gateway start event; emit one at the application boundary when required.

Standardize gateway attempt logs with:

- `request_id`
- `gateway_attempt_id`
- provider and model
- target rank
- retry number
- success status
- retryable status
- policy-skip reason
- latency
- redacted error class or message

## Agent Tracing

`create_otel_agent_observer(...)` connects the agent runtime to an OpenTelemetry tracer for agent runs, guardrails, tools, and handoffs.

Useful correlation fields:

- `request_id`
- `run.id`
- `session.id`
- `agent.name`
- provider and model

Use `create_agent_trace_artifact(...)`, `summarize_agent_trace(...)`, and `replay_agent_run(...)` for persisted run-state analysis without re-running providers. Artifacts record `tool_errors`, so a summary of an artifact matches a summary of the run state. For artifacts saved without that field, each failed step that called tools counts as one tool error.

## Durable Workflow Transitions

`WorkflowGraph` records an append-only `WorkflowCheckpoint` for every durable transition. Use checkpoint history as the workflow audit timeline and `WorkflowRunResult.state_snapshot` as the compatibility projection into existing agent replay/trace tooling.

Recommended workflow correlation fields:

- workflow `run_id`, name, `definition_version`, and definition digest
- checkpoint id and monotonically increasing sequence
- transition type and timestamp
- node name, node status, and logical attempt
- logical step idempotency key and child agent run id
- interrupt id and phase, without its raw payload
- source run/checkpoint ids for forks
- request, session, tenant, and trace ids supplied by the application
- adapter backend and executor reference when a callback adapter is used
- execution-lease owner reference and monotonic fencing token, never the secret lease token

Alert on repeated sequence conflicts, definition mismatch, exhausted step retries, long-lived suspended runs, repeated recovery of a `running` node, and forks without an application audit reason. A checkpoint append confirms orchestration progress; it does not prove that an external side effect committed. Correlate destination idempotency/reconciliation evidence separately.

The runtime agent observer emits `zhivex.agent.run`, `zhivex.agent.model`,
`zhivex.agent.tool`, and `zhivex.agent.handoff` spans with safe identity,
status, duration, finish-reason, and token-usage attributes. Trace artifacts and
summaries also expose `started_at_ms`, `finished_at_ms`, and `duration_ms` when
the persisted state contains both timestamps. Applications should add tenant,
request, and business correlation at their boundary without adding prompt or
tool payload content.

Do not export full checkpoint state, node output, resume values, adapter envelopes, or interrupt payloads as span attributes. These fields can contain prompts, model output, approval data, and regulated business records.

## Protocol Correlation

A2A, AG-UI, and Responses identifiers are external transport identifiers. Correlate them with the authenticated application identity and internal agent run; do not use them as authorization tokens.

Recommended fields:

- protocol and route/binding
- authenticated tenant and subject identifiers or irreversible references
- A2A task/context IDs, AG-UI thread/run IDs, or Responses response/item IDs
- internal agent `run_id`, `session_id`, and agent/model alias
- provider and provider model from server configuration
- request size, duration, terminal status, and normalized error class

Keep prompts, AG-UI state/forwarded props, A2A message parts/artifacts, Responses input/output, and tool arguments/results out of default span attributes. If content logging is explicitly approved, apply DLP/redaction and the deployment's retention policy before export.

## Hooks, Middleware, And Events

These extension surfaces have distinct responsibilities:

- `AgentHooks` observes in-process agent, physical model-call, tool, approval, handoff, and error lifecycle points.
- `AgentMiddleware` wraps a complete root run and can enforce application boundaries or return an application cache hit.
- foundation `wrap_language_model(...)` / generation middleware decorates a model independently of the agent runtime.
- `AgentObserver` creates operational spans.
- `AgentEvent` remains the ordered event-stream and trace-history contract.

Do not use a lifecycle hook as an authorization policy or durable event sink. Approval policy remains authoritative, and event delivery should be reconciled by `run_id`. Hook payloads can contain prompts, tool inputs, outputs, and the in-process dependency object; apply the same redaction rules as model telemetry and never stringify or export `context.deps`.

## Operating Pattern

For production services:

- log one `request_id` per inbound request
- propagate `session_id`, `run_id`, and `gateway_attempt_id` when available
- keep provider/model on every model-level event
- log gateway attempts separately from final responses
- treat SDK validation errors as application errors
- preserve retryability so alerts distinguish bad requests from upstream instability
- record `ProviderHTTPError.retryable` and `ProviderHTTPError.retry_after_ms`
- record `TokenUsage` counts; `gen_ai.usage.input_tokens` includes cached input and `gen_ai.usage.output_tokens` includes reasoning
- record `ProviderConnectionError.retryable` and `ProviderConnectionError.timed_out`
- emit cost fields from `TokenUsage` where available
- redact prompts, tool inputs, provider payloads, traces, and error bodies according to application policy

## Verified OTLP recipe (HU16)

[The recipe](../examples/observability/otlp_recipe.py) exercises synthetic generation,
gateway fallback, agent suspension and resume under one application request trace.
The standard OTLP Collector fans out to Jaeger and Tempo; no vendor SDK enters the
runtime. Versions are pinned in `examples/observability/compose.yaml`.

```bash
docker compose -p zhivex-observability -f examples/observability/compose.yaml up -d
python -m pip install 'zhivex-ai-sdk[otel]' opentelemetry-exporter-otlp-proto-http
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:14318/v1/traces python examples/observability/otlp_recipe.py > /tmp/trace-receipt.json
python scripts/verify_otlp.py --receipt /tmp/trace-receipt.json --output /tmp/otlp.json
docker compose -p zhivex-observability -f examples/observability/compose.yaml down
```

This redaction behavior is in the published package.
The verifier requires the same trace in both backends. The loopback services are
synthetic test infrastructure, not a production deployment. Backend auth, TLS,
retention, exporter delivery monitoring and resource identity are application-owned.
See the primary [Jaeger setup](https://www.jaegertracing.io/docs/2.20/getting-started/)
and [Tempo Collector guide](https://grafana.com/docs/tempo/latest/set-up-for-tracing/instrument-send/set-up-collector/otel-collector/).

The Beta observer now exports only allowlisted attributes and exception class;
it omits raw exception messages, stack traces, arbitrary metadata and idempotency
keys. Caller-supplied names/IDs must already be approved and non-sensitive. Strings
longer than 128 characters are dropped. `gen_ai.response.finish_reasons` is the only list attribute and keeps at most 16 reasons. Request correlation belongs on a parent
application span; run/session identifiers belong on spans, never metric labels.
The in-memory metric regression permits only operation (generation/gateway/agent)
and outcome (ok/error): at most six combinations. The example's meter has no
exporter: configure a standard metrics reader separately if metrics are needed.

Sampling is explicit and parent-based; this synthetic recipe samples 100% to make
receipt testable. Select a smaller trace ratio and attribute limits for production.
No exporter is configured merely by importing the SDK. Approval tool execution
currently occurs before the continuation runtime span; this recipe claims run/model
correlation, not a dedicated resumed-tool span. Cross-process correlation requires
the application to persist an approved trace context and restore/link it on resume.

## Native session and model-refresh evidence

GPT-Live uses cumulative `usage.seconds` snapshots; never sum them as deltas. Backend Responses token usage is separate. Only a `session.closed` event confirms finalization; `aclose()` merely releases the transport. Retain `started.session.id`, final reason and sanitized usage through an application-owned observer. Raw native events can contain prompts, tool results or secrets and must not be logged wholesale.

OpenAI managed Agents session IDs are distinct from Zhivex `run_id`/`session_id`. Preserve the mapping in application state and recover via session retrieval and saved items after disconnection: the event stream does not replay missed events. DeepSeek telemetry preserves the caller's requested ID even when upstream serves a legacy Flash ID with V4.1. Old recorded evidence cannot certify that new behavior.

## GPT-Live correlation

Correlate the provider session ID and client delegation ID with the backend idempotency key `gpt-live:<session-id>:<delegation-id>` and Agent run ID. Keep transcript timestamps distinct from audio playback. An append acknowledgment is not a delivered spoken answer. Preserve durable completion even if the voice transport fails during result publication; do not rerun completed tools.

## Qwen LiveTranslate correlation

Native Qwen events retain session, response and item identifiers; `previous_item_id` pairs original speech with its translation. Speaker and voice fields remain provider metadata. Read usage from `response.done`, and require `session.finished` for successful finalization. Do not log native events, audio, transcripts, terminology or provider errors wholesale. The integration smoke stores only event counts, boolean checks, fixture/artifact digests and error classes.

## OpenAI hosted multi-agent correlation

The native Responses stream retains collaboration events as `StreamProviderDataEvent` and raw output items in provider-data history. Root final-answer text deltas carry `provider_metadata.agent` and `provider_metadata.phase`; collection copies that metadata into text parts. Subagent output and root commentary remain available as raw data but are excluded from normalized user-facing text. Correlate the provider's agent name with the SDK run/session/request IDs; hosted subagents are not local SDK handoffs. Do not log encrypted collaboration content, voice keys, raw consent audio or credentials. Preserve opaque items in private continuation state rather than using logs as replay storage.
