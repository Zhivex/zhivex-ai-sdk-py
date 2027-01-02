# Gateway, Middleware And Transport Recipes

## Gateway fallback routing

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

For production logging, request correlation, gateway attempt tracing, and OpenTelemetry guidance, see [docs/OBSERVABILITY.md](../OBSERVABILITY.md).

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

For production-style FastAPI integration patterns, see [docs/OPERATIONS.md](../OPERATIONS.md) and the reference apps in [`examples/integrations/`](../../examples/integrations/).

## Resource ownership

Use `async with HTTPTransport() as transport` and pass `fetch=transport` to provider factories when the application owns the connection pool. For default pools, call `await aclose_default_clients()` on the same event loop during shutdown. Both helpers are available from `zhivex_ai`.

Use stream results as async context managers, or call `await result.aclose()` in a `finally` block, to cancel upstream work on disconnect. Set `stream_buffer_size=4096` for bounded event retention; full replay remains the compatibility default. A lagging consumer receives `ValidationError` instead of silently missing events. See [the streaming example](../../examples/text/stream_text.py) and [production guidance](../../PRODUCTION_APIS.md).

Set `GatewayConfig(adapters=..., stream_buffer_size=4096)` to limit replay across gateway routes. A positive `stream_buffer_size` on `gateway.stream_text` or `gateway.stream_object` overrides that limit. Object readers rebuild partial JSON from retained deltas. See [gateway streaming](../GATEWAY.md#stream-retention).

The agent runtime, foundation and gateway accept `total_timeout_ms` for one monotonic budget across awaited work, tools, retries and fallbacks. `timeout_ms` retains its per-call meaning; `retry_jitter` is opt-in. Set `Agent(trace_event_limit=4096, ...)` to bound retained trace events and supply the default agent stream buffer limit. The agent's private generation stream retains only its latest event because the runtime consumes callbacks and the final result. Full response text and messages still grow with output; apply output and run limits separately.

Postgres agent stores now own a bounded lazy pool, or borrow an injected `pool=`. Initialize them during startup and close owned stores during shutdown with `await store.close()` or an async context manager. Use `await SQLiteAgentRunStore.open(path)` when constructing a run store on the event loop; the existing synchronous constructor remains compatible.

The internal module boundaries and validation commands are documented in [SDK architecture](../ARCHITECTURE.md).
