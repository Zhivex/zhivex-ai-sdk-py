# Changelog

All notable changes to Zhivex AI SDK will be documented in this file.

The format follows grouped release notes with these sections when relevant:

- Added
- Changed
- Fixed
- Deprecated
- Removed

Related documents:

- [README.md](./README.md)
- [STABILITY.md](./STABILITY.md)
- [SUPPORT.md](./SUPPORT.md)
- [VERSIONING.md](./VERSIONING.md)

## Unreleased

### Added

- Exported `ZhivexAIError`, the base class of SDK errors, from `zhivex_ai`.
- Added an offline quickstart, `examples/agents/quickstart_offline.py`, and a CI check that rejects retired or deprecated models in examples.
- Added `zhivex_ai.beta` namespaces for the Beta root exports that had no focused import path. Root imports keep working. `STABILITY.md` export lists are now generated from `src/zhivex_ai/api_stability.py`.
- Added a weekly [catalog drift check](docs/providers/catalog-refresh.md#upstream-drift-checks) that compares the catalog with OpenRouter, the Anthropic Models API and the TypeScript SDK catalog.
- Added 48 optional [per-model certification targets](docs/PROVIDER_CERTIFICATION.md#per-model-targets) for recently reviewed language models, including OpenRouter and Ollama.
- Added [30 catalog entries](docs/MODEL_REFRESH_2027_01_01.md#catalog-completion) for OpenAI, Gemini, Vertex, Qwen, OpenRouter and Ollama, and completed prices and token limits for existing OpenAI, Anthropic, Gemini, Kimi, DeepSeek and Qwen entries. Gemini 4 schedules its January 12, 2027 cache-write rate.
- Added optional `ModelPricing.per_minute`, `per_image` and `per_request` for [unit pricing](docs/MODEL_REFRESH_2027_01_01.md#unit-pricing), with rates for GPT-Live, Lyria and Meta media models.
- Added a weekly [dependency security audit](docs/DEPENDENCY_COMPATIBILITY.md#dependency-security-audit) that runs `make security-check` between releases and can be started on demand.
- `ProviderConnectionError` reports network failures and transport timeouts from the built-in HTTP transport, with `retryable` and `timed_out` flags. `ProviderResponseError` reports undecodable response bodies and oversized SSE events. Both are Stable root exports and still match handlers for the original `httpx` exception or `json.JSONDecodeError`.
- `GatewayConfig.stream_idle_timeout_ms` optionally bounds the gap between stream events after the first one. It defaults to `None`.
- `TokenUsage` gains optional `cached_input_tokens`, `cache_write_input_tokens` and `reasoning_tokens` fields. They break down the inclusive `input_tokens` and `output_tokens` totals, are summed across steps, and survive agent state, gateway and UI serialization. `TokenPricing` gains optional `cached_input_cost_per_1k_tokens` and `cache_write_input_cost_per_1k_tokens` rates for `estimate_token_cost`.
- Added [20 catalog routes](docs/MODEL_REFRESH_2027_01_01.md), including Gemini Helium, Kimi K3.2 Flash, Claude Opus and Sonnet 5.6, GPT-6.2 Cyber, GPT-6 Astra healthcare and law configurations, GPT-Live 1.2, Qwen4 35B A3B, Muse Wonder and Ember, Vertex Live Translate 4, and direct OpenAI and Gemini embeddings.
- Added optional `ModelCatalogEntry.retirement_date` and an opt-in `--retirements` check in `scripts/check_catalog_freshness.py`.
- Added local validation for the opt-in `create_anthropic(anthropic_version="2026-10-21")`, which rejects the sampling parameters and content blocks that version removed. The default remains `2023-06-01`.
- `zhivex serve` requires a bearer token when `ZHIVEX_SERVE_TOKEN` is set. `--auth-token-env` selects another environment variable.
- UI message parsers accept `allowed_roles`, and UI message streams accept `error_mapper`.
- `generate_text(...)` and `stream_text(...)` accept an optional `observer` and emit `zhivex.generate_text` and `zhivex.stream_text` spans.
- `create_agent_trace_collector(...)` accepts `max_runs`, `max_events_per_run` and `run_id`, and reports `events_dropped`. `AgentTraceArtifact` records `tool_errors`.
- Added Beta normalized routes and 22 catalog entries for [third-party Vertex models](docs/providers/vertex-partner-models.md): Claude through the Anthropic adapter, Meta Muse and OpenAI GPT over stateless Responses with reasoning replay, and Grok and DeepSeek V4.1 over Chat Completions. Gemini `-cyber-permissive` variants accept `reasoning.effort`.
- Added Experimental [model-aware Bedrock support](docs/providers/bedrock.md): reasoning with replay, native structured output, strict tools and cache checkpoints for Claude, GPT, Kimi, Ergo and Nova 2; Responses and Chat Completions through `create_bedrock(api_mode=..., api_key=..., base_url=..., fetch=...)`; the Nova Sonic realtime protocol; and 16 catalog entries keyed by inference profile ID.
- Added the Beta [shared decisions contract](docs/DECISIONS.md) in `zhivex_ai.decisions`: `create_decision_model` and `decide` answer predicate, choice and score questions on OpenAI, Gemini, Vertex, Qwen, Ollama and vLLM. The catalog gains five decision models.
- `base_model` profiles send the declared ID on every Vertex route, including Claude, Muse, GPT, Grok and DeepSeek.
- Added Beta normalized routes and 22 catalog entries for [third-party Vertex models](docs/providers/vertex-partner-models.md): Claude through the Anthropic adapter, Meta Muse and OpenAI GPT over stateless Responses with reasoning replay, and Grok and DeepSeek V4.1 over Chat Completions. Gemini `-cyber-permissive` variants check their documented locations.
- `base_model` profiles also apply to the DeepSeek Responses route.
- Added the DeepSeek [Files API client](docs/MODEL_REFRESH_2027_01_01.md#adapter-corrections) at `provider.files()` and `FilePart(file_id=...)` input on `deepseek-flash`.
- Qwen4 accepts PDF input. Claude Haiku 5.5 accepts `reasoning.effort="none"`. vLLM maps `reasoning.budget_tokens` to `thinking_token_budget`.
- `create_anthropic(prefix_mismatch_behavior=...)` sets [Claude thinking block binding](docs/MODEL_REFRESH_2027_01_01.md#claude-thinking-block-binding) on portable and native models. The SDK adds the required beta header.
- `create_gemini(store=...)` controls [Gemini request logging](docs/MODEL_REFRESH_2027_01_01.md#gemini-request-storage).
- Beta [`zhivex_ai.model_profiles`](docs/MODEL_REFRESH_2027_01_01.md#declared-model-profiles): `with_model_profiles` and `ModelProfile` declare a base model, capabilities and limits per model or Azure deployment ID.
- [Profiles and catalog entries](docs/MODEL_REFRESH_2027_01_01.md#additional-text-profiles) for `gpt-6-cyber`, Azure `gpt-6-sol`, `gpt-6-luna`, `gpt-6.1-sol` and `gpt-6.1-terra`, and Vertex Gemini cyber models.
- DeepSeek Responses accepts `FilePart` input: uploaded files as `input_file` and inline images as `input_image`.
- `generate_speech` synthesizes with `gpt-realtime-2.1-mini` and other GPT Realtime models over the Realtime API, replacing the OpenAI TTS models that shut down on 2027-01-06. See the [media guide](docs/providers/media.md).
- `gpt-transcribe` support and catalog entry, with `languages[]` and `keywords[]` encoding.
- Beta `zhivex_ai.experimental.media` namespace with an OpenAI custom voices client and a normalized GPT-Live session.
- OpenAI `images().edit()` uploads PNG bytes passed as `extra_body["markup"]`.
- Qwen Audio 3.x and 4 speech, transcription, streaming recognition, realtime and Live support through the DashScope APIs, with catalog entries. See the [media guide](docs/providers/media.md#qwen-media-beta).
- Qwen `images()` and `videos()` clients for Qwen-Image, HappyWan and Wan 3.0, and the Beta `qwen_tasks()` client for asynchronous media tasks.
- Meta `images()`, `videos()`, transcription and realtime support for Muse Image, Muse Video, Muse Voice Transcribe and Muse Realtime Voice, plus the Beta `meta_segmentation()` client. See the [media guide](docs/providers/media.md#meta-media-beta).
- Opt-in DeepSeek Responses route through `create_deepseek(api_mode="responses")`, with native JSON Schema output, and a raw `responses()` client.
- Beta `deepseek_tools()` client for DeepSeek Search, Fetch, OCR, ASR and TTS.
- Gemini and Vertex live sessions accept video frames through the Beta `GeminiLiveSession.send_image()`. See the [media guide](docs/providers/media.md#gemini-and-vertex-media-beta).
- `videos()` generates Gemini Omni video over the Interactions API on Gemini and Vertex.
- Opt-in Interactions route for Gemini `generate_music()`, with multi-turn `lyria-4` editing through `previous_interaction_id`.
- Beta Azure OpenAI `images()` client and a `gpt-image-2.6-sunburst` catalog entry.
- Experimental OpenRouter image, video, music and transcription clients, and Ollama speech and transcription, with catalog entries.

### Changed

- Split internals of `agent.py`, `gateway.py` and `providers/openai_compat.py` into focused private modules without behavior changes. Existing imports and pickle paths are unchanged. Ruff and mypy now check the whole package with broader rules.
- Agent, tool, evaluation, skill, protocol and CLI failures that raised `RuntimeError` or `ValueError` now also derive from `ZhivexAIError`, as do guardrail tripwire errors. Existing handlers, messages, error codes and retry behavior are unchanged.
- Shortened `README.md` and moved longer recipes to `docs/guides/`. [docs/OPERATIONS.md](docs/OPERATIONS.md) now consolidates `PRODUCTION_APIS.md` and `docs/PRODUCTION.md`, which link to it.
- Retired `kimi-k2`, `kimi-k2.5` and `moonshot-v1-*` and deprecated Gemini `gemini-3.1-flash-image` in favor of `gemini-nano-banana-3`. Gateways using the default catalog skip the retired Kimi IDs and now have costs for more routes, including `gpt-6-astra`, Kimi K3 and DeepSeek.
- The gateway retries streams that end without a terminal event before any output is committed, matching dropped connections, and records them as `transport_error`.
- Package metadata now declares the MIT license as a PEP 639 SPDX expression (`License-Expression: MIT`) and omits the deprecated license classifier. The license terms are unchanged.
- `apply_safety_policy_to_agent(...)` now combines its approval policy with the agent's existing one. Both must approve, and a denial wins over a suspension. To keep a single policy, pass `approval=False` or assign `agent.approval_policy` afterwards. To let an existing policy decide for specific tools, list them in `ApprovalPolicyOptions(allow_tool_names=[...])`.
- The `review_sensitive` preset now suspends sensitive tool calls for human review when the agent has a `run_store`. Without a run store, and for provider-managed approvals, it still denies. Use `preset="locked_down"` or `deny_tool_names` to keep denying.
- `permission_allowlist_approval_policy(...)` now denies tools that require approval but declare no `permissions`, including remote tools that require approval by default. Add an allowed permission to those tools, or set `requires_approval=False` on tools you trust.
- The default redaction rules are case-insensitive and also cover prefixed keys such as `OPENAI_API_KEY` and `access_token`, quoted JSON keys, passwords, and `sk-` keys. `redact_json(...)` redacts string values stored under those key names. Ordinary prose such as "Basic usage" is no longer redacted.
- With agent memory attached, the model now receives the full session history until a summary is due (`SummaryConfig.max_messages`, 12 by default). Previously history beyond `preserve_recent_messages` (8 by default) was dropped before any summary existed. Set `max_messages` equal to `preserve_recent_messages` to cap the context at the old size.
- The default memory summary now keeps the newest `max_summary_chars` characters instead of the oldest, and includes each message once. With `preserve_recent_messages=0`, every message goes into the summary from the first turn. Stored summaries, including duplicated ones written by earlier versions, are rebuilt on the next refresh without migration. Implement a custom `AgentMemory.summarize(...)` if you need different retention.
- `tool_choice="required"` and `ToolChoiceName(...)` now apply only to the first step of a multi-step `generate_text`, `stream_text` or agent run. Later steps, including agent handoffs, use the provider default so the model can finish with text.
- `ToolExecutionOptions(stop_on_error=True)` now stops parallel tool batches at the first failure. Queued tools do not start and running siblings are cancelled.
- `stream_text(...).text_stream()`, `to_text_stream(...)` and `to_text_stream_response(...)` now raise the error that ended a failed stream. Previously they ended silently.
- A stream that ends without its terminal event now fails with `ParseError` instead of reporting `finish_reason="stop"`. Custom `LanguageModel.stream` implementations must emit `StreamFinishEvent`.
- Dict JSON Schemas are now validated for structured output and tool arguments. Values that break common keywords such as `type`, `required`, `enum` or `additionalProperties` raise `ValidationError`.
- Structured output that does not match its schema raises `zhivex_ai.ValidationError`, which also remains a `ValueError`. The Pydantic error is available as `__cause__`. An unknown `mode` is rejected before the model call.
- `finish_reason` now means the same thing across providers; `provider_finish_reason` keeps the raw value. A successful turn that calls a tool reports `"tool-calls"` on OpenAI Responses, Gemini, Vertex and chat-completions adapters, where it could previously be `"stop"`. OpenAI and chat-completions refusals report `"refusal"`. Gemini safety and recitation stops, Gemini blocked prompts and Bedrock guardrail stops report `"content-filter"`. Anthropic `stop_sequence` reports `"stop"` and `pause_turn` reports `"length"`. Malformed Gemini and Bedrock output reports `"error"`, so affected agent runs now end as failed. OpenAI grounded generation reports `"stop"` for completed responses. Update checks that expect the previous values, or read `provider_finish_reason`.
- The gateway treats `finish_reason="content-filter"` like `"refusal"`: the attempt is recorded with `reason="provider_refusal"`, and `fallback_on_refusal=True` moves to the next target.
- Automatic retry waits are capped at 60 seconds. When `Retry-After` asks for longer, adapters raise the error immediately and the gateway moves to the next target. `ProviderHTTPError.retry_after_ms` still holds the full requested value.
- `input_tokens` and `output_tokens` now include every billed token on all providers. Gemini and Vertex `output_tokens` include thinking tokens and `input_tokens` include tool-use prompt tokens. Anthropic and Bedrock `input_tokens` include cache reads and writes, and their `total_tokens` grows accordingly. Anthropic streams now keep the input counts sent in `message_start`. Budgets and cost estimates for these providers can rise; review `BudgetGuard` limits and set cache rates on `TokenPricing`. Subtract the new breakdown fields to recover the previous values.
- Unprofiled OpenAI, Kimi, Anthropic and Gemini IDs inherit a [family-based contract](docs/MODEL_REFRESH_2027_01_01.md#family-based-fallback). General GPT-6.2 and later IDs keep tools and structured output. Specialized GPT-6 variants get a conservative text and structured-output profile.
- Claude 5.6 and later reject forced tool choice, release client tool calls only after a `tool_use` stop, and read JSON output from the last text block. `schema_enforcement_failed` maps to `error`.
- Marked four retired and eight retiring Qwen models and deprecated Azure `gpt-image-1.5` and `gpt-image-2`. Gateways using the default catalog skip the retired Qwen IDs.
- Gemini and Vertex `images()` default to `gemini-3.1-flash-lite-image`, which supports 1K output. Gemini `batches().create(...)` defaults to `gemini-3.5-flash-lite`. Pass an explicit model to keep the previous choice.
- Anthropic requests without `max_tokens` use [16000 tokens](docs/providers/tier-1.md#defaults-and-content-mapping) on Claude Opus 4.7 and later or when thinking is enabled. Set `max_tokens=1024` to restore the previous limit.
- The `Tier-1 provider certification` workflow builds a wheel from the dispatched `main` commit and binds `docs/provider-certification-current-policy.json` to it. Vertex certification defaults to the `global` location. The canary policy now expects `gemini-3.8-flash`, Vertex `gemini-4-hydrogen` and `deepseek-flash`.
- GPT-Live certification runs and verifies `gpt-live-1.1`.
- `parse_ui_message_request(...)`, `deserialize_ui_message(...)`, `from_ui_message(...)` and `from_ui_messages(...)` reject `system` and unknown roles. Add system instructions on the server, or pass `allowed_roles` for trusted input.
- Malformed UI messages raise `ParseError`, and `from_ui_message(...)` raises `ValidationError` for rejected roles. Catch these in place of `JSONDecodeError`, `ValueError`, `KeyError` and `TypeError`.
- `to_ui_message_stream(...)` and `to_ui_message_stream_response(...)` send a generic error message to clients. Use `error_mapper` to choose a client-safe message and log the original error on the server.
- `zhivex serve` refuses a non-loopback `--host` without a bearer token. Set `ZHIVEX_SERVE_TOKEN`, or pass `--allow-unauthenticated` behind an authenticating proxy.
- `wrap_language_model(...)` applies middleware to streams. Cache hits are replayed as stream events and stream failures count toward the circuit breaker.
- `create_circuit_breaker_middleware(...)` keeps separate state per provider and model. An open circuit raises `CircuitBreakerOpenError`, which is both a `ZhivexAIError` and a `RuntimeError`.
- `AgentTraceCollector` keeps the 100 most recent runs and 4096 events per run by default. Pass `None` for unlimited retention. Events without a `run_id` are grouped under their run.
- Vertex `<publisher>/<model>` IDs outside the earlier MaaS list now select their serving endpoint or raise `UnsupportedFeatureError`. Grounding and token counting reject third-party models other than Claude. See [third-party Vertex models](docs/providers/vertex-partner-models.md).
- Recognized Bedrock families now use native structured output, reject unsupported options and keep Converse blocks in order. Without an injected client, `AWS_BEARER_TOKEN_BEDROCK` enables the OpenAI-compatible routes, and Nova Sonic 2+ uses the AWS protocol. See [Bedrock behavior changes](docs/providers/bedrock.md#behavior-changes).
- The `gemini-decision-2` catalog entry is now stable and priced. The raw Gemini `native.decisions()` client is unchanged.
- DeepSeek applies one effort mapping to every model: `minimal` and `low` map to `low`, `medium` through `xhigh` to `high`. Previously `deepseek-v4-pro` sent `low` as `high` and `xhigh` as `max`. Known DeepSeek models reject `max_tokens` above 393216.
- Unprofiled DeepSeek V4.1+ and Qwen4+ IDs inherit their [family contract](docs/MODEL_REFRESH_2027_01_01.md#family-based-fallback).
- OpenRouter `openai/gpt-6.2-sol` uses native structured output by default and sets `provider.require_parameters` for JSON requests. Pass `mode="prompted"` to keep the previous behavior.
- Ollama no longer sends `tool_choice` or `parallel_tool_calls`. `"none"` withholds tools, and required or named tool choice raises `UnsupportedFeatureError`.
- vLLM realtime is transcription-only. It rejects text, tools, audio output, browser tokens and audio other than mono 16 kHz PCM16.
- Responses adapters [replay reasoning across turns](docs/MODEL_REFRESH_2027_01_01.md#reasoning-continuity) in its original order. Replayed reasoning counts toward input tokens on later turns.
- On GPT-6.2 and later, `system` is sent as a `developer` message in `input`, where it is eligible for prompt caching. Set `provider_options={"instructions": ...}` on a native model to keep top-level instructions.
- Meta Muse tool loops use stateless Responses (`store=false`) so reasoning carries across turns. Use `provider_options={"api_mode": "chat"}` on a native model to keep Chat Completions. Meta Responses requests now ask for encrypted reasoning.
- Gemini Generate Content requests send `store=false` by default, which overrides project-level logging. Pass `create_gemini(store=None)` to keep the project setting.
- Profiled Azure GPT-6 deployments request `reasoning.encrypted_content`.
- Published GPT-6 models reject `max_tokens` above 128,000. `gpt-6-cyber` rejects `api_mode="chat"`.
- Azure `gpt-6-sol`, `gpt-6-luna`, `gpt-6.1-sol` and `gpt-6.1-terra` deployments reject undocumented reasoning efforts and request `reasoning.encrypted_content`.
- `qwen-audio-3*` and later IDs passed to Qwen `speech_model()` and `transcription_model()` use their documented DashScope APIs. `qwen3-asr-flash` and `qwen3-tts-flash` now name their cataloged replacements.
- Later Gemini media IDs, such as `gemini-live-2` or `gemini-transcribe-2`, inherit the contract of their family. Live-only IDs in those families now raise `UnsupportedFeatureError` on text routes.
- `gemini-live-duplex-1` reports `vision=True`.
- OpenRouter speech models outside `openai/*` and `google/lyria*` use `/audio/speech`, which defaults to PCM. Pass `response_format` in place of `provider_options["audio"]`.

### Fixed

- Corrected the Gemini TTS migration deadline to January 30, 2027, updated documentation portal links, and replaced outdated model IDs in examples.
- `observer=` on `generate_object(...)` and `stream_object(...)` opens a `zhivex.generate_object` or `zhivex.stream_object` span that fails on JSON parsing and schema validation errors.
- `to_ui_message_stream(...)` emits an error chunk when a `stream_object(...)` result fails JSON parsing or schema validation.
- Middleware now treats a stream that ends without a finish event as a `ParseError` failure, so telemetry reports `generate-error` and the circuit breaker counts it. The cache middleware also skips results with `finish_reason="error"`.
- Gateway stream timeouts count Claude 5.6 output that the adapter holds until the stop reason is known.
- Claude 5.6 streams keep hidden structured-output text blocks in the same form as `generate(...)`, so redaction policies cover them.
- `to_sse_stream(...)` reports `retryable` for `ProviderConnectionError` and `ProviderResponseError` and names the public class of private error subclasses.
- Gateway structured output calls now record refusals and content filters as `provider_refusal`, and `stream_object(...)` falls back on them when `fallback_on_refusal=True`.
- Updated the development-only `docutils` lock entry from 0.23 to 0.23.2 to fix CVE-2026-144963 and CVE-2026-144966 and restore `make security-check`.
- Apps from `create_responses_app` and `create_agent_playground_app` now report the installed SDK version in their OpenAPI document instead of a fixed `0.25.0`.
- Agent sessions now store each tool result directly after the assistant message that called it. Previously all results were appended after the final answer, so the next turn sent an invalid history to providers. `AgentRunResult.messages` uses the same order. Sessions saved by earlier versions are repaired automatically when loaded, and the repaired order is written back on the next save. No migration is required.
- `resume_agent_run(...)` now continues the original session and keeps its full history, summary, state, and metadata. Previously it replaced stored memory with the model context, which dropped older messages and state, duplicated instructions, and saved runtime system messages into the transcript. Suspended runs record a session snapshot in `AgentRunState.metadata["resume_session"]` until they are resumed. Runs suspended before this change reload memory on resume. Applications that compensated for the old behavior should stop re-adding history or stripping instructions after resume.
- Approval policies now receive `tool_metadata["requires_approval"] = True` for tools that require approval, so `create_approval_policy(...)` no longer approves them by default. The same flag is stored in `PendingApproval.metadata`.
- Redaction now covers tool results and tool errors in `AgentRunResult`, events, session memory, run stores, and suspended runs. It also covers copies of content kept in provider metadata, such as OpenAI text and raw tool-call payloads, and plaintext reasoning content.
- The agent memory window no longer starts with a tool result whose call was cut off. The window is extended to include that call.
- `to_sse_stream(...)` and `to_sse_response(...)` serialize stream and agent error events with the error type and a generic message.
- The FastAPI streaming example maps provider failures before the first chunk to an HTTP error status.
- Gemini runs registered user tools named `search`, `google_search` or `googleSearch`.
- `generate_object` and `stream_object` include the JSON Schema, name and description in `prompted` mode. Structured output wrapped in a Markdown code fence is accepted.
- Provider models and native clients no longer include API keys or tokens in `repr()`. The `api_key` attribute remains readable.
- Gemini now sends its API key in the `x-goog-api-key` header on HTTP and Live WebSocket requests, so the key stays out of URLs and `httpx` logs. Custom `fetch` implementations, proxies and `realtime_connection_factory` hooks that read the `key` query parameter must read that header instead.
- `max_retries` now retries 408, 429 and 5xx responses on OpenAI, Azure OpenAI, vLLM, Anthropic, Gemini, Vertex, Kimi and Qwen, and retries connection failures on every HTTP adapter. Read and write timeouts are not retried automatically. Retries remain off by default.
- Every HTTP adapter now fills `ProviderHTTPError.response_headers` and `retry_after_ms`. Non-finite `Retry-After` values such as `inf` are ignored.
- With `fallback_on_refusal=True`, gateway streams hold provider metadata that arrives before any output, so OpenAI, Anthropic and DeepSeek refusals can fall back.
- Without a catalog, the gateway accepts image input for DeepSeek Flash vision models and for Bedrock Claude models named in the `claude-sonnet-5` form.
- The gateway no longer classifies untyped errors as retryable because their text contains a fragment such as `rate` inside `generate`.
- `deepseek-chat` now recommends `deepseek-flash` instead of the deprecated `deepseek-v4-flash`.
- Gemini and Vertex send remote `ImagePart` URLs as `fileData`, strip data URL prefixes from `FilePart.data`, omit foreign `ProviderDataPart` history, and keep `thought` parts out of answers on every model.
- Bedrock `tool_choice="none"` withholds tools. Earlier tool calls and results in the history are sent as text, because Converse rejects tool blocks without `toolConfig`.
- `create_file_generate_cache(...)` restores messages, content parts and token usage as typed objects. Existing cache entries remain readable.
- Wrapped portable models keep rejecting hosted tools and `provider_options`.
- SSE and NDJSON parsing keep U+2028 and other Unicode separators inside JSON strings.
- `collect_ui_message(...)` returns the latest assistant message of the turn when the last step ended with tool results.
- OTel spans export `gen_ai.response.finish_reasons`.
- `summarize_agent_trace(...)` reports tool errors for trace artifacts.
- Bedrock reasoning replay is scoped to the declared ID when a `base_model` profile is set.
- DeepSeek keeps thinking enabled with `tool_choice="auto"` or `"none"`. Only required and named tool choice disable it.
- `gemini-4-hydrogen` follows long-decode continuations on Gemini and Vertex, up to 1,048,576 output tokens.
- vLLM realtime sends the `session.update` and commit sequence the server expects and completes a response on `transcription.done`.
- `create_ollama(base_url="https://ollama.com/v1")` reads `OLLAMA_API_KEY`.
- OpenRouter Responses forwards `tool_choice="required"`.
- Responses streams emit `response.reasoning_text.delta` and `.done` as provider data events.
- OpenAI replays encrypted reasoning before the output it produced and keeps each message `phase`. Azure, OpenRouter, Meta, Qwen, vLLM and Ollama no longer drop reasoning between turns, and streamed turns keep it too.
- Anthropic `thinking.block_binding` combines with `reasoning=`. Replayed tool blocks keep `server_name` and non-default `caller`.
- Gemini and Vertex models without a profile no longer drop `provider_options["generationConfig"]`.
- `realtime_model("gpt-live-*")` connects to `/live/sessions` instead of the Realtime endpoint.

### Deprecated

- `create_azure_openai(api_version=...)` has no effect on the versionless `/openai/v1` API and now emits a `DeprecationWarning`. Remove the argument.

### Removed

- The Imagen `predict` route in Gemini and Vertex `images()`. Google retired these models, and `imagen-*` IDs now raise `UnsupportedFeatureError`.

## 0.32.0 — 2026-12-16

### Changed

- [Reviewed 188 older catalog entries](docs/MODEL_REFRESH_2026_12_16.md). Updated retirements and migration targets per host. Added Vertex Live 3.8 and both current Vertex Transcribe IDs. The catalog alias `gemini-flash-latest` selects 3.8.
- Added optional `ModelPricing.next_pricing` and `for_date()`. The gateway follows the January 1 Gemini Flash rates and reports the active pricing window.
- Switched the protected Meta smoke tests to Standard `muse-spark-1.2` after Meta removed Contributor. All five operations remain required.

### Added

- Added [25 catalog routes](docs/releases/0.32.0.md), including Kimi K3.1 Pro and Highspeed, Claude Fable and Mythos 5.2, Azure GPT-6.2 and 6.3, GPT-6.1 Terra, GPT-Live 1.1 and GPT-Image 2.6.
- Added Gemini Live 1, Beta Duplex WebSocket sessions, Transcribe 1 and Live Transcribe, Nano Banana 3, Omni 1.2, Lyria 4 and a native Decisions client. The Beta catalog accepts `decisions` as an API surface.
- DeepSeek Flash can use native web search and URL reading. Provider metadata preserves citations and server calls.

### Fixed

- Enabled Vertex Carbon, including foreground continuations on both Google APIs. Kimi K3.1 now uses K3 reasoning and schema validation. Image responses preserve the requested media type when the response omits it.
- Changed the Gemini speech example to 3.8 TTS and marked older Google and Kimi entries with migration targets.

## 0.31.0 — 2026-12-16

Published on [PyPI](https://pypi.org/project/zhivex-ai-sdk/0.31.0/) from
[`v0.31.0`](https://github.com/Zhivex/zhivex-ai-sdk-py/tree/v0.31.0).
See the [upgrade guidance](docs/releases/0.31.0.md#upgrading) and
[release workflow](https://github.com/Zhivex/zhivex-ai-sdk-py/actions/runs/49679421683).

### Added

- Gateway text and object streams accept an optional `stream_buffer_size` on the config or call. Full replay remains the default.

### Changed

- Retrying an agent step with `WorkflowRetryPolicy(max_attempts>1)` now derives tool keys from the step, tool name, canonical JSON input and occurrence instead of the provider call ID. Finish or reconcile in-flight retries before upgrading. See [workflow idempotency](docs/WORKFLOWS.md#step-retries-and-idempotency).

### Fixed

- Qwen smoke reports retain completed operations and identify the failed step with a sanitized diagnostic code. Live cancellation probes preserve errors raised before audio arrives. Recovery probes keep tool module names consistent when launched as scripts or modules.
- Live agents retain redacted history, intermediate transcripts and tool results across completion, suspension and failure. Tool errors, including unknown tools, count toward the live error budget.
- Approval resume inherits the suspended agent's tool timeout and error policy unless the caller supplies options. Tool dispatch releases request-scoped executors after use.
- Object streams reconstruct partial JSON for each reader without retaining a snapshot per delta.

## 0.30.0 — 2026-12-12

### Added

- Added Claude Haiku 5.5 to the catalog with tiered pricing and a Bedrock ID. The Anthropic adapter validates adaptive thinking, effort and computer tools.
- Added direct OpenAI `gpt-6.3-astra` support for Responses and explicit Chat Completions. Responses accepts audio and uploaded video references. Native requests validate persistent reasoning, Pro mode and service tiers. GPT-6.2 routes remain available.
- Added 14 catalog routes for Gemini 4, GPT-6.2 and Qwen4-Max, with per-operation adapters and offline tests. Entries include provider-specific lifecycle, pricing and token limits where documented. See the [model refresh](docs/MODEL_REFRESH_2026_12_08.md).
- Application-owned catalogs can record optional combined context, input and output token ceilings and cache-write rates per million tokens.

### Changed

- Refreshed the dependency lock after the release audit. The MCP extra accepts 1.30 or later on the 1.x line and 2.2 or later on the 2.x line. The OpenTelemetry extra requires API 1.45.2 or later. Development environments require setuptools 84.1 or later.

### Fixed

- Gateway text and object streams can retry or fall back when a provider fails before its first event. After output begins, a failure stays with the selected provider. Attempt observers receive the outcome when the stream finishes.
- GPT-6.2, GPT-6.3 Astra and Qwen4 Responses streams process terminal output once. Incomplete function calls are rejected before dispatch in these routes and in shared Chat Completions adapters.
- Qwen4 keeps local history when a stateless Responses turn is followed by a stored turn.
- Gemini and Vertex preserve generated call IDs across stream chunks and map Neon citations to the combined text and source list. Limiting sources also removes out-of-range citation references.
- Reopening an agent session by ID restores its saved state across turns, including live sessions.
- MCP HTTP discovery uses the transport provided by the installed MCP SDK and applies the configured request headers and timeout.
- Parallel workflow branches isolate nested values in `session.state`. Only the state entries selected by `output_key` and `metadata_key` are merged into the parent.
- Cancelling a fail-fast agent group also cancels and joins its unfinished members.

## 0.29.0 — 2026-10-06

Published Experimental application-owned computer execution and independent task
verification from `b25230c9af18dcf6a70b3c67b4c73f95d9851975`. Protected
exact-artifact certification and PyPI publication completed on 2026-10-06 in
[release workflow 37500464382](https://github.com/Zhivex/zhivex-ai-sdk-py/actions/runs/37500464382).

### Added

- Experimental OpenAI Responses GA computer executor and Agent verification wrapper in `zhivex_ai.experimental`: application-owned authorization/execution, explicit provider safety acknowledgements, bounded async callbacks, correlated screenshots and independent terminal postconditions. Includes mock source and installed-wheel contracts; no desktop driver or native provider parity.

### Fixed

- Preserve original screenshot detail and reject unfinished native computer-call items. Keep post-execution guardrail, hook, cancellation and serialization failures classified as unknown external outcomes, including durable approval continuation; pre-execution approval timeouts remain fail-closed without claiming an effect.
- Treat native computer calls as client effects instead of silently skipping them as provider-managed work. Missing handlers, unsupported preview actions and denied approvals stop the run. Preserve GA batches, native call/output replay and safety identifiers across streaming and durable approval continuation. Interrupted effects remain unknown and are not automatically retried.
- Pass native call metadata through generic tool execution context metadata, and preserve unknown external outcomes when cooperative Agent cancellation interrupts a tool.

## 0.28.4 — 2026-10-04

Published the compatible agent reliability patch from
`73a5dd44ac8ce391104da4f19400af25b9a6e407`. Protected exact-artifact certification
and PyPI publication completed in [release workflow 37220854989](https://github.com/Zhivex/zhivex-ai-sdk-py/actions/runs/37220854989).

### Fixed

- Apply output guardrails to every provider-managed approval continuation without rewriting retained history or opaque approval responses. Track caller message ownership through input guardrail removals, replacements, additions and reordering so canonical transcripts do not duplicate context or save runtime instructions.
- Persist guarded agent input and redacted retained history consistently across sessions, memory, summaries, checkpoints and run-state replay without copying runtime instructions into transcripts. Keep generated output guardrails aligned with new assistant responses rather than prior history, and redact intermediate request snapshots.
- Enforce cumulative safety budgets between model and tool operations, across direct handoffs and optional local child runs. Preserve child token usage in run summaries, stop later sequential tool dispatch after a tool-error tripwire, and cancel/join parallel workers on failure.
- Close provider stream iterators on agent cancellation, timeouts and event-delivery failures. Bound the unused private generation replay to one event while preserving public stream replay defaults and full final text.

## 0.28.3 — 2026-10-01

Recover the failed 0.28.2 publication with corrected OpenAI response normalization and the Luna 6 release canary. Protected exact-artifact certification and PyPI publication completed on 2026-10-01 in [release workflow 36879311825](https://github.com/Zhivex/zhivex-ai-sdk-py/actions/runs/36879311825).

### Fixed

- Preserve ordinary OpenAI Responses final-answer text when `phase` is present without hosted-agent attribution, in generation and streaming. Explicit hosted multi-agent requests still expose only the attributed root final answer.

### Changed

- Use `gpt-6-luna` with reasoning effort `none` for the PyPI/TestPyPI release canary and current provider release policy.

## 0.28.2 — 2026-10-01

Reissue the 0.28.0 release scope with corrected release metadata and smoke tooling. The protected 0.28.0 and 0.28.1 tags remain historical failed publication attempts.

### Fixed

- Align package metadata, lockfile, README, release notes and protected smoke policy with 0.28.2.
- Give the OpenAI release generation smoke a bounded 128-token output budget and report finish reason and text length on mismatches without logging response content. PyPI and TestPyPI workflows retain smoke evidence on failure while keeping publication blocked.

## 0.28.0 — 2026-10-01

### Architecture and execution

- Extract agent contracts/events, context, tools/MCP adapters, approvals, skills and in-memory storage into internal modules while preserving existing public imports and historical data formats.
- Run complete SQLite agent-run transactions outside the event loop; add asynchronous store construction. PostgreSQL agent stores reuse bounded owned or injected pools, initialize schema once and expose explicit lifecycle management.
- Add opt-in monotonic `total_timeout_ms` and `retry_jitter` across foundation, gateway and agent APIs. Nested calls share the remaining budget; gateway retry waits honor `Retry-After` while preserving legacy backoff defaults.
- Add optional agent trace-event retention, dropped-event counts and inherited stream retention while preserving full replay defaults and complete final results.
- Compose native resources independently of the shared adapter and declare hosted-tool constraints in model capabilities. Add executable dependency boundaries and minimal-import regressions to local checks and CI.

### Added

- Source-backed direct-provider catalog entries for GPT-6 Sol/Luna, GPT-6.1 Sol, Claude Opus/Sonnet 5.5, Gemini 3.8 Flash/Lite TTS and Qwen 3.7 text rerank. Pricing records preserve long-context thresholds and conservative routing rates.
- Beta OpenAI hosted multi-agent Responses normalization/streaming with root final-answer filtering, opaque history replay, agent/phase metadata and client-function execution.
- Beta Gemini Voices design/replication/list/get/delete and 3.8 TTS voice configuration; Beta Qwen native rerank with regional/workspace routing and validated result indices.
- Claude 5.5 adaptive/between-tools controls, native toolset/advisor metadata, forced-tool guards and Vertex native Messages regression coverage.
- Opt-in provider-filtered catalog metadata age checks and runnable native examples. Azure and Bedrock adapters/catalog entries are unchanged. New coverage is offline, not live certification.

- Beta native Qwen3.8 LiveTranslate WebSocket sessions with acknowledged setup/updates, bilingual transcript/audio events, terminology, voice-clone settings, JPEG context, bounded native event retention and graceful final-segment draining.
- Additive Qwen workspace/realtime endpoint and transport-injection settings, a source-backed model catalog entry, a runnable translation example and redacted exact-wheel integration runner. Existing Qwen portable contracts are unchanged; offline/live integration evidence does not imply release certification.

### Fixed

- Preserve global gateway deadline errors on Python 3.11 instead of reporting them as retryable per-attempt timeouts.
- Refresh the locked PyJWT and urllib3 dependencies to patched releases and preserve release-check build ordering under parallel make.
- Reject unsupported latest-model reasoning/sampling/cache combinations before dispatch, preserve Anthropic native request constraints after merging options, and keep OpenAI hosted collaboration separate from executable client functions.

## 0.27.0 — 2026-09-19

### Added

- Vertex Express API-key authentication and optional Google Auth ADC/credential refresh via `zhivex-ai-sdk[vertex]`, preserving `create_vertex` compatibility after Google's platform rename.
- Expanded Google model routing for Gemini 3.8 Flash, Pro Custom Tools, Gemma 4 MaaS, Embedding 2 multimodal inputs, Transcribe/Live Translate, Omni video, image generation/editing, speech and Veo workflows. Availability and integration limits are documented in the Vertex guide.
- Beta native context caching, batch jobs, Interactions, Agent Runtime, Sessions, Memory Bank, RAG Engine, Model Garden discovery, project model registry and endpoint lifecycle/prediction clients. Deployment uses explicit caller configuration.
- Beta partner adapters for GPT OSS, GLM, Mistral text/vision/function calls and native Codestral FIM/OCR, plus compatible Chat Completions and Responses routes. Implemented capabilities are distinct from live access and release certification.
- Reproducible exact-wheel Vertex integration runners and a protected manual workflow, including resumable resource checks and cleanup verification.

### Fixed

- Vertex global/jurisdictional endpoints, Live WebSocket setup and acknowledgement, Veo operation polling, embedding validation, hosted-tool provider identity and credential isolation on downloads.
- Gemini/Vertex image normalization excludes intermediate thought images from final results while retaining raw metadata; Vertex Lyria accepts the observed base64 response format.
- Responses streams propagate errors and close iterators; Vertex rejects incomplete terminal events and normalizes token-limit truncation.

### Changed

- Catalog records retain explicit preview/restricted/deprecated status. Cyber rejects unsupported tools/grounding/batch before dispatch; deprecated MaaS IDs retain routing for existing applications.
- Consolidate historical Vertex integration reports into one archive. They remain tied to their original wheels and are not certification of version 0.27.0.
- Package remains Beta. Cyber/Robotics access, partner 404s, throttled operations and incomplete native service coverage are explicit release limitations; this release does not claim complete platform support.

## 0.26.0 — 2026-09-19

### GPT-Live WebSocket Stable subset

- Add validated PCM16 audio/context helpers and durable client delegation from GPT-Live to `Agent`, preserving approvals and rejecting duplicate delegation execution.
- Bound native Live sends and transport cleanup, enforce one reader, preserve startup failures during cleanup, and document finalization versus playback.
- Add synthetic audio/interruption/delegation fixtures, exact-wheel certification and a protected CI job. The documented WebSocket subset is Stable after a protected 6/6 GPT-Live certification; native WebRTC/resource operations remain Experimental.

### Changed

- Expose the existing `RealtimeGoAwayEvent` and `RealtimeSessionResumptionEvent` variants through the focused live namespace and root compatibility aliases; preserve their event discriminators.
- Promote normalized live-agent/realtime contracts to Stable through `zhivex_ai.live`, preserving existing root and experimental import aliases. Provider-native live integrations and package maturity are unchanged.
- Realtime event retention now raises on overrun rather than silently dropping events. Session shutdown cancels blocked receivers, bounds transport-close waits, and rejects sends after closure.
- Live agents fail on missing completion and provider failures, wait beyond tool-only responses and Gemini generation completion, and prevent repeated tool-call events from executing the same effect twice.

### Fixed

- Approval recovery across realtime/text runtimes now serializes assistant history as OpenAI output text and handles slotted Gemini tool errors. Gemini Live tool calls retain their origin and use the documented unsigned-history migration marker when resumed through GenerateContent, preserving real signatures when present.
- Wait for Gemini realtime setup acknowledgement before exposing a session; bound handshake cleanup. Preserve explicit manual turn detection for OpenAI audio input so client-finalized turns can disable automatic server commits.
- Enforce live response-step budgets and retain ordered agent trace events. Session updates preserve the last sent configuration on validation/send failures and serialize concurrent changes. Gemini rejects unsupported updates on an open connection before sending another setup message.
- Live verification: serialize OpenAI realtime tools with their own function schema instead of Responses-only fields; wait for assistant output after intermediate tool-turn completion; collect streamed assistant transcript fragments even when the provider emits no separate final transcript.
- Preserve the root agent's output type, mode, name, and description when resuming a human approval after a direct handoff. Invalid typed output now fails the continuation instead of completing with an unvalidated string; the delegated agent definition remains unchanged.
- Align the agent guide with the Stable classification and local guarantees of InMemory/SQLite agent stores.

## 0.25.0

### Added

- Native `qwen3.8-omni-flash` mixed image/audio/video input through Responses,
  including streaming, spatial audio metadata, callable tools, web search, and
  model-specific capability/catalog records. Reasoning budgets use Chat Completions;
  thinking with web search transparently collects the provider-required stream.
- Deterministic multimodal contracts, synthetic fixtures, and source/installed-wheel live smoke runners.

- September 16 source-backed catalog/contracts for DeepSeek Flash V4.1, Meta Spark 1.3, GPT Image 2.5 Sunburst/Flare, Gemini 3.8 Live/Extended Thinking, Lyria 3.5, and GPT-Live 1. No model inherits prior release certification.
- Beta native `provider.native.agent_sessions()` for OpenAI managed session creation, retrieval, listing, input/cancel events, SSE events, saved items and deletion; Experimental `provider.native.live()` for GPT-Live WebSocket startup, raw events, bounded finalization, WebRTC creation/fork, hangup and recordings.
- Beta Anthropic `provider.native.messages().compact(...)` with signed-block preservation and automatic beta headers on normalized replay/streaming. Applications decide when to replace history.
- Additive `ModelApiSurface="live"` and native support flags for Messages, managed Agent sessions, and GPT-Live.

### Changed

- Omni rejects unsupported hosted tools, non-user media, output audio, and native
  JSON Schema requests before sending; auto structured output uses prompting.

- DeepSeek recommends `deepseek-flash`; upstream redirects the deprecated Flash IDs to V4.1. Preserve requested IDs, enable user-image input, apply current V4.1 effort mapping, and validate effective top-p usage. Preserve V4 Pro's existing text contract.
- Gemini 3.8 Live defaults to audio; reject unsupported thinking settings and blocking tools on Extended Thinking. Preserve simultaneous audio/tool events and avoid reporting completion while interaction status is IN_PROGRESS.


## 0.24.0

### Release tooling

- Install locked dependencies with all extras in PyPI/TestPyPI build jobs and run release gates inside that environment. This includes `websockets` for Mypy after its move to the optional realtime extra, fixing the 0.24.0 publication build failure.

### Stable local persistence and catalog contracts

- Promote InMemory/SQLite agent run stores, local memory/checkpoint factories, `AgentMemoryState`, and `SummaryConfig` to Stable with explicit single-host, session-write, and recovery boundaries. Existing calls and persisted formats remain compatible.
- Promote `ModelCatalog`, `ModelCatalogEntry`, `create_model_catalog`, and their capability schemas to Stable. Export catalog metadata aliases and `ModelPricing` from `zhivex_ai` for supported typed construction.
- Keep `default_model_catalog`, provider capability discovery, middleware, audio, and the distribution itself in Beta. No migration is required for existing callers.

### Adoption and observability

- Fix durable human approval for Pydantic tool inputs by persisting JSON and revalidating the typed input on resume.

- Add a Beta `zhivex init` durable application scaffold and isolated wheel acceptance smoke for approval, restart, denial and cancellation.
- Restrict OTel attributes and omit exception payloads, stack traces and idempotency keys from observer spans.
- Add correlated OTLP recipes and reproducible cache/gateway and Postgres fencing budgets.

### Dependency compatibility

- Added uv.lock, locked development/CI installs, and isolated minimum-core, minimum-extras, and latest dependency tests on Python 3.11.
- Moved websockets to the Experimental realtime extra; install `zhivex-ai-sdk[realtime]` for the default websocket transport.
- Added httpx2 to development tools and raised pytest-asyncio to a pytest-9-compatible floor.
- Enabled scoped import, bugbear, async, and simplification lint rules for shared provider modules without changing exports.
- Bound current certification to the published 0.23.0 wheel hash and source revision; retained 0.22.0 evidence only as history. Local evidence also expires after 30 days.


### Added

- Linked the versioned Python guides and installed-wheel API reference on sdk.zhivex.ai, with documentation maintenance owned by the shared Astro portal.

- Added a versioned, fail-closed Tier-1 provider certification contract with strict JSON Schema validation, exact-wheel/source/workflow identity, per-target operations, sanitized diagnostics, and deterministic reports.
- Added a generated provider certification matrix that separates source-contract, installed-wheel, and live evidence while keeping Meta Standard, Meta Contributor, and vLLM deployment targets distinct.
- Added HU7 per-target exact-wheel policies and a protected manual workflow for the first Stable cohort: OpenAI, Anthropic, Azure OpenAI, Gemini, and Vertex.
- Added HU8 per-target exact-wheel policies for Qwen, Kimi/Moonshot, DeepSeek, Meta Standard, and a concrete vLLM deployment. The protected manual workflow now covers the complete ten-provider Tier-1 roster without conflating Meta Contributor with Meta Standard.

### Changed

- Extracted private OpenAI-compatible Responses normalization with characterization fixtures, preserving public exports and response shapes.

- Release smoke workflows now validate sanitized certification evidence before publication, and records older than 30 days automatically become `stale` instead of retaining `release-certified` status.
- Portable certification smokes now cover generation, streaming, structured output, and an agent tool loop with synthetic markers; unavailable Azure or Vertex credentials remain explicit blockers instead of changing the Tier-1 contract.
- Second-cohort smokes now execute streaming and structured output instead of inferring those operations from a flag. Required, blocked, failed, and unsupported operations are retained independently, including partial vLLM results and `portable-retrieval=unsupported` for Qwen, Kimi, and DeepSeek.
- The HU8 vLLM deployment now pins `Qwen/Qwen2.5-1.5B-Instruct` and documents the required Hermes automatic-tool parser flags. Its exact-wheel local run passes generation, streaming, structured output, portable retrieval, and the agent tool loop while remaining `integration-only` until the protected workflow runs.

### Fixed

- Fixed a live-certification false positive where Qwen, Kimi, DeepSeek, or vLLM could report portable operations without dispatching their streaming and structured-output canaries.

### Deprecated

- None.

### Removed

- None.


## 0.23.0

### Added

- Stable `HTTPTransport` and `aclose_default_clients` lifecycle APIs, plus explicit close/context management for built-in text, object, and agent streams.
- Optional `stream_buffer_size` retention limits with explicit consumer-overrun errors and a shared queue-free broadcaster. Full replay remains the default.
- Catalog references and offline request tests for GPT-6 Astra on OpenAI/Azure, Claude Fable/Mythos 5.1, Gemini 3.8 Flash on Gemini/Vertex, and Qwen3.8-Max-0902.
- Experimental DeepSeek V4 Flash Vision image URL/base64 inputs in user messages; standard V4 models remain text-only.
- `make catalog-freshness-check` for deterministic upcoming/expired pricing audits.

### Changed

- Prepared package version `0.23.0`; the distribution remains Beta.

- Extracted agent memory/checkpoint persistence into an internal module while preserving public imports; expanded Mypy to cover HTTP, SSE, catalog, persistence, and all provider adapters without skipped provider imports.
- Updated Sonnet 5 pricing from its current official model card and recorded Gemini 3.8 introductory price expiry. GPT-6 Astra tiered prices remain application-owned.

### Fixed

- Anthropic native structured output omits the unsupported `output_config.format.name` field, preventing HTTP 400 responses from the Messages API.
- Stream shutdown joins upstream work, including immediate object-stream cancellation; object event consumers now wait for notifications instead of busy polling.
- HTTP pools are scoped to event loops, with per-request timeouts rather than a retained pool for each timeout value.
- Gateway pricing tests use a fixed date and cover effective-window boundaries.
- Reject incompatible Astra, Fable/Mythos 5.1, and Gemini 3.8 reasoning/tool options before dispatch; preserve operation-aware Qwen routing for the new snapshot.

## 0.22.0

### Added

- Added `GatewayAttempt.error_type` and terminal `on_attempt` fields `attemptId`, `phase`, `terminal`, and `errorType` for deterministic correlation and typed metrics without parsing error text.
- Added typed `ModelCatalogEntry.capabilities` metadata and per-target `GatewayRouteDecision.target_evidence` covering the canonical model, routing source, score, recommendations, capabilities, availability, and resolved cost source.
- Added focused `zhivex_ai.catalog.ModelPricing` metadata with published input/output rates per million tokens, currency, source URL, effective windows, and conservative gateway conversion.

### Changed

- Bumped the package version to `0.22.0`; the distribution remains Beta and the existing Stable public surface remains backward compatible.
- `GatewayConfig.on_attempt` now emits one terminal `phase="finished"` payload for each executed retry or skipped target. The premature `ok=True`/`latencyMs=0` pre-call payload is no longer emitted; consumers that treated it as a start signal should migrate to terminal-event accounting.
- Provider refusals are recorded as `ok=False` attempts with `reason="provider_refusal"` and `error_type="refusal"` even when `fallback_on_refusal=False` returns the refusal response without trying another target.
- `GatewayConfig.model_catalog` is now typed as `ModelCatalog | None` and actively drives fallback scoring. Cataloged targets use maintained recommendation metadata instead of `pro`/`flash`/`lite` name heuristics; uncataloged targets retain the legacy heuristic as a compatibility path.
- Refreshed `default_model_catalog` against official provider sources on 2026-08-29, including Gemini/Vertex 3.7 Flash, Gemini Omni 1.1 Flash and Transcribe, Qwen3.8 Flash, current Claude lifecycle/prices, and explicit retired/deprecated records. Versions, snapshots, previews, and separately billed IDs are no longer modeled as aliases.
- Model catalogs now reject canonical/alias collisions, normalize collection fields to immutable tuples, and return defensive copies. Recommendations affect ranking only; they no longer imply capabilities.

### Fixed

- Gateway success events now include measured provider latency with a minimum one-millisecond representation for executed attempts, while policy skips retain zero latency.
- Gateway timeout, refusal, provider HTTP, transport, and generic provider failures now emit typed, sanitized terminal errors; generic exception messages are not copied into attempt telemetry.
- Synchronous or asynchronous `on_attempt` observer failures no longer change provider outcomes or trigger retries after successful external work.
- Cataloged targets now fail closed before provider invocation when required capability metadata is absent or false, while adapter capabilities remain a second runtime guard.
- Cataloged text routes now skip retired models and non-language API surfaces before adapter resolution; preview, limited, and deprecated fallbacks receive explicit ranking penalties. Expired typed catalog prices resolve as unknown under a budget.
- Cached generation now coalesces identical concurrent misses into one downstream call, keeps distinct keys independent, shields shared work from individual waiter cancellation, and removes in-flight entries after success or failure so retries remain possible.
- File-backed generation cache writes now fsync a same-directory temporary and publish with atomic replacement, preserve the previous value when publication fails, reject corrupt/symlinked/non-regular entries with `ValidationError`, and clean only a bounded set of cache-owned stale temporaries.

### Deprecated

- None.

### Removed

- None.

## 0.21.0

### Added

- Added provider/model gateway rates through `GatewayConfig.model_costs_per_1k_tokens` and machine-readable `GatewayAttempt.reason` / `on_attempt.reason` values for policy skips.

### Changed

- Bumped the package version to `0.21.0`; the distribution remains Beta and the existing Stable gateway surface remains backward compatible.

### Fixed

- Gateway routes with `max_cost_per_1k_tokens` now fail closed before adapter invocation when pricing is unknown or invalid, prefer model-specific rates over provider defaults, allow rates equal to the ceiling, and preserve unknown-price eligibility when no ceiling is configured.

### Deprecated

- `GatewayConfig.provider_costs_per_1k_tokens` is retained as a compatibility fallback but is deprecated in favor of provider/model rates or a reviewed model catalog.

### Removed

- None.

## 0.20.0

### Added

- Added explicit, auditable workflow checkpoint schema migration from v1 to v2 through `WorkflowCheckpointMigration`, `migrate_workflow_checkpoint(...)`, `migrate_workflow_checkpoint_payload(...)`, and CAS-backed `migrate_workflow_run_checkpoint(...)`.
- Added a version-pinned release smoke policy for OpenAI and Meta, exact-wheel SHA256 evidence, and full Meta Contributor smoke coverage for generation, streaming, structured output, portable retrieval, and an agent tool loop. The synthetic release gate uses `gpt-5.6-luna` and `muse-spark-1.2-contributor` to control cost; it does not promote Contributor to Stable or certify Standard.
- Added a mandatory installed-wheel Postgres workflow smoke to CI and both publication workflows.

### Changed

- Promoted the declarative and durable workflow core, state stores, leases/fencing, resume/fork/cancel, migration helpers, callback envelope, and typed workflow failures to Stable. The DBOS, Temporal, Prefect, and Restate named adapter factories remain Beta because they do not provide certified engine integrations.
- Promoted `JsonValue` to Stable because it is part of persisted workflow state and multiple existing Stable annotations.
- Bumped the package version to `0.20.0`; the distribution remains a Beta package with an expanded Stable API cohort.

### Fixed

- Closed the `0.19.0` release-certification gap that allowed Meta to be omitted from the protected exact-artifact smoke after `create_meta()` became Tier-1. The mandatory 0.20.0 canary is Contributor and therefore records adapter evidence without claiming exact-artifact Standard certification.
- Raised the Meta Contributor certification ceiling to 512 output tokens while keeping `reasoning_effort="low"`; live verification showed the model can consume more than 128 output tokens on hidden reasoning and otherwise complete without a visible streaming delta.

### Deprecated

- None.

### Removed

- None.

## 0.19.0

### Added

- Added focused public namespaces for optional and incubating capabilities: `zhivex_ai.evals`, `zhivex_ai.workflows`, `zhivex_ai.integrations` / `zhivex_ai.integrations.protocols`, and `zhivex_ai.experimental`. Existing top-level imports remain available for compatibility.
- Added `docs/SCOPE.md` as the normative agent-first product boundary, including extension ownership, application responsibilities, provider-evidence definitions, and core non-goals.
- Added fail-closed provider evidence metadata through `ProviderSupportRow.evidence_status`. Portable providers default to `contract-supported`; only separately validated release evidence can mark an exact provider as `release-certified`.
- Added a minimal `examples/agents/quickstart_agent.py` journey for one portable agent with one application-owned typed tool.
- Promoted Meta Model API to the Tier-1 shared provider contract for Standard `muse-spark-1.2`, covering portable text generation, streaming, structured output, callable tools, real agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`.

### Changed

- Recentered the README, quickstart, examples index, parity matrix, production guidance, support policy, and versioning guidance on the portable agent runtime. Workflows, evaluations, protocol hosting, packaged skills, the general CLI/playground, provider-native resource clients, and realtime are now presented as focused extensions rather than prerequisites.
- Updated package metadata to describe the project as a provider-portable Python runtime for reliable AI agents.
- The generated provider matrix now separates contract coverage from release certification and never infers live evidence from Tier-1 membership.
- Froze accidental expansion of the compatibility package root with a public-contract snapshot; new Beta and Experimental APIs should use focused namespaces by default.
- Bumped the package version to `0.19.0` because promoting `create_meta()` from Beta to the Stable Tier-1 provider surface is an additive compatibility commitment. Meta Files, raw Responses, hosted-tool helpers, Contributor, and multimodal native behavior remain Beta.

### Fixed

- Clarified that Meta's Stable portable retrieval injects bounded application-owned `PortableDocument` text through Chat Completions and does not promote Meta Files, hosted search, or raw Responses beyond Beta.

### Deprecated

- None.

### Removed

- None.

## 0.18.2

### Added

- None.

### Changed

- Bumped the package version to `0.18.2` for the PyPI publisher recovery; public API stability and provider-support classifications are unchanged from `0.18.1`.

### Fixed

- Updated the commit-pinned PyPI and TestPyPI publisher to `v1.14.2`, whose bundled Twine 7 accepts Core Metadata 2.5 emitted by current build tooling.
- Added a release regression contract that keeps both publication workflows on the Metadata 2.5-compatible publisher.

### Deprecated

- None.

### Removed

- None.

## 0.18.1

### Added

- None.

### Changed

- Bumped the package version to `0.18.1` for the release-workflow recovery; public API stability and provider-support classifications are unchanged from `0.18.0`.

### Fixed

- Provisioned a pinned `uv` executable in CI, PyPI, and TestPyPI workflows before dependency auditing, and aligned regular CI with the same `security-check` invoked by `release-check`.
- Added a release-workflow regression contract so a missing or drifting `uv` setup cannot silently leave ordinary CI green while tagged publication fails.

### Deprecated

- None.

### Removed

- None.

## 0.18.0

### Added

- Added Beta portable `create_meta()` support for Meta Model API Muse Spark through Chat Completions and Responses, including text/streaming, JSON Schema output, callable and hosted tools, files, continuation, catalog metadata, gateway typing, optional live smoke, and offline contracts. Meta remains non-Tier-1 and no live certification is implied.
- Added Muse Spark direct catalog entries, conservative Muse Glimmer routes for vLLM/Ollama/OpenRouter, and official Llama 4 Scout/Maverick vLLM references. Glimmer is modeled as one tool call per turn without parallel tools or a guaranteed structured-output contract; Llama 4 remains host/open-weight rather than a direct Meta Model API claim.
- Added beta top-level exports for `GenerateResult`, `ModelGenerateInput`, and `JsonValue` so runnable examples can use the documented `zhivex_ai` entrypoint without deep imports.
- Added typed `@tool` decorator forms with annotation-derived input/output schemas, per-tool input/output guardrails, and cooperative cancellation through `ToolExecutionContext`.
- Added beta `AgentCancellationToken` propagation across run, stream, resume, subagent, group, and realtime paths, plus bounded concurrency, per-member timeouts, fail-fast cancellation, shared dependencies, and deterministic idempotency keys for `run_agent_group(...)`.
- Added finite Wilson 95% confidence bounds for evaluation pass rate and sample latency standard deviation as built-in report and gate metrics.

### Changed

- Bumped the package version to `0.18.0`; the package remains Beta, Meta remains a Beta non-Tier-1 provider, and the newly added tool, cancellation, evaluation, and realtime surfaces retain the stability levels documented in `STABILITY.md`.
- Reclassified the non-portable `create_bedrock()`, `create_openrouter()`, and `create_ollama()` factories as Experimental, matching the stability policy for native-only and compatibility providers.
- Clarified that tier-1 is an offline contract/support classification and that live certification must be attributed to the exact provider, model, operation, and release SHA that was smoked.
- Extended model-catalog entries with API surface, availability, region, evidence level, and source metadata; added the current stable Gemini/Vertex `gemini-3.6-flash` and `gemini-3.5-flash-lite` references.
- Clarified that `judge_agent_evaluation(...)` is the deterministic expectation-based case pass rate; application-supplied synchronous or asynchronous judges remain the provider-agnostic extension point.
- Hardened experimental `stream_live_agent(...)` with run-store state, atomic idempotency reuse, durable human-approval suspension/resume, middleware, tool timeout semantics, run limits, and cooperative or durable cancellation boundaries.

### Fixed

- Updated the strict live agent smoke budgets for OpenAI GPT-5.6 Luna and Meta Muse Spark: Luna no longer receives unsupported `temperature`, while Muse uses low reasoning effort with enough output budget to reach deterministic text and tool results.
- Removed internal `zhivex_ai.*` deep imports from runnable examples and added a documentation regression test that keeps examples on the top-level package.
- Corrected Qwen Responses documentation to describe `input_text` / `input_image` request content, aligned the tier-1 Gemini example with every supported API-key alias, and refreshed current-version wording in production guidance.
- Added fail-fast validation for unsupported custom sampling and assistant-prefill requests on Gemini/Vertex `gemini-3.6-flash` and `gemini-3.5-flash-lite`, plus current Gemini Interactions request/response contracts.
- Tool guardrails now run before approval and execution, transformed input is revalidated, approval fingerprints include guardrail callables, resumed tools enforce output guardrails/timeouts, and policy failures fail closed without exposing internal exception details.
- Realtime agent tools now preserve unknown-outcome timeout errors, persist terminal state with optimistic concurrency, and merge agent tools into an explicit realtime session config when it does not provide its own tool set.

### Deprecated

- None.

### Removed

- None.

## 0.17.0

### Added

- Added pay-as-you-go GA `qwen3.8-max` catalog, tier-1 contract, documentation, example, and offline provider-test coverage for text, streaming, reasoning, image/video understanding, callable tools, and the announced hosted web/code/image-search tools.
- Added explicit `definition_revision` identities for workflow steps and edges so application-owned configuration and closure changes can invalidate durable resumes without relying on Python source inspection.
- Added typed beta workflow failures: `WorkflowConflictError`, `WorkflowLeaseLostError`, `WorkflowDefinitionMismatchError`, `WorkflowRunNotFoundError`, and `WorkflowInterruptError`.

### Changed

- Bumped the package version to `0.17.0`; workflow graphs and external runtime adapters remain Beta while the unavoidable portable foundation/result DTOs listed in `STABILITY.md` move to Stable.
- Qwen3.8 Max now selects the official Responses transport for text, images, reasoning efforts, functions, and hosted tools, and selects Chat Completions only for native JSON Schema output, image/video `FilePart` input, or reasoning token budgets. Structured output disables thinking, and Chat `reasoning_content` is preserved across model turns.
- Qwen live smoke now disables thinking for the deterministic short marker and agent-tool checks so the GA model's default `xhigh` reasoning does not consume the output budget.
- Postgres workflow stores now use bounded lazy `asyncpg` pools, accept an application-owned pool, support explicit namespaces, expose `close()` and async context-manager lifecycle, and record a checked backend schema version.
- Promoted the portable model/result DTOs that are unavoidable through stable foundation and agent return types from Beta to Stable, without expanding provider-native guarantees.

### Fixed

- Updated Qwen mixed text/image Responses payloads to the current `input_text` / `input_image` wire format and preserved streamed Qwen reasoning-summary deltas as provider data.
- Disabled Qwen3.8 Max's implicit thinking when required or named tool choice is routed through Chat Completions, while still rejecting forced tools when reasoning is explicitly enabled.
- Made lease validation and checkpoint append one atomic fenced operation for built-in in-memory, SQLite, and Postgres workflow backends, preventing a stale worker from committing after ownership changes.
- Postgres workflow leases now use the database server clock by default for acquire, renew, validation, and fenced writes, avoiding application-host clock skew.
- Added a checked v0.15 checkpoint fixture covering deserialize, canonical reserialize, resume, fork, and the legacy definition digest.

### Deprecated

- None.

### Removed

- None.

## 0.16.0

### Added

- Added beta multi-variant agent evaluation experiments with synchronous/asynchronous custom metrics, higher/lower-is-better direction, baseline comparison, minimum/maximum thresholds, regression gates, and strict finite-JSON CI artifacts.
- Added repeated evaluation trials with bounded concurrency, deterministic ordering, monotonic latency, token/cost metrics, redacted trajectories, trace-to-dataset curation hooks, schema-versioned JSON, and JUnit XML artifacts.
- Added beta A2A v1 Agent Card and in-process task/artifact adapters plus official `a2a-sdk` REST and JSON-RPC server wiring with v0.3 compatibility disabled.
- Added beta AG-UI run, text, tool, finish, and error event translation with official `ag-ui-protocol` SSE encoding.
- Added beta `ResponsesAgentHost` and `create_responses_app(...)` for a constrained OpenAI Responses-compatible text/message create and streaming endpoint over server-owned agent aliases.
- Added protocol invocation/run-option contracts, finite request/content limits, sanitized error mapping, lifecycle callbacks, Responses event-store/replay contracts, and injectable A2A task/context/queue infrastructure.
- Added the beta `zhivex` CLI for agent inspect, run, eval, Responses/A2A serve, and a loopback-first local playground.
- Added workflow execution leases with heartbeat and fencing for in-memory, SQLite, and Postgres deployments, cooperative cancellation, and persisted adapter suspension/cancellation semantics.
- Added root agent-run, model, tool, and handoff telemetry attributes plus trace duration fields for latency correlation.
- Added protocol, evaluation, CLI, production-boundary, observability, and `0.16.0` release-plan documentation.

### Changed

- Bumped the package version to `0.16.0` while keeping the package and all newly introduced protocol/evaluation/CLI surfaces in Beta.
- Added optional `a2a` and `ag-ui` dependency groups for the supported official protocol implementations.
- The evaluation mock language model now returns a valid async stream handle so the same fixture can exercise `stream_agent(...)` and protocol adapters.
- The local playground now rejects non-loopback binds; remote hosting must use the protocol server behind application-owned authentication and deployment controls.

### Fixed

- Prevented caller metadata from overriding workflow-internal interrupt resolution state.
- Preserved stable workflow step/tool idempotency identity and step metadata keys when resuming a suspended tool approval.
- Reconciled concurrent idempotent workflow starts to the winning checkpoint instead of surfacing the losing append conflict.
- Rejected unsupported Responses request/message/content fields instead of silently ignoring them, enforced actual body limits, and sanitized protocol failures by default.
- Validated streaming Responses requests and model aliases before starting SSE so malformed requests and unknown aliases retain their JSON `400`/`404` responses.
- Prevented active or stale workflow workers from recovering or committing through an invalid execution lease.
- Sanitized repository, home, temporary, and Python installation paths in generated release evidence, including existing evidence repaired with `--sanitize-existing`.

### Deprecated

- None.

### Removed

- None.

## 0.15.0

### Added

- Added beta durable workflow graphs through `WorkflowBuilder`, `WorkflowGraph`, `WorkflowEdge`, persisted routing decisions, bounded parallel execution, explicit entrypoints, and fail-closed definition version and digest validation.
- Added beta append-only `WorkflowCheckpoint` history with optimistic sequence checks, JSON serialization helpers, workflow idempotency lookup, fork lineage, and in-memory, SQLite, and Postgres checkpoint stores.
- Added beta `resume_workflow(...)` for explicit workflow interrupts and suspended agent approvals, plus `fork_workflow(...)` for starting a new run from a selected checkpoint without rewriting source history.
- Added beta step-level `WorkflowRetryPolicy` with stable logical step identity across attempts. Existing `WorkflowStep.max_retries` remains the model/provider retry setting passed to `run_agent(...)`.
- Added beta functional graph steps through `WorkflowFunctionContext`, `WorkflowFunctionResult`, and sync/async `WorkflowFunctionExecutor`, with ephemeral dependencies and finite-JSON durable output/state patches.
- Added beta callback adapter contracts with versioned `WorkflowStepRequest` and `WorkflowStepOutcome` envelopes, executor registration, and conservative capability metadata for DBOS, Temporal, Prefect, and Restate integration code.
- Added a runnable offline durable graph example covering SQLite process-style reconstruction, resume, and fork.

### Changed

- Workflow results can expose their canonical workflow checkpoint and fork lineage while preserving the existing `state_snapshot` projection for replay and observability compatibility.
- Workflow tool execution propagates a stable logical step idempotency prefix so application tools can deduplicate retries and resumed work.
- Bumped the package version to `0.15.0` while keeping the package and all new durable-workflow APIs in Beta.

### Fixed

- Persisted graph edge decisions are reused after recovery instead of re-running already recorded branch conditions.
- Checkpoint stores reject stale sequence updates, definition drift, duplicate checkpoint identities, and cross-run idempotency-key reuse.

### Deprecated

- None.

### Removed

- None.

## 0.14.0

### Added

- Added generic `Agent[DepsT, OutputT]`, `AgentContext[DepsT]`, `ToolExecutionContext[DepsT]`, and typed `AgentRunResult.output` / `AgentStreamResult.collect()` contracts.
- Added sync or async dynamic agent instructions resolved once per agent segment with access to run dependencies and session context.
- Added agent-level structured outputs through `output_type`, with native provider schemas when available and schema-guided prompted fallback otherwise.
- Added stable `AgentHooks` lifecycle callbacks for agents, physical model calls, tools, approvals, handoffs, and terminal errors.
- Added stable agent run middleware through `AgentMiddleware`, `AgentRunRequest`, and runtime-, call-, or agent-level middleware stacks.
- Added top-level static typing declarations and a consumer mypy contract so documented `zhivex_ai` imports preserve generic inference.

### Changed

- Promoted `AgentContext` to the stable public surface and exported `AgentObserver` to match the stable runtime signatures that already accepted it.
- Propagated application-owned dependencies across tools, direct handoffs, native subagent tools, streaming, idempotent reuse, approval resume, and experimental realtime runs without serializing them into durable state.
- Defined the root agent's `output_type` as the output contract for the complete run, including terminal responses produced after handoffs.
- Bumped the package version to `0.14.0` while keeping the package in Beta.

### Fixed

- Dynamic system instructions are removed from stored session transcripts using the exact string resolved for that segment.
- Idempotent run reuse revalidates the stored text against the root typed-output contract instead of returning an untyped-only result.

### Deprecated

- None.

### Removed

- None.

## 0.13.0

### Added

- Added stable `create_deepseek()` support for current DeepSeek V4 Chat Completions, including text generation, streaming, JSON structured output, callable tools, reasoning controls, replay-safe `reasoning_content`, provider usage metadata, and retry/error handling.
- Added DeepSeek tier-1 contracts, gateway routing metadata, model catalog entries, live and installed-wheel smoke coverage, release workflow configuration, and runnable examples.

### Changed

- Promoted DeepSeek to the tier-1 portable provider set while keeping unsupported vision, files, embeddings, audio, moderation, and hosted-tool surfaces explicit.
- Bumped the package version to `0.13.0` for the DeepSeek provider release.

### Fixed

- None.

### Deprecated

- None.

### Removed

- None.

## 0.12.1

### Added

- Added direct Anthropic Claude Opus 5 catalog guidance and request-contract coverage for `claude-opus-5`.
- Added Opus 5 coverage for adaptive effort, disabled thinking, forced tool choice, intermediate system sections, refusals, context limits, and installed-wheel live smoke configuration.

### Changed

- Bumped the package version to `0.12.1` while keeping the package in Beta.
- Anthropic Fast mode now adds its required beta header automatically.
- Anthropic live agent smoke omits incompatible temperature sampling and uses a larger output-token budget.

### Fixed

- Preserved interleaved Anthropic thinking and redacted-thinking blocks, including signatures and ordering, across non-streaming and SSE tool loops.
- Prevented inherited Anthropic tool-call metadata from replaying the original `tool_use` block inside the following user tool-result message.
- Validated the final merged Opus 5 thinking/effort configuration so disabled thinking cannot be combined with `xhigh` or `max`.
- Rejected unsupported Opus 5 assistant prefill, manual thinking budgets, non-default sampling, and server-side Web Fetch before dispatch, including token counting.
- Preserved Anthropic refusal details, normalized context-window exhaustion to `length`, and discarded collected partial streaming text when the final result is a refusal.
- Tightened mid-conversation system-section placement to require a preceding user message or completed server-tool result.

### Deprecated

- None.

### Removed

- None.

## 0.12.0

### Added

- Added current catalog guidance for OpenAI/Azure GPT-5.6 Sol/Terra/Luna, restricted-access Anthropic Claude Mythos 5, Gemini Omni Flash and Flash-Lite Image, multimodal Qwen3.7 Max, and Kimi K3.
- Added beta `openai_programmatic_tool_calling_tool()` plus callable-tool `output_schema` and `allowed_callers` mapping, including replay-safe `program`, nested `caller`, function-output, and `program_output` handling.
- Added beta `anthropic_web_fetch_tool()` with the current Anthropic web-fetch contract.
- Added a `0.12.0` release plan focused on current provider contracts and model guidance.
- Added a production-oriented agent onboarding guide, explicit stable exports for agent results/streams, tools, handoffs, Qwen, and Kimi, plus strict live-smoke and install-from-artifact release gates.
- Added an opt-in strict agent-first live smoke that executes `run_agent(...)`, validates a real local tool call/result loop, and redacts configured secrets from failure output.
- Added isolated Postgres integration coverage for complete agent persistence plus concurrent idempotency and approval claims.
- Added versioned, revisioned `AgentRunState` persistence and explicit stale approval-resume claim reconciliation with `fail_agent_run_resume_claim(...)`.
- Added `AgentRunCancelled`, raised when an operator cancellation atomically wins against an active worker.
- Added `AgentEventDeliveryError`, which identifies the run/event and whether durable terminal state was already committed when an application callback failed.
- Added `ToolExecutionOutcomeUnknown` and idempotency/deadline fields on `ToolExecutionContext` so timed-out external operations are explicit and reconcilable.

### Changed

- Bumped the package version to `0.12.0` while keeping the package in Beta.
- Updated Qwen Responses reasoning to send all seven supported `reasoning.effort` values instead of deprecated `enable_thinking`.
- Updated Qwen Responses to use Alibaba Cloud Model Studio's current `/compatible-mode/v1/responses` path, validate Web Extractor/tool-choice constraints before requests, and document regional Batch model limits.
- Updated Anthropic hosted-tool defaults to `web_search_20260318`, `web_fetch_20260318`, and GA `code_execution_20260521`; expanded adaptive-thinking and mid-conversation system-message rules for current model families.
- Updated Kimi K3 to its distinct always-on reasoning contract with `reasoning_effort=low|high|max`, multimodal inputs, strict structured output, sampling validation, and reasoning-content continuation.
- Updated recommended OpenAI examples to GPT-5.6 Terra while keeping older catalog entries available for compatibility.
- Agent safety policies now apply configured redaction, execution options, and step/tool budgets to the actual runtime instead of acting only as descriptive helpers.
- Remote HTTP and MCP tools now require approval by default; only an explicit HTTP opt-out or an exact MCP `trusted_tools` allowlist entry grants trust.
- Tool timeouts now stop agent execution instead of allowing the model to continue after a side effect whose outcome is uncertain.
- Workflow suspension is represented explicitly and `fail_fast` cancels cooperative sibling tasks instead of letting pending branches continue.
- Built-in run stores now enforce compare-and-swap updates, atomic cancellation, terminal-state immutability, and unique non-null idempotency keys.

### Fixed

- Corrected current Gemini/Veo, Qwen snapshot, retired Anthropic Sonnet, and deprecated Imagen catalog guidance.
- Fixed Qwen mixed text/image Responses inputs to emit `input_text` alongside `input_image`.
- Fixed Qwen TTS downloads by upgrading allowlisted official signed HTTP URLs to HTTPS before the existing SSRF/host validation, without permitting untrusted hosts.
- Fixed Qwen live agent smoke schemas to use closed Pydantic objects and accept the exact success token with or without its optional final period.
- Preserved provider metadata on tool execution results so nested programmatic calls keep their `caller` linkage through serialization and replay.
- Made idempotency-key acquisition atomic in built-in run stores and restored the original persisted session/run identity when a key is reused.
- Bound durable approvals to a fingerprint of the complete tool definition and executor state, and reject legacy or changed tools before side effects run.
- Prevented a late worker completion from overwriting a run that an operator already cancelled.
- Prevented event callback failures from rewriting an already committed terminal run, and persist an explicit failed run when delivery fails before the terminal commit.
- Preflighted approval-claim recovery capabilities before executing resumed tools and reconciled a parent claim when its resumed child is cancelled.
- Kept the base custom `AgentRunStore` protocol source-compatible; atomic idempotency, cancellation, approval, and reconciliation methods are capability contracts required only when those features are used.
- Preserved completed tool results when a later call in the same model response suspends for approval; approval-capable batches execute sequentially so later side effects cannot race ahead.
- Redacted remote/MCP credentials, sensitive URLs, provider options, and raw responses from persisted checkpoints and checkpoint events.
- Accumulated usage, steps, tool results, artifacts, provider/model identity, and wall-clock limits across direct handoffs.
- Propagated MCP `isError` results as tool failures, moved blocking synchronous tools off the event loop, and made absent approval-policy decisions fail closed.
- Hardened release workflows to verify exact-version wheel/sdist metadata, tag ancestry, optional extras, Postgres dependencies, strict smoke execution, Twine checks, and PyPI/TestPyPI pre-publish gates.
- Blocked PyPI/TestPyPI Trusted Publisher jobs on a protected, installed-wheel agent tool smoke against at least one configured real provider.
- Raised optional API/MCP and development `click` floors to exclude the affected 8.3.2 release reported by the release security gate.

### Deprecated

- None.

### Removed

- None.

## 0.11.0

### Added

- Added durable human-in-the-loop agent approvals with `ApprovalDecision.require_human(...)`, persisted `PendingApproval` records, `get_pending_agent_approvals(...)`, and `resume_agent_run(...)`.
- Added `UIMessageToolApprovalChunk` so `to_ui_message_stream(...)` can preserve agent approval requests for frontend/SSE consumers.
- Added current catalog guidance for OpenAI GPT Realtime 2.1, Azure OpenAI `gpt-chat-latest`, Anthropic Claude Sonnet 5, and stable Gemini/Vertex `gemini-3.1-flash-lite`.
- Added a `0.11.0` release plan focused on production agent apps.

### Changed

- Bumped the package version to `0.11.0` while keeping the package in Beta.
- Added `stream_agent(..., idempotency_key=...)` parity with `run_agent(...)` for retry-safe streaming agent APIs backed by run stores.
- Promoted the local-tool approval lifecycle types and helpers into the documented stable surface when backed by the production run-store contract.
- Clarified production agent docs around suspended runs, pending approvals, and the distinction between `resume_agent(...)` and `resume_agent_run(...)`.
- Updated Anthropic Sonnet 5 reasoning support to use the adaptive-thinking `ReasoningConfig(effort=...)` path.
- Clarified that GPT-5.6 is not promoted into default OpenAI catalog guidance while official availability remains limited preview.

### Fixed

- Preserved serialized `AgentRunStep.messages` when deserializing stored run state so suspended runs retain enough context for approval resume and audit.
- Covered durable approval denial/resume behavior so rejected pending approvals persist as denied tool results and clear the pending queue.
- Normalized all Gemini callable-tool schemas before sending `functionDeclarations`, so strict Pydantic schemas with `additionalProperties: false` work in live agent tool loops.
- Raised known-vulnerable optional/development and CI tooling floors, including `setuptools>=83.0.0`, and added a dependency-audit release gate.
- Split package building from trusted publishing so only protected publish jobs receive PyPI OIDC permission, with GitHub Actions pinned to immutable commits.
- Release evidence now records the source commit, working-tree state, tool versions, and SHA256 digests for built artifacts.
- Required local-tool approvals now fail closed when no `approval_policy` is configured.
- Approval resume now atomically claims pending work in the in-memory, SQLite, and Postgres run stores, preventing concurrent workers from executing the same approved tool twice.
- Packaged-skill registry installs now require explicit remote-code trust, HTTPS/same-origin artifacts, bounded downloads and extraction, safe archive paths, and an installed-content checksum; generated agent tools also require approval for code execution, while skill permissions are documented as guardrails rather than an OS sandbox.
- Provider-returned download URLs now reject legacy numeric/private hosts and Qwen audio downloads are constrained to the configured provider host or Alibaba Cloud domains.
- HTTP response and UI-message request limits are enforced incrementally while data is read instead of after an unbounded buffer allocation.
- The production FastAPI agent example now fails closed on authentication/tenant/model configuration and applies tenant-scoped storage, bounded inputs, sanitized gateway attempts, and rate limiting.
- Hardened beta skill packages with explicit remote-code trust, HTTPS-only remote registries outside loopback, bounded downloads/extraction, archive and package-path validation, lockfile content verification, and entrypoint imports covered by the declared network policy.

### Deprecated

- None.

### Removed

- None.

## 0.10.0

### Added

- Added a `0.10.0` release plan focused on GA-candidate groundwork while keeping the package in Beta.

### Changed

- Bumped the package version to `0.10.0` while keeping the package in Beta.
- Promoted the production run-state, Postgres run-store, run serialization, cancellation, replay, and run-snapshot helpers into the documented stable surface.
- Clarified that in-memory and SQLite run stores, workflow agents, packaged skills, provider-managed approvals, trace artifacts, evaluation reports, and safety/redaction/budget helpers remain beta.
- Updated production API guidance so the tier-1 provider set includes OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex, Qwen, Kimi/Moonshot, and vLLM.

### Fixed

- Corrected gateway production docs to reflect that `GatewayConfig.fallback_on_refusal` defaults to `False` and fallback-on-refusal must be explicitly enabled.

### Deprecated

- None.

### Removed

- None.

## 0.9.0

### Added

- Production examples now include a FastAPI agent API boundary and an offline worker resume/idempotency boundary.
- `scripts/collect_release_evidence.py` and `make release-evidence` now generate release gate evidence under `docs/releases/<version>-evidence.md`.
- Anthropic support now tracks Claude Opus 4.8 (`claude-opus-4-8`), including native `reasoning.effort` mapping, adaptive thinking for Opus 4.7/4.8, and Opus 4.8 mid-conversation system messages.
- Anthropic support now tracks Claude Fable 5 (`claude-fable-5`) with adaptive-thinking request validation, refusal finish-reason normalization, and model-catalog guidance.
- Model catalog support for current OpenAI/Azure OpenAI GPT Realtime 2, GPT Image 2, Azure GPT-5.5, and text-embedding-3 reference IDs.
- Model catalog support for current Gemini/Vertex Gemini 3.5 Flash, Gemini 3.1 live/image/TTS, Imagen 4, Veo 3.1, and Lyria 3 reference IDs.
- Gemini realtime support now tracks Gemini 3.5 Live Translate (`gemini-3.5-live-translate-preview`) with typed translation config, audio-only validation, browser-token constraints, and model-catalog guidance.
- Model catalog support for current Qwen3.7 Max/Plus reference IDs while retaining Qwen3.6 and Qwen3.5 aliases.

### Changed

- Bumped the package version to `0.9.0` while keeping the package in Beta.
- `GatewayConfig.fallback_on_refusal` now defaults to `False`; set `fallback_on_refusal=True` to retry provider refusals on fallback targets.
- Gateway routing now emits `on_attempt` payloads for skipped targets, including missing adapters, capability skips, vision skips, and cost-budget skips.
- Gateway routing can now fail fast on missing provider adapters with `GatewayConfig(fail_on_missing_adapter=True)`.
- Updated OpenAI, Gemini, and Vertex examples/tests to use current realtime, image, and media model IDs while keeping OpenAI/Azure Sora or video-generation clients out of scope.
- Updated Qwen docs/examples/tests to use Qwen3.7 Plus as the current balanced reference model.

### Fixed

- Skill entrypoint tools no longer rebase `project_root` from absolute `output_path` values, and generated skill tools now propagate filesystem/network permission metadata for approval policies.
- Gemini resumable uploads and Qwen speech audio downloads now validate provider-returned URLs before sending user bytes or fetching generated media.
- Provider HTTP errors now redact sensitive response-body fields before formatting exceptions, gateway attempt payloads, and log-friendly messages.
- HTTP, SSE, realtime, UI-message parsing, and OpenAI-compatible audio streaming paths now apply defensive timeout, size, history, or raw-event caps.
- Gemini Files API get/delete now normalize official `files/*` names correctly instead of constructing duplicate `/files/files/*` paths.

### Deprecated

- None.

### Removed

- None.

## 0.8.0

### Added

- Gemini now exposes beta explicit context caching through `create_gemini().caches()`, including create/get/list/update/delete helpers and top-level `CachedContent` types.
- Azure OpenAI now supports Microsoft Entra ID authentication via `entra_token` or `entra_token_provider` on `create_azure_openai(...)`, covering generation, lifecycle clients, and realtime bootstrap without adding an `azure-identity` dependency.
- Qwen and Kimi/Moonshot are now tier-1 portable providers for text generation, streaming, structured output, and callable tools through `provider("model-id")`.
- Qwen now exposes OpenAI-compatible native Files and Batch clients through `provider.files()` and `provider.batches()` while keeping File Search as a hosted Responses tool with `vector_store_ids`.
- Tier-1 examples, live smoke configuration, provider support metadata, and shared contract tests now include Qwen and Kimi.

### Changed

- Azure OpenAI credential configuration now fails fast when API key and Entra ID authentication are both configured.
- Bumped the package version to `0.8.0`.
- Regenerated the provider support matrix for the expanded tier-1 set.
- Kept Qwen hosted tools, Qwen ASR/TTS, Kimi Files/Batch/token counting, and Kimi Formulas as native/provider-specific beta surfaces rather than portable guarantees.

### Fixed

- Gemini function-calling now preserves official `functionCall.id` values and sends matching `functionResponse.id` values for Gemini 3 tool loops.
- Validated Postgres agent run-store table prefixes with the same SQL identifier rule used by the Postgres memory and checkpoint stores.
- Updated FastAPI integration examples so provider HTTP failures return sanitized client messages instead of upstream response-body snippets.

### Deprecated

- None.

### Removed

- None.

## 0.7.0

### Added

- Azure OpenAI now exposes beta native lifecycle clients for `provider.responses()`, `provider.conversations()`, and `provider.file_search_stores()` through the existing OpenAI-compatible `/openai/v1` route and Azure `api-key` authentication.

### Changed

- Updated the generated provider support matrix so Azure OpenAI reports native File Search, Responses, and Conversations support while keeping OpenAI-only clients such as Containers and Skills out of the Azure bundle.
- Prepared release evidence for the beta line, including fresh local validation, artifact verification, support-matrix review, and documented live-smoke skips.
- Updated release instructions so the current package version and tag examples point at `0.7.0`.
- Bumped the package version to `0.7.0`.

### Fixed

- Corrected stale release-guide references that still described the old `0.5.0` publishing path.

### Deprecated

- None.

### Removed

- None.

## 0.6.0

### Added

- Machine-readable API stability manifest in `src/zhivex_ai/api_stability.py`, with drift tests covering every symbol exported by `zhivex_ai.__all__`.
- `py.typed` packaging marker so downstream type checkers can treat the package as typed.
- Grouped local test targets for contract, core, providers, examples, and agent/workflow checks.
- Tier-1 vLLM support with `create_vllm(...)`, covering the SDK's OpenAI-compatible text, streaming, structured output/tools, embeddings, transcription, and realtime ASR primitives.
- Provider-agnostic agent skills with `Agent(..., skills=...)`, `skill(...)`, `load_skill(...)`, and `discover_skills(...)`.
- `SKILL.md` loading with optional `agents/openai.yaml` metadata for display text, implicit-invocation policy, and MCP dependency discovery.
- Agent-skills example coverage in `examples/agents/skills.py`.
- Sticky skill persistence through agent sessions plus `AgentSkillActivatedEvent` and `AgentSkillSkippedEvent` observability hooks.
- Explicit session helpers `set_agent_session_skills(...)` and `clear_agent_session_skills(...)` for replacing or clearing sticky skills without editing metadata manually.
- Declarative production policies for agent skills: `priority`, `triggers`, `anti_triggers`, provider/model allowlists, non-sticky skills, dependency failure modes, and session introspection with `get_agent_session_skills(...)`.
- Beta packaged-skill support with `skill.yaml`, `load_skill_package(...)`, `validate_skill(...)`, `install_skill(...)`, `list_installed_skills(...)`, `run_skill(...)`, and `publish_skill(...)`.
- Project-level skills manifests and lockfiles in `.agents/skills.toml` and `.agents/skills.lock.toml`, plus cache installs under `~/.zhivex/skills/`.
- Static HTTP skill-registry publishing via `publish_skill(...)` and the `zhivex-skills` CLI.
- Packaged-skill runtime artifacts in `AgentRunResult.artifacts` plus beta observability events for package resolution, dependency checks, executions, and created artifacts.
- The first official packaged skill: `docx`, powered by `python-docx`.
- Beta provider agent capability metadata with `AgentCapabilities`, `AgentSupportTier`, `get_agent_capabilities(...)`, `get_agent_support_tier(...)`, and an agent-capabilities section in the generated support matrix.
- Beta first-class hosted tools with `HostedToolDefinition`, `HostedToolClass`, `hosted_tool(...)`, hosted-tool inspectors, `ProviderDataPart`, `provider_data_part(...)`, OpenAI/Azure MCP approval-response helpers, and native provider mapping for OpenAI, Azure OpenAI, Gemini, Vertex, and Anthropic.
- Beta hosted-tool phase 2 coverage with shared fail-fast validation, typed OpenAI/Azure provider-data payloads and parsers, `StreamProviderDataEvent`, and provider-managed MCP approval handling in `run_agent(...)` / `stream_agent(...)`.
- Beta response-reference ergonomics with `openai_response_reference(...)`, `azure_openai_response_reference(...)`, response-id extraction helpers, generic provider-data extraction helpers, and `UIMessageProviderDataChunk` support in UI streaming helpers.
- Conservative Anthropic hosted-tool compatibility updates: current MCP can be opted into with `anthropic_mcp_server(..., version="current")` or `provider_options={"anthropic_mcp_beta": "mcp-client-2025-11-20"}`, while current web search and newer code-execution tool versions remain explicit `tool_type` choices.
- Google native model coverage for Gemini and Vertex: multimodal `embed_content(...)` / `embed_content_many(...)`, Gemini/Nano Banana and Imagen images, Veo long-running videos, Lyria media generation, Gemini Batch jobs, and Gemini Interactions/Deep Research clients.
- Kimi/Moonshot native support for Chat Completions, Files, Batch, token estimation, and official Formulas tools through `provider.formulas()`, `KimiFormulaClient`, `kimi_formula_toolset(...)`, and `KIMI_OFFICIAL_TOOL_URIS`.
- Qwen native updates for Alibaba Cloud Model Studio's current surface: `DASHSCOPE_API_KEY` fallback, `qwen_mcp_tool(...)`, Qwen3-ASR transcription via `provider.native.transcription_model("qwen3-asr-flash")`, and catalog entries for current Qwen 3.6, Qwen3.5, Qwen3 Max, Coder, embedding, rerank, ASR, and TTS model IDs.
- Dedicated `examples/text/qwen_native.py` coverage for Qwen text, hosted web search, embeddings, optional Qwen3-ASR, and optional Qwen3-TTS.
- Refreshed `default_model_catalog` recommendations for the current reference-model set across OpenAI GPT-5.5/GPT-5.4, Claude Opus 4.7/Sonnet 4.6/Haiku 4.5, Gemini 3.1/3 Flash, Vertex Gemini, Bedrock Claude 4.x/Nova, Qwen, and Kimi.
- Beta agent platform parity helpers: durable `AgentRunState` stores, idempotent run reuse, run-tree cancellation, native subagent tools, `run_agent_group(...)`, replay/snapshot helpers, evaluation fixtures/reports, trace artifacts, redaction policies, and budget guards.
- Declarative beta workflow agents with `WorkflowStep`, `SequentialAgent`, `ParallelAgent`, `LoopAgent`, shared `AgentSession.state`, workflow trace events, and workflow expectation validation.
- Mock model/tool helpers for deterministic agent evaluation and local examples without provider credentials.
- Shared offline tier-1 provider contract tests covering OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex, and vLLM.
- Tier-1 provider setup documentation in `docs/providers/tier-1.md` plus a focused `examples/text/tier1_providers.py` portable text example.
- Shared offline agent-runtime contract tests covering run, stream, resume, approvals, handoffs, run-store idempotency, cancellation, replay, and failure persistence.
- Production agent runtime documentation in `docs/AGENTS.md`, `docs/PRODUCTION.md`, and focused guides under `docs/agents/`.
- Offline agent runtime examples for multi-agent handoff, human approval, durable resume, replay, and trace inspection.
- Workflow production guidance in `docs/WORKFLOWS.md`, with offline examples for structured step validation, app-owned resume, document artifacts, and research/report synthesis.
- Onboarding and DX documentation for quickstart, providers, gateway routing, observability, troubleshooting, TypeScript migration, parity/GA boundaries, `.env.example`, and contributor workflow.
- Release artifact verification with fresh venv wheel/sdist install smoke, optional extras checks, CI/publish workflow hardening, and a release evidence template.
- Production operations and security hardening guidance covering OpenTelemetry, request/session/run/gateway correlation IDs, retries, circuit breakers, provider error normalization, cost reporting, budget guards, concurrency, cancellation, serverless/worker deployment, MCP, hosted tools, file access, shell-like tools, and data retention.
- Offline `examples/integrations/operations_hardening.py` reference for telemetry, circuit breakers, redaction, budget guards, retryable provider errors, and correlation metadata without live provider credentials.

### Changed

- Expanded the `mypy` gate to cover additional public/core modules including provider base contracts, durable agent run state, serialization helpers, agent runtime, workflow/safety internals, realtime setup, and packaged-skill support.
- Recorded provider adapter typing as explicit Phase 3 debt while keeping the Phase 2 internal quality gate passing through the documented provider override.
- Expanded the main `mypy` gate to include tier-1 provider adapters and recorded DeepSeek as deferred for Python GA.
- Added Azure OpenAI to the live smoke runner so every tier-1 provider has documented optional smoke coverage.
- Promoted `AgentRuntime` and `AgentRegistry` into the stable manifest while keeping run stores, replay/evaluation, traces, safety helpers, and provider-managed approvals in beta.
- `create_qwen()` now supports `region="intl" | "us" | "cn"` for Alibaba Cloud Model Studio's documented OpenAI-compatible endpoints while retaining explicit `base_url` and `responses_base_url` overrides.
- `create_kimi()` now follows Moonshot's documented environment names and runtime surface: `MOONSHOT_API_KEY`, optional `MOONSHOT_BASE_URL`, Chat Completions for text generation, and `kimi-k2.6` as the catalog default.
- Kimi provider metadata now reports native Files and Batch support, removes the unsupported embeddings claim, and keeps Kimi in the compatibility tier without the portable badge.
- Clarified the documentation split between portable agent skills and the native OpenAI `provider.skills()` lifecycle client.
- Promoted the portable agent-skill runtime, session controls, and skill observability hooks into the documented stable surface.
- Clarified that the original runtime skills remain stable while the new packaged-skill layer is beta.
- Clarified that first-class hosted tools inside `tools={...}` are now the preferred beta-native path, while legacy raw `provider_options` tool payloads remain accepted where already supported for backward compatibility.
- Hosted tools now fail fast in shared foundation APIs when they target the wrong provider, require unsupported capability classes, or attempt unsupported `tool_choice` combinations such as named hosted-tool forcing.
- `openai_response_options(...)` can now derive `previous_response_id` directly from provider-data response references, assistant messages, or prior results through the new beta response-reference helpers.
- The README support matrix is now intended to be rewritten from runtime metadata via `scripts/generate_support_matrix.py --write-readme`, keeping provider docs aligned with the generated portable/native/agent capability tables.
- Clarified Azure OpenAI's hosted-tool helper scope separately from OpenAI-only lifecycle clients for vector-store/file-search administration, Responses, and Conversations.
- Gemini text generation now preserves non-text inline outputs as image or file parts instead of silently dropping provider media payloads.
- Promoted Qwen and Kimi agent-capability metadata to `tier-b` while keeping both providers in the compatibility tier for portable support.
- Added Bedrock Converse native tool-use mapping for callable SDK tools and promoted Bedrock agent-capability metadata to `tier-b` without changing its native-only portable tier.
- Agent runs now surface provider-managed tool result blocks, such as Anthropic MCP tool results, as `AgentToolResultEvent` events in both regular and streaming runs.
- Gemini and Vertex tool-loop messages now preserve incoming `thoughtSignature` / `thought_signature` values and resend them as the official `thoughtSignature` field.
- Added native Bedrock ConverseStream support for text deltas, incremental tool-use calls, finish reasons, and token usage.

### Fixed

- Moved Qwen provider coverage into dedicated tests, exposed the raw native Responses client, and hardened its native Responses contract for hosted tools, MCP, streaming, response continuation options, ASR, and TTS without promoting it beyond compatibility support.
- Aligned beta provider agent-capability metadata with the hosted-tool helpers already supported by adapters, including Anthropic code execution and Gemini/Vertex file-search plus computer-use hosted tools.
- Clarified across README, STABILITY, and SUPPORT that the generated `Agent Capabilities` matrix is beta guidance for hosted tools and provider-managed events, with provider-managed approval/runtime integration currently limited to OpenAI and Azure OpenAI.
- Fixed the local `make check` type gate by tightening protocol annotations, dataclass serialization narrowing, schema-adapter typing, HTTP response headers, and provider model-cache generics.
- Restored the backwards-compatible `EmbedOutput.embedding` convenience accessor while keeping `EmbedOutput.embeddings` as the canonical multi-result field.

### Deprecated

- None.

### Removed

- None.

## 0.5.0

### Added

- Stability, versioning, support, and changelog documentation for the documented public surface.
- Production API guidance with FastAPI integration examples for direct, streaming, and gateway-backed APIs.
- Observability guidance and examples for telemetry, request correlation, and gateway attempt hooks.
- Contract coverage for the stable surface, provider support matrix, tier-1 provider assertions, and public package status.
- Dedicated Ollama provider coverage for native text generation, streaming, structured output, tool calling, embeddings, and local smoke validation.

### Changed

- Promoted the package maturity signal from `Alpha` to `Beta`.
- Promoted Anthropic to the tier-1 portable provider set for text-generation API paths.
- Documented tier-1 providers for the stable production API story: OpenAI, Anthropic, Azure OpenAI, Gemini, and Vertex.
- Enforced CI quality gates for linting, type checking, coverage, build validation, and a minimum coverage floor of `80%`.
- Expanded `mypy` coverage over core API-facing modules including `generate_text`, `generate_object`, `middleware`, and `transport`.
- Documented the recommended local Ollama path with `provider.native.*`, the default compatibility token, and optional smoke-run configuration.
- Added async context manager support to `ToolRegistry` and updated MCP guidance to close registries cleanly after use.
- Promoted MCP helpers, MCP-backed registries, and Postgres-backed agent stores into the documented stable surface for production integrations.

### Fixed

- Fixed file-cache serialization so cached generate results round-trip correctly through the on-disk cache.
- Fixed SSE response serialization for dataclass-backed UI message chunks.
- Fixed request snapshotting in `generate_text()` so recorded step requests do not drift as later messages are appended.
- Fixed `stream_agent()` so output guardrails can block streamed assistant text before it is emitted, while preserving live non-text agent events.
- Fixed Postgres-backed agent stores to reject invalid `table_prefix` values early with a clear validation error.
- Fixed agent tool-callable inspection to fall back gracefully when `inspect.signature()` is unavailable.
- Fixed realtime/live voice adapters to distinguish turn completion from true session shutdown, align OpenAI and Azure browser bootstrap with `realtime/client_secrets`, support current OpenAI output-audio events, and accept Gemini ephemeral `access_token` connections.

### Deprecated

- None.

### Removed

- None.

## 0.4.0

### Added

- Initial public release line for the current package version.

### Changed

- No additional entries recorded.

### Fixed

- No additional entries recorded.

### Deprecated

- None.

### Removed

- None.
