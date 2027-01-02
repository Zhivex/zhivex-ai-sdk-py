# January 1, 2027 model refresh

This refresh adds the models released in late December 2026, records announced retirement dates, and gives unprofiled model IDs a family-based wire contract. Facts come from provider documentation reviewed on January 1, 2027. New language, realtime and live routes have offline contract coverage only. No live calls were made.

## New models

| Host | Model IDs | Notes |
| --- | --- | --- |
| [Gemini](https://aistudio.google.com/docs/models/gemini-helium) | `gemini-helium` | Thinking levels `minimal` through `xhigh`, implicit caching only, and long-decode continuation. |
| [Vertex](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-helium) | `gemini-helium` | `global` and `us` only. Uses `v1beta1` by default, which long decodes require. |
| [Vertex](https://docs.cloud.google.com/gemini/platform/models/gemini/4-live-translate) | `gemini-4-live-translate` | Realtime on `global`. Requires `translation_target_language_code`. Tools are unsupported. |
| [Kimi](https://platform.kimi.ai/docs/guide/kimi-k3-2-flash-quickstart) | `kimi-k3.2-flash` | Top-level `reasoning_effort` with `low`, `medium`, `high`, `xhigh` or `max`. |
| [Anthropic](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide) | `claude-opus-5-6`, `claude-sonnet-5-6` | See [Claude 5.6](#claude-56). |
| [OpenAI](https://developers.openai.com/api/docs/models/gpt-6.2-cyber) | `gpt-6.2-cyber` | Own profile: limited access, Responses only, text input, reasoning and native structured output. Tools, web search and image or file input are rejected. Send `provider_options={"access_programs": {"cyber": "daybreak_red"}}`. |
| [OpenAI](https://developers.openai.com/api/docs/pricing#healthcare-model-configurations) | `gpt-6.3-astra-healthcare` | Limited access, Responses only. Inherits the Astra contract, including web search, without audio or video input. |
| [OpenAI](https://developers.openai.com/api/docs/pricing#legal-model-configurations) | `gpt-6.3-astra-law`, `gpt-6.2-astra-law` | Trusted Access, Responses only. Same inheritance as the healthcare configurations. |
| [OpenAI](https://developers.openai.com/api/docs/models/gpt-live-1.2) | `gpt-live-1.2` | Native live sessions. Video input travels over your own WebRTC connection. |
| [Qwen](https://www.alibabacloud.com/help/en/model-studio/qwen4-35b-a3b) | `qwen4-35b-a3b` | Uses the Qwen4 route. Regional pricing stays application-owned. |
| [Meta](https://dev.meta.ai/docs/pricing-rate-limits) | `muse-wonder-1.0`, `muse-ember-1.1`, `muse-ember-1.0` | Wonder is in preview. Ember 1.0 has long-context rates above 200K input tokens. |

Catalog-only additions: OpenAI `text-embedding-3-small` and `text-embedding-3-large`, and Gemini `gemini-embedding-2` and `gemini-embedding-001`. Azure `gpt-image-2.6-flare` and `gpt-image-2.6-sunburst` work through the [Azure images client](providers/media.md#azure-openai-images-beta). The Gemini Embedding 2 rate covers text input.

The GPT-6.2 Cyber model page lists structured outputs and prompt caching. The SDK also allows streaming and reasoning effort, and applies the GPT-6.2 effort and sampling checks. Use `native.responses()` to send raw requests outside this profile. Healthcare and law configurations have no catalog pricing because OpenAI publishes only promotional rates for them.

## Claude 5.6

Adaptive thinking is always on. Use `low` through `max`. When migrating from Sonnet 5.5, replace `none` or `between_tools` with `low`. Tool choice is `auto` or `none`, sampling overrides and assistant prefill are rejected, and computer use requires `computer_toolset_20260801`. Opus 5.6 accepts web fetch. Advisors can be Opus 5, 5.5 or 5.6, or Fable and Mythos 5 through 5.2. Sonnet 5.6 also accepts itself.

- Client tool calls are released only when the stop reason is `tool_use`. In streams they arrive just before the finish event.
- `schema_enforcement_failed` maps to `finish_reason="error"` and stays in `provider_finish_reason`. Retry a limited number of times.
- With a native JSON schema, only the last text block becomes `text`. Earlier blocks remain replayable in history. After `schema_enforcement_failed`, no JSON text is exposed, so `generate_object` and `stream_object` fail. Streamed JSON arrives once the stop reason is known.

## Family-based fallback

Exact profiles take precedence. An ID without a profile inherits the contract of its family:

| Provider | Unprofiled IDs | Inherited behavior |
| --- | --- | --- |
| OpenAI | Dated snapshots and `-preview` or `-latest` forms of a profiled GPT-6.1 Terra, 6.2 or 6.3 model | The base model's contract. |
| OpenAI | `-healthcare` and `-law` configurations of those models | The base contract with web search, on Responses only and without audio or video input. |
| OpenAI | Other `gpt-6.2` and later IDs with at most one general tier name, such as `gpt-6.4-nova` | GPT-6 Responses route with tools, reasoning and structured output. The provider validates options. |
| OpenAI | Other specialized variants, such as `gpt-6.4-cyber` or `gpt-6.3-astra-finance` | The conservative GPT-6.2 Cyber profile. |
| Kimi | `kimi-k3` and later | `reasoning_effort` with the K3.2 effort levels. |
| Anthropic | Newer than 5.5, or newer than 5.2 for Fable and Mythos | The Claude 5.6 contract. Advisor choice, newer computer toolsets and Haiku forced tool choice are left to the provider. |
| Gemini and Vertex | General `gemini-4` and later IDs and unversioned names. Media, live, embedding and other specialized variants are excluded. | `reasoning.effort` is sent as `thinkingLevel`. `none` is rejected. |
| DeepSeek | V4.1 and later, and unversioned aliases such as `deepseek-pro` | The `deepseek-flash` contract with images, files and web tools. The provider validates `top_p` and `max_tokens`. |
| Qwen | General `qwen4` and later IDs. Omni, media, embedding and other specialized variants are excluded. | The Qwen4 route. The provider validates upper output and budget limits. |

Azure deployments keep exact matching. IDs outside these families behave as before. To override any of these choices, [declare a model profile](#declared-model-profiles).

## Adapter corrections

- **DeepSeek.** `tool_choice="auto"` and `"none"` keep thinking enabled. Required and named tool choice still disable thinking, or fail when thinking is requested explicitly. Every model uses the [current effort mapping](https://api-docs.deepseek.com/guides/thinking_mode): `minimal` and `low` become `low`, `medium`, `high` and `xhigh` become `high`, and `max` stays `max`. Known models reject `max_tokens` above 393,216.
- **DeepSeek files.** [Documents](https://api-docs.deepseek.com/guides/document_parsing/) must be uploaded first with `provider.files().upload(data=..., filename=...)` and referenced with `FilePart(file_id=...)` in a user message to `deepseek-flash`. PDF, Word and PowerPoint uploads default to `purpose="text_recognition"`, which DeepSeek bills per page. Use `"rich_layout_recognition"` to keep figures. Other files default to `"user_data"`. Pass `metadata={"expires_after_seconds": 3600}` to expire a file. Uploaded files cannot be downloaded. Inline `FilePart.data` works for JPEG, PNG, GIF and WebP.
- **Gemini 4 Hydrogen** follows [long-decode](https://aistudio.google.com/docs/long-decode) continuations on Gemini and Vertex.
- **Qwen4** accepts [PDF input](https://docs.qwencloud.com/developer-guides/tool-calling/pdf-understanding). A URL works on both routes. Inline data selects Chat Completions, the only route that documents it. Qwen bills PDF parsing per page.
- **Claude Haiku 5.5** maps `none` to `thinking: {"type": "disabled"}`, allowed at `high` effort or below.
- **OpenRouter.** `openai/gpt-6.2-sol` supports native structured output. JSON requests set `provider.require_parameters=true` unless you set it yourself, because one upstream endpoint lacks structured outputs. Other models accept `tool_choice="required"`.
- **Ollama.** `OLLAMA_API_KEY` is read only for `https://ollama.com`. Pass `api_key` for any other server. Ollama ignores `tool_choice`, so `"auto"` is omitted, `"none"` withholds tools, and forced choices are rejected.
- **vLLM.** `reasoning.budget_tokens` is sent as `thinking_token_budget`, which Responses accepts from vLLM 0.34. Streamed `response.reasoning_text` events arrive as provider data. [Realtime](https://docs.vllm.ai/en/latest/serving/online_serving/speech_to_text/) transcribes mono 16 kHz PCM16 audio. The first frame starts an utterance and `is_final=True` ends it. Set `provider_options={"language": "es", "prompt": "..."}` on the session config.

## Reasoning continuity

Pass `result.messages` back unchanged on the next turn. The SDK replays reasoning items, assistant messages and tool calls in the order the provider returned them, for generated and streamed turns alike. Reasoning is replayed only to the provider that produced it. A trailing reasoning item with no following message or call is dropped, except on Qwen4.

| Provider | Replayed reasoning |
| --- | --- |
| OpenAI, Azure OpenAI | Items with `encrypted_content`, plus the message `phase`. OpenAI returns encrypted content by default. Profiled Azure GPT-6 deployments request it. For other Azure deployments, declare a base model or set `provider_options={"store": False, "include": ["reasoning.encrypted_content"]}`. |
| OpenRouter | The unchanged Responses item and `phase`. `openai/gpt-6.2-sol` replays `reasoning_details` on Chat Completions. |
| Meta | Encrypted items and `phase`. See [Meta](providers/meta.md#reasoning-continuity). |
| Qwen | The item ID and summary. Qwen4 replays the item unchanged. |
| vLLM | Reasoning text as one `reasoning_text` entry. |
| Ollama | Reasoning text as one summary entry. |
| Vertex Muse and GPT | Encrypted items and `phase`, scoped to the same publisher. See [third-party Vertex models](providers/vertex-partner-models.md). |
| Bedrock | Reasoning scoped to the same model and API. See [Bedrock](providers/bedrock.md). |
| DeepSeek Responses | Reasoning text merged into one `reasoning_text` entry ahead of the turn. DeepSeek merges adjacent items into one assistant message, and the stored form also works on Chat Completions. |

The `phase` is stored in `TextPart.provider_metadata["phase"]`. Streams emit a `responses_layout` provider data event that `stream_text` consumes when it assembles history. Replayed reasoning is billed as input, and stored history grows by the size of the encrypted items. Drop reasoning parts from older turns to reduce either cost.

On GPT-6.2 and later, OpenAI [appends top-level `instructions` after `input`](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.2-astra). The SDK therefore sends `system` as a `developer` message at its position in `input`, on OpenAI and Azure. Requests with `previous_response_id`, `conversation` or an explicit `instructions` or `input` override keep the top-level field, so stored conversations do not collect a copy per turn.

## Claude thinking block binding

Claude Fable and Mythos 5.1+ and Opus, Sonnet and Haiku 5.5+ [check that nothing before a thinking block changed](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks). Choose the outcome with `create_anthropic(prefix_mismatch_behavior="error")` or `"drop_block"`. It applies to generation, streaming, grounding and token counting on those models, and is skipped when thinking is off. On a native model, `provider_options={"thinking": {"block_binding": {"prefix_mismatch_behavior": "drop_block"}}}` overrides it for one request and combines with `reasoning=`. The SDK adds the `thinking-binding-controls-2026-08-01` beta header. Dropped blocks appear in `input_transformations`.

The default leaves the choice to Anthropic, which returns a 400 on the newest models. Agent history trimming and summaries edit the prefix, so use `"drop_block"` when those are enabled. Anthropic advises against using it everywhere to hide errors.

## Gemini request storage

Paid Gemini projects created on or after October 26, 2026 [store Generate Content requests by default](https://aistudio.google.com/docs/logs-datasets). `create_gemini()` sends `store=false` on `generateContent`, `streamGenerateContent` and inline batch requests, including media requests that use those methods. This keeps the earlier behavior of not logging prompts, gives every project the same result, and matches the TypeScript SDK. Generate Content does not need stored state.

Use `store=True` to log requests, or `store=None` to omit the field and follow the project setting. `provider_options={"store": ...}` on a native model overrides one request. Batch input files keep their own settings. Interactions and Vertex are unaffected.

## Additional text profiles

- [**GPT-6 Cyber**](https://developers.openai.com/api/docs/models/gpt-6-cyber) (`gpt-6-cyber`) requires Daybreak Red access and runs on Responses only, with tools, image input, structured output and web search. OpenAI publishes no effort levels for it, so the provider validates `reasoning.effort`.
- **GPT-6 output limit.** Published GPT-6 models and their dated snapshots reject `max_tokens` above 128,000. The limit also covers Azure GPT-6.2 and 6.3 deployments. Multi-agent and experimental reasoning requests, healthcare and law configurations and unprofiled IDs are left to the provider.
- **Azure GPT-6 and 6.1.** Deployments named `gpt-6-sol`, `gpt-6-luna`, `gpt-6.1-sol` and `gpt-6.1-terra` accept the [documented efforts](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/reasoning) (`none` except on `gpt-6.1-sol`), enforce the same output limit and request encrypted reasoning unless the server keeps the conversation. Sampling parameters are forwarded because Microsoft's documentation is inconsistent about them. For other deployment names, declare a [base model](#declared-model-profiles).
- **Gemini `generationConfig`.** Every Gemini and Vertex model now forwards `provider_options["generationConfig"]`. Explicit `temperature`, `max_tokens`, `reasoning` and structured output arguments take precedence.
- **Vertex cyber models.** `gemini-4-argon-cyber-permissive`, `gemini-4-carbon-cyber-permissive`, `gemini-4-neon-cyber-permissive` and `gemini-helium-cyber-permissive` accept the thinking levels of their base model. Google does not document long decode or caching rules for them, so the SDK does not apply the base model's. Declare a base model to inherit the full contract.

## Declared model profiles

**Beta.** `zhivex_ai.model_profiles` lets an application describe a model ID that the SDK does not know or classifies wrongly.

```python
from zhivex_ai import create_azure_openai, create_openai
from zhivex_ai.model_profiles import ModelProfile, with_model_profiles

azure = with_model_profiles(create_azure_openai(), {
    "prod-chat": "gpt-6.2-sol",  # Shorthand for ModelProfile(base_model="gpt-6.2-sol").
})

openai = with_model_profiles(create_openai(), {
    "gpt-6.4-astra-pro": ModelProfile(
        capabilities={"tools": True, "vision": True, "web_search": True},
        reasoning_efforts=("medium", "high", "xhigh"),
        max_output_tokens=128_000,
        supports_temperature=False,
    ),
})
```

`with_model_profiles` returns a new provider and leaves the original unchanged. Profiles apply to language and grounded models on both the portable and native paths. The model keeps the declared ID in results, traces and requests.

| Field | Effect |
| --- | --- |
| `base_model` | Uses that model's route, capabilities and validation. Requests still go to the declared ID. Validation messages may name the base model. |
| `capabilities` | Overrides boolean `ModelCapabilities` fields. `tools=False` also disables `tool_choice` and `parallel_tool_calls` unless you set them. |
| `agent_capabilities` | Overrides `AgentCapabilities` fields such as `support_tier` and `hosted_web_search`. |
| `reasoning_efforts` | Enables reasoning and rejects other `reasoning.effort` values. On Gemini or Vertex IDs without an effort mapping, the effort is sent as `thinkingLevel`. |
| `max_output_tokens` | Rejects a larger `max_tokens`. |
| `supports_temperature` | `False` rejects `temperature`. |

Pass `unknown=ModelProfile(...)` to apply one profile to every ID that has no profile and is absent from the default catalog.

An unprofiled GPT-6.2 or later ID with a two-word suffix, such as `gpt-6.4-astra-pro`, falls into the conservative profile. Give it a `base_model` to adopt a whole contract, or enable single capabilities. Enabling `tools` there also enables tool choice, parallel tool calls and the agent capabilities of the general GPT-6 profile. Multi-agent mode needs a `base_model`.

Enabling a capability lets the request through the SDK's checks. The adapter must still know how to encode it, and the provider has the final say, so prefer `base_model` when a related model exists. Declared limits check the portable arguments. They do not inspect raw `provider_options`, except that `provider_options["model"]` is rejected when a `base_model` is set.

The gateway uses declared capabilities ahead of catalog entries and the vision heuristic. When a `base_model` is set, capability checks use that model, even if the declared ID has its own catalog entry. Cost, scoring and lifecycle data still come from the catalog entry of the declared ID. Embeddings, media, realtime and raw clients such as `responses()` ignore profiles.

## Retirement dates

`ModelCatalogEntry.retirement_date` is an optional ISO `YYYY-MM-DD` date as published by the host, in the host's calendar. It is informational: availability does not change automatically, and some Google entries past that date remain `deprecated` because the host redirects them. "No sooner than" dates are omitted.

Run `python scripts/check_catalog_freshness.py --retirements` to list active entries retiring within `--within-days` or already past their date.

- [Qwen](https://www.alibabacloud.com/help/en/model-studio/model-depreciation) retired `qwen3-coder-plus`, `qwen3-tts-instruct-flash` and its snapshot, and `qwen3-asr-flash-2026-02-10` on October 10, 2026. `qwen3.5-plus` retires on January 19, 2027, and `qwen-plus`, `qwen-flash`, `qwen3-coder-flash`, `qwen3-asr-flash`, `qwen3-asr-flash-realtime` and `qwen3-tts-flash` on March 1, 2027. `qwen3-asr-flash` and `qwen3-tts-flash` point to `qwen-audio-3.1-asr-flash` and `qwen-audio-3.1-tts-flash`. The replacement for `qwen3-asr-flash-realtime` is unset, as are the uncataloged `fun-asr` and `cosyvoice-v3.5-plus` for the October models.
- [Azure](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule) retires `gpt-image-1.5` and `gpt-image-2` on March 1, 2027. Both are deprecated in favor of `gpt-image-2.6-flare`. `gpt-6.1-terra` retires on October 26, 2027, and `gpt-6-sol`, `gpt-6-luna` and `gpt-6.1-sol` on March 11, 2028.
- `deepseek-chat` now points to `deepseek-flash`.
- [Kimi](https://platform.kimi.ai/docs/platform-changelog) retired `kimi-k2` in May 2026 and `kimi-k2.5` and `moonshot-v1-*` in August 2026. It published only the month, so `retirement_date` stays unset. `kimi-k2.6` remains `deprecated` because Kimi has not confirmed its retirement.
- [Google](https://ai.google.dev/gemini-api/docs/deprecations#nano-banana-models) deprecated `gemini-3.1-flash-image` on the Gemini API in favor of `gemini-nano-banana-3`, without a shutdown date. The Vertex entry is unchanged.

## Catalog completion

This pass adds 30 entries and fills in prices, limits and lifecycle facts for existing ones. Entries served by a generic adapter route have `catalog-only` evidence, and their capabilities reflect provider documentation.

| Host | Model IDs | Notes |
| --- | --- | --- |
| [OpenAI](https://developers.openai.com/api/docs/pricing) | `gpt-6.2-astra-healthcare`, `gpt-6.2-sol-healthcare`, `gpt-6.1-terra-healthcare` | Inherit the base contract with web search. |
| [OpenAI](https://developers.openai.com/api/docs/models/chat-latest) | `gpt-6-rosalind`, `chat-latest` | Generic Responses route. Rosalind has limited access and records only its documented reasoning and tool use. |
| [OpenAI](https://developers.openai.com/api/docs/models/gpt-live-transcribe) | `gpt-live-transcribe` | Realtime transcription through `realtime_model()`. |
| [Gemini](https://aistudio.google.com/docs/models/gemini-nano-banana-2.1) and [Vertex](https://docs.cloud.google.com/gemini/platform/models/gemini/nano-banana-2-1) | `gemini-nano-banana-2.1` | Generic image route. Vertex serves it on `global`. |
| [Qwen](https://www.alibabacloud.com/help/en/model-studio/kimi-k3-1-pro) | `kimi-k3.1-pro`, `deepseek-v4.1-flash-1214` | Generic Responses route. Model Studio documents only JSON mode for Kimi. `glm-5.4` is omitted because it lacks Responses support. |
| [OpenRouter](https://openrouter.ai/api/v1/models) | `openai/gpt-6.3-astra`, `openai/gpt-6.2-astra`, `anthropic/claude-opus-5.6`, `anthropic/claude-sonnet-5.6`, `anthropic/claude-fable-5.2`, `google/gemini-helium`, `google/gemini-4-neon`, `google/gemini-4-carbon`, `moonshotai/kimi-k3.2-flash`, `z-ai/glm-5.4`, `minimax/minimax-m4`, `mistralai/mistral-5-flash` | A selection of recent routes with prices as listed on January 1. |
| [Ollama](https://ollama.com/library) | `kimi-k3.2-flash`, `glm-5.4`, `ergo`, `muse-glimmer-1.5`, `mistral-5-flash`, `mistral-5-nano`, `inkling-2-mini`, `embeddinggemma-biomed` | The first three are cloud models with a `:cloud` alias. For direct access pass the Ollama cloud `base_url`, which reads `OLLAMA_API_KEY`. They record no structured output because [Ollama cloud does not support it](https://docs.ollama.com/capabilities/structured-outputs). The Mistral entries record text input because Ollama does not tag them for vision. |

### Prices and limits

- **Anthropic** entries include cache-read and five-minute cache-write rates. Limits are 1M context and 128K output, except Haiku 4.5 (200K and 64K).
- **Gemini 4** text models, including Helium and the redirected Argon, schedule a [cache-write rate](https://aistudio.google.com/docs/caching#gemini-4-caching-pricing-changes) of 1.25 times input from January 12, 2027 in `next_pricing`. `gemini-3.1-pro-preview` has tiered rates above 200K tokens.
- **OpenAI** `gpt-6-astra`, GPT-5.6, GPT-5.4 and `gpt-4o-mini` have rates and limits. Healthcare, law and Rosalind configurations stay unpriced because OpenAI publishes only promotional rates.
- **Kimi** K3 models have rates, including the five-minute cache write, and a 1,048,576 output limit.
- **DeepSeek** uses peak rates, which are twice the off-peak rates. Limits come from the [Models API](https://api-docs.deepseek.com/api/list-models).
- **Qwen** `qwen4-max` records a 1,000,000 context and 991,808 input tokens. Vertex `gemini-embedding-2` lists `global`, `us` and `eu`. Vertex cyber variants record a 1,048,576 context and no output limit. Vertex, Qwen and Azure prices remain application-owned.

Media models billed by token record the rates of their primary modality: image tokens for OpenAI images, audio tokens for realtime, transcription and speech, and the input rate with image or video output for Gemini image and Omni models. Other modalities have different rates on the linked pricing page.

### Unit pricing

`ModelPricing.per_minute`, `per_image` and `per_request` hold optional rates in `currency`. A price needs at least one token rate or one unit rate, and can combine both, as `gemini-live-duplex-1` does. GPT-Live and Duplex record the active audio rate without video or standby. Lyria records its per-song rate in `per_request`. [Meta media](https://dev.meta.ai/docs/pricing-rate-limits) rates are converted to these units: Muse Video ($0.08 per second) and Muse Voice Transcribe ($0.18 per hour) use `per_minute`, and SAM 3.1 ($2.50 per 1,000 images) uses `per_image` without its per-frame video rate. Muse Realtime Voice excludes delegated model usage.

Unit rates do not affect `conservative_cost_per_1k_tokens()`. A gateway treats a price without token rates as unknown and falls back to the provider default.

## Keeping the catalog current

A weekly [drift check](providers/catalog-refresh.md#upstream-drift-checks) reports new releases and changed prices, limits and lifecycle facts. The generally available language models from this review have optional [per-model certification targets](PROVIDER_CERTIFICATION.md#per-model-targets). None of them has been run.
