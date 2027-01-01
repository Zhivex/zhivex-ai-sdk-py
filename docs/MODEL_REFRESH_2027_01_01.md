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

Catalog-only additions: OpenAI `text-embedding-3-small` and `text-embedding-3-large`, Gemini `gemini-embedding-2` and `gemini-embedding-001`, and Azure `gpt-image-2.6-flare`. The Gemini Embedding 2 rate covers text input.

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

Azure deployments and Qwen4 keep exact matching. IDs outside these families behave as before.

## Retirement dates

`ModelCatalogEntry.retirement_date` is an optional ISO `YYYY-MM-DD` date as published by the host, in the host's calendar. It is informational: availability does not change automatically, and some Google entries past that date remain `deprecated` because the host redirects them. "No sooner than" dates are omitted.

Run `python scripts/check_catalog_freshness.py --retirements` to list active entries retiring within `--within-days` or already past their date.

- [Qwen](https://www.alibabacloud.com/help/en/model-studio/model-depreciation) retired `qwen3-coder-plus`, `qwen3-tts-instruct-flash` and its snapshot, and `qwen3-asr-flash-2026-02-10` on October 10, 2026. `qwen3.5-plus` retires on January 19, 2027, and `qwen-plus`, `qwen-flash`, `qwen3-coder-flash`, `qwen3-asr-flash`, `qwen3-asr-flash-realtime` and `qwen3-tts-flash` on March 1, 2027. Replacements outside the catalog are left unset: `qwen-audio-3.1-asr-flash` and `qwen-audio-3.1-tts-flash` for the March audio models, and `fun-asr` and `cosyvoice-v3.5-plus` for the October ones.
- [Azure](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule) retires `gpt-image-1.5` and `gpt-image-2` on March 1, 2027. Both are deprecated in favor of `gpt-image-2.6-flare`.
- `deepseek-chat` now points to `deepseek-flash`.
- [Kimi](https://platform.kimi.ai/docs/platform-changelog) retired `kimi-k2` in May 2026 and `kimi-k2.5` and `moonshot-v1-*` in August 2026. It published only the month, so `retirement_date` stays unset. `kimi-k2.6` remains `deprecated` because Kimi has not confirmed its retirement.
- [Google](https://ai.google.dev/gemini-api/docs/deprecations#nano-banana-models) deprecated `gemini-3.1-flash-image` on the Gemini API in favor of `gemini-nano-banana-3`, without a shutdown date. The Vertex entry is unchanged.

## Catalog completion

This pass adds 39 entries and fills in prices, limits and lifecycle facts for existing ones. Entries served by a generic adapter route have `catalog-only` evidence, and their capabilities reflect provider documentation.

| Host | Model IDs | Notes |
| --- | --- | --- |
| [OpenAI](https://developers.openai.com/api/docs/pricing) | `gpt-6.2-astra-healthcare`, `gpt-6.2-sol-healthcare`, `gpt-6.1-terra-healthcare` | Inherit the base contract with web search. |
| [OpenAI](https://developers.openai.com/api/docs/models/gpt-6-cyber) | `gpt-6-cyber`, `gpt-6-rosalind`, `chat-latest` | Generic Responses route. Cyber and Rosalind have limited access. Rosalind records only its documented reasoning and tool use. |
| [OpenAI](https://developers.openai.com/api/docs/models/gpt-transcribe) | `gpt-transcribe` | File transcription. |
| [Azure](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule) | `gpt-6.1-terra`, `gpt-6.1-sol`, `gpt-6-sol`, `gpt-6-luna` | Generic route, with limits and announced retirement dates. |
| [Gemini](https://aistudio.google.com/docs/models/gemini-nano-banana-2.1) and [Vertex](https://docs.cloud.google.com/gemini/platform/models/gemini/nano-banana-2-1) | `gemini-nano-banana-2.1` | Generic image route. Vertex serves it on `global`. |
| [Vertex](https://docs.cloud.google.com/gemini/platform/models/gemini/helium#cyber) | `gemini-helium-cyber-permissive`, `gemini-4-neon-cyber-permissive`, `gemini-4-carbon-cyber-permissive`, `gemini-4-argon-cyber-permissive` | Allowlist only. Each uses its base model's thinking levels, caching and continuation. Helium and Carbon are limited to `global` and `us`. |
| [Qwen](https://www.alibabacloud.com/help/en/model-studio/kimi-k3-1-pro) | `kimi-k3.1-pro`, `deepseek-v4.1-flash-1214` | Generic Responses route. Model Studio documents only JSON mode for Kimi. `glm-5.4` is omitted because it lacks Responses support. |
| [OpenRouter](https://openrouter.ai/api/v1/models) | `openai/gpt-6.3-astra`, `openai/gpt-6.2-astra`, `anthropic/claude-opus-5.6`, `anthropic/claude-sonnet-5.6`, `anthropic/claude-fable-5.2`, `google/gemini-helium`, `google/gemini-4-neon`, `google/gemini-4-carbon`, `moonshotai/kimi-k3.2-flash`, `z-ai/glm-5.4`, `minimax/minimax-m4`, `mistralai/mistral-5-flash` | A selection of recent routes with prices as listed on January 1. |
| [Ollama](https://ollama.com/library) | `kimi-k3.2-flash`, `glm-5.4`, `ergo`, `muse-glimmer-1.5`, `mistral-5-flash`, `mistral-5-nano`, `inkling-2-mini`, `embeddinggemma-biomed` | The first three are cloud models with a `:cloud` alias. For direct access pass `api_key` and the Ollama cloud `base_url`. They record no structured output because [Ollama cloud does not support it](https://docs.ollama.com/capabilities/structured-outputs). The Mistral entries record text input because Ollama does not tag them for vision. |

### Prices and limits

- **Anthropic** entries include cache-read and five-minute cache-write rates. Limits are 1M context and 128K output, except Haiku 4.5 (200K and 64K).
- **Gemini 4** text models, including Helium and the redirected Argon, schedule a [cache-write rate](https://aistudio.google.com/docs/caching#gemini-4-caching-pricing-changes) of 1.25 times input from January 12, 2027 in `next_pricing`. `gemini-3.1-pro-preview` has tiered rates above 200K tokens.
- **OpenAI** `gpt-6-astra`, GPT-5.6, GPT-5.4 and `gpt-4o-mini` have rates and limits. Healthcare, law and Rosalind configurations stay unpriced because OpenAI publishes only promotional rates.
- **Kimi** K3 models have rates, including the five-minute cache write, and a 1,048,576 output limit.
- **DeepSeek** uses peak rates, which are twice the off-peak rates. Limits come from the [Models API](https://api-docs.deepseek.com/api/list-models).
- **Qwen** `qwen4-max` records a 1,000,000 context and 991,808 input tokens. Vertex `gemini-embedding-2` lists `global`, `us` and `eu`. Vertex, Qwen and Azure prices remain application-owned.

Media models billed by token record the rates of their primary modality: image tokens for OpenAI images, audio tokens for realtime, transcription and speech, and the input rate with image or video output for Gemini image and Omni models. Other modalities have different rates on the linked pricing page.

### Unit pricing

`ModelPricing.per_minute`, `per_image` and `per_request` hold optional rates in `currency`. A price needs at least one token rate or one unit rate, and can combine both, as `gemini-live-duplex-1` does. GPT-Live and Duplex record the active audio rate without video or standby. Lyria records its per-song rate in `per_request`. No bundled entry uses `per_image` yet.

Unit rates do not affect `conservative_cost_per_1k_tokens()`. A gateway treats a price without token rates as unknown and falls back to the provider default.

## Keeping the catalog current

A weekly [drift check](providers/catalog-refresh.md#upstream-drift-checks) reports new releases and changed prices, limits and lifecycle facts. The generally available language models from this review have optional [per-model certification targets](PROVIDER_CERTIFICATION.md#per-model-targets). None of them has been run.
