# December 16, 2026 catalog review

This pre-release review covers all 188 non-retired records older than 60 days in the first 0.32.0 candidate. Each row below identifies the API host and its exact catalog IDs. The review compared host documentation, lifecycle notices, model references and existing token rates. It changed 31 availability classifications, including 15 retirements. The original 188 records retain their evidence levels. Eight previously retired records retain their August review dates.

The catalog now has 246 records, including three additional Vertex references. `gemini-3.8-live` has catalog-only evidence. File and live `gemini-3.5-transcribe` have offline transport tests. A documentation check cannot confirm account access or live service quality.

## Flash pricing

Standard USD per million tokens, in the order **input / output / cache read**. See [Google AI Studio](https://aistudio.google.com/docs/pricing#gemini-3.8-flash), [redirects](https://aistudio.google.com/docs/deprecations) and [Google Cloud pricing](https://cloud.google.com/model-garden/pricing).

| Billing route | Through December 31, 2026 | From January 1, 2027 |
| --- | --- | --- |
| Developer API Flash 3.8 and 3.6 | 0.75 / 3.75 / 0.075 | 1.50 / 7.50 / 0.15 |
| Vertex Flash 3.8, 3.7 and 3.6, global | 0.75 / 3.75 / 0.075 | 1.50 / 7.50 / 0.15 |
| Vertex Flash 3.8, 3.7 and 3.6, non-global | 0.825 / 4.125 / 0.0825 | 1.65 / 8.25 / 0.165 |
| Developer API Flash-Lite 3.5 | 0.30 / 2.50 / 0.03 | unchanged |
| Developer API Flash-Lite 3.1, text | 0.25 / 1.50 / 0.025 | unchanged |

Direct Flash 3.7 and 2.5 Pro route to 3.8, Flash 3.5 routes to 3.6, and Flash 2.5 routes to 3.5 Flash-Lite. Flash-Lite 3.1 audio costs $0.50 for input and $0.05 for cache reads. Cache storage for direct Flash 3.8 and 3.6 increases from $0.50 to $1 per million tokens per hour. Storage, audio-specific charges, regional premiums and account credits require separate accounting. Vertex 3.5 Flash is distinct from the direct redirect. Its global standard prices are $1.50 / $9 / $0.15.

`ModelPricing.for_date(day)` selects the inclusive window or returns `None` outside coverage. Omit the day to use the local calendar date. A scheduled change keeps its own source. The gateway automatically resolves the active price and reports it in the route evidence. The conservative ceiling changes from $0.00375 to $0.00750 per thousand tokens on the direct promotional routes. Existing model overrides still take precedence. The bundled catalog leaves Vertex prices unset because a host/model key cannot select a region. See the [location-specific example](../examples/integrations/model_catalog.py). Cloud introductory rates can depend on credits.

## Migration notes

- The SDK lookup alias `gemini-flash-latest` resolves to Flash 3.8 on both hosts. Use an exact ID to pin your request. Records for provider redirects remain distinct. A replacement is a migration suggestion and may require a different API surface.
- Vertex retired Gemini 2.5 Pro and Flash on October 20 and five hosted open models on October 21. Their self-deployment alternatives require new endpoints. The gateway skips retired records when configured with this catalog. [Vertex blocks new and inactive projects for Flash 3.6](https://docs.cloud.google.com/gemini/platform/models/gemini/3-6-flash). Vertex lists January 28, 2027 for Flash 3.6, Flash 3.7 and Omni 1.1 Preview. Vertex 3.1 Flash Live Preview is a legacy SDK record. The current Live reference recommends 3.8 and does not establish a shutdown date for that preview. Use `us`, `eu`, `us-central1` or `asia-south1` for 3.8 Live.
- The direct Veo previews and first Omni Flash Preview are retired. Use Interactions for Omni 1.2. On Vertex choose the corresponding Veo `-001` ID for the video API. Vertex Transcribe keeps separate preview records for compatibility.
- OpenAI retired GPT Image 1 and 1.5. GPT Image 2, GPT-4o mini, GPT-5.4 nano, GPT-Live 1 and older Realtime routes have announced migrations. Azure version lifetimes are independent. The price review includes GPT-5.5 long context, GPT-6 cache writes, Claude Opus 5 and Sonnet 5.5 cache reads.
- [Meta removed Contributor from Model API](https://dev.meta.ai/docs/pricing-rate-limits) on December 16. Use Standard `muse-spark-1.2` explicitly. Both publication workflows require fresh evidence for all five operations against the installed wheel. Historical evidence remains scoped to its original model.
- The Qwen 3.8 Max preview redirects to Max. Kimi V1 records point to K3.1 Pro to avoid recommending another retiring ID. DeepSeek accepts V4 Flash IDs as redirects. Regional, deployment-specific and time-dependent rates remain application-owned.

## Verification

```bash
.venv/bin/python scripts/check_catalog_freshness.py --as-of 2026-12-16 --metadata-max-age-days 60
.venv/bin/python scripts/check_catalog_freshness.py --as-of 2027-01-01
.venv/bin/python examples/integrations/model_catalog.py
```

## Reviewed records

The table includes only the original review cohort. The catalog holds the per-model source URLs and evidence levels. Release histories support identification of older snapshots and do not guarantee regional availability.

| Provider | Reviewed | Status changes | Newly retired | Sources |
| --- | ---: | ---: | ---: | --- |
| openai | 25 | 8 | 2 | [Pricing](https://developers.openai.com/api/docs/pricing) · [Deprecations](https://developers.openai.com/api/docs/deprecations) · [Models](https://developers.openai.com/api/docs/models) |
| azure-openai | 15 | 2 | 0 | [Foundry models](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure) · [Retirement schedule](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule) |
| anthropic | 14 | 0 | 0 | [Lifecycle](https://platform.claude.com/docs/en/about-claude/model-deprecations) · [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) |
| bedrock | 11 | 0 | 0 | [Claude cards](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards-anthropic.html) · [Haiku 4.5](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-haiku-4-5.html) · [Nova status](https://docs.aws.amazon.com/nova/latest/userguide/additional-resources.html) · [Legacy](https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle-legacy.html) |
| gemini | 22 | 4 | 3 | [Lifecycle](https://aistudio.google.com/docs/deprecations) · [Pricing](https://aistudio.google.com/docs/pricing) · [Release notes](https://aistudio.google.com/docs/changelog) · [Models](https://aistudio.google.com/docs/models) |
| vertex | 45 | 15 | 9 | [Lifecycle](https://docs.cloud.google.com/gemini/platform/models/model-versions) · [MaaS](https://docs.cloud.google.com/gemini/platform/models/deprecations/open-models) · [Releases](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/release-notes) · [Prices](https://cloud.google.com/model-garden/pricing) · [Live](https://docs.cloud.google.com/gemini/platform/models/live-api) · [Speech](https://docs.cloud.google.com/text-to-speech/docs/gemini-tts) · [Transcribe](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-transcribe) · [Mistral](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/mistral) · [Lyria](https://docs.cloud.google.com/gemini/platform/models/lyria/lyria-3) · [Omni](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/omni-1-1-flash) |
| qwen | 35 | 1 | 0 | [Release history](https://www.alibabacloud.com/help/en/model-studio/newly-released-models) · [Max redirect](https://www.alibabacloud.com/en/notice/alibaba_cloud_model_studio_model_upgrade_notice_81a) · [Embeddings](https://help.aliyun.com/en/model-studio/embedding) · [Rerank](https://help.aliyun.com/en/model-studio/embedding-rerank-model/) · [Translation](https://help.aliyun.com/en/model-studio/qwen3-5-livetranslate-flash-realtime) |
| kimi | 4 | 0 | 0 | [Models](https://platform.kimi.ai/docs/api/models-overview) · [Legacy limits](https://www.kimi.ai/help/kimi-api/api-troubleshooting) · [Lifecycle](https://platform.kimi.ai/docs/pricing/chat) |
| deepseek | 3 | 0 | 0 | [Pricing and redirects](https://api-docs.deepseek.com/quick_start/pricing) · [Releases](https://api-docs.deepseek.com/updates/) |
| meta | 4 | 1 | 1 | [Standard models](https://dev.meta.ai/docs/models) · [Pricing and removals](https://dev.meta.ai/docs/pricing-rate-limits) |
| openrouter | 4 | 0 | 0 | [Hosted list](https://openrouter.ai/api/v1/models) · [Spark](https://openrouter.ai/meta/muse-spark-1.2) · [Glimmer](https://openrouter.ai/meta/muse-glimmer-30b) |
| ollama | 3 | 0 | 0 | [Llama](https://ollama.com/library/llama3.2) · [Glimmer tags](https://ollama.com/library/muse-glimmer) |
| vllm | 3 | 0 | 0 | [Glimmer](https://dev.meta.ai/docs/muse-glimmer/vllm) · [Scout](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) · [Maverick](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct) |

### openai

- **deprecated → retired**  `gpt-image-1`, `gpt-image-1.5`
- **limited**  `gpt-5.6-cyber`
- **stable**  `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`, `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-sol`, `gpt-image-2.5-flare`, `gpt-image-2.5-sunburst`, `gpt-realtime-2.1`, `gpt-realtime-2.1-mini`, `gpt-realtime-translate`, `gpt-realtime-whisper`
- **stable → deprecated**  `gpt-4o-mini`, `gpt-5.4-nano`, `gpt-image-2`, `gpt-live-1`, `gpt-realtime`, `gpt-realtime-2`

### azure-openai

- **deprecated → stable**  `gpt-image-1.5`
- **preview**  `gpt-chat-latest`
- **stable**  `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano`, `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`, `gpt-image-2`, `gpt-realtime-2.1`, `text-embedding-3-large`, `text-embedding-3-small`
- **stable → deprecated**  `gpt-realtime-2`

### anthropic

- **limited**  `claude-mythos-5`, `claude-mythos-5-1`
- **stable**  `claude-fable-5`, `claude-fable-5-1`, `claude-haiku-4-5-20251001`, `claude-haiku-5-5`, `claude-opus-4-6`, `claude-opus-4-7`, `claude-opus-4-8`, `claude-opus-5`, `claude-opus-5-5`, `claude-sonnet-4-6`, `claude-sonnet-5`, `claude-sonnet-5-5`

### bedrock

- **limited**  `anthropic.claude-mythos-5`
- **stable**  `amazon.nova-premier-v1:0`, `amazon.nova-pro-v1:0`, `anthropic.claude-fable-5`, `anthropic.claude-haiku-4-5-20251001-v1:0`, `anthropic.claude-haiku-5-5`, `anthropic.claude-opus-4-7`, `anthropic.claude-opus-4-8`, `anthropic.claude-opus-5`, `anthropic.claude-sonnet-4-6`, `anthropic.claude-sonnet-5`

### gemini

- **deprecated → retired**  `gemini-omni-flash-preview`
- **preview**  `gemini-3.1-flash-live-preview`, `gemini-3.1-pro-preview`, `gemini-3.5-live-translate-preview`, `lyria-3-clip-preview`, `lyria-3-pro-preview`
- **preview → retired**  `veo-3.1-fast-generate-preview`, `veo-3.1-generate-preview`
- **stable**  `gemini-3-pro-image`, `gemini-3.1-flash-image`, `gemini-3.1-flash-lite`, `gemini-3.1-flash-lite-image`, `gemini-3.5-flash-lite`, `gemini-3.5-transcribe`, `gemini-3.5-transcribe-live`, `gemini-3.6-flash`, `gemini-3.8-flash-lite-tts`, `gemini-3.8-flash-tts`, `gemini-3.8-live`, `gemini-3.8-live-extended-thinking`, `lyria-3.5`
- **stable → deprecated**  `gemini-2.5-flash`

### vertex

- **deprecated → retired**  `deepseek-ai/deepseek-v3.2-maas`, `minimaxai/minimax-m2-maas`, `moonshotai/kimi-k2-thinking-maas`, `qwen/qwen3-next-80b-a3b-instruct-maas`, `zai-org/glm-5-maas`
- **limited**  `gemini-3.8-flash-cyber`
- **preview**  `gemini-2.5-flash-lite-preview-tts`, `gemini-3.1-flash-tts-preview`, `gemini-3.1-pro-preview`, `gemini-3.1-pro-preview-customtools`, `gemini-3.5-live-translate-preview`, `gemini-3.5-transcribe-live-preview`, `gemini-3.5-transcribe-preview`, `gemini-robotics-er-2-preview`, `google/gemma-4-26b-a4b-it-maas`, `lyria-3-clip-preview`, `lyria-3-pro-preview`, `veo-3.1-lite-generate-001`, `zai-org/glm-5.2-maas`
- **preview → deprecated**  `gemini-3.1-flash-live-preview`, `gemini-omni-1.1-flash-preview`
- **preview → retired**  `veo-3.1-fast-generate-preview`, `veo-3.1-generate-preview`
- **stable**  `gemini-2.5-flash-tts`, `gemini-2.5-pro-tts`, `gemini-3-pro-image`, `gemini-3.1-flash-image`, `gemini-3.1-flash-lite`, `gemini-3.1-flash-lite-image`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-embedding-2`, `mistralai/codestral-2`, `mistralai/mistral-medium-3`, `mistralai/mistral-small-2503`, `openai/gpt-oss-120b-maas`, `veo-3.1-fast-generate-001`, `veo-3.1-generate-001`
- **stable → deprecated**  `gemini-2.5-flash-image`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-live-2.5-flash-native-audio`
- **stable → retired**  `gemini-2.5-flash`, `gemini-2.5-pro`

### qwen

- **preview**  `qwen3.7-max-preview`
- **preview → deprecated**  `qwen3.8-max-preview`
- **stable**  `qwen-flash`, `qwen-plus`, `qwen3-asr-flash`, `qwen3-asr-flash-2026-02-10`, `qwen3-asr-flash-realtime`, `qwen3-coder-flash`, `qwen3-coder-plus`, `qwen3-rerank`, `qwen3-tts-flash`, `qwen3-tts-instruct-flash`, `qwen3-tts-instruct-flash-2026-01-26`, `qwen3.5-plus`, `qwen3.5-plus-2026-04-20`, `qwen3.6-flash`, `qwen3.6-plus`, `qwen3.6-plus-2026-04-02`, `qwen3.7-max`, `qwen3.7-max-2026-05-20`, `qwen3.7-max-2026-06-08`, `qwen3.7-plus`, `qwen3.7-plus-2026-05-26`, `qwen3.7-text-embedding`, `qwen3.7-text-embedding-flash`, `qwen3.7-text-rerank`, `qwen3.8-flash`, `qwen3.8-livetranslate-flash-realtime`, `qwen3.8-max`, `qwen3.8-max-0902`, `qwen3.8-omni-flash`, `text-embedding-v3`, `text-embedding-v4`, `tongyi-embedding-vision-flash`, `tongyi-embedding-vision-plus`

### kimi

- **deprecated**  `moonshot-v1-128k`, `moonshot-v1-32k`, `moonshot-v1-8k`
- **stable**  `kimi-k3`

### deepseek

- **deprecated**  `deepseek-v4-flash`, `deepseek-v4-flash-vision-exp`
- **stable**  `deepseek-v4-pro`

### meta

- **preview**  `muse-spark-1.1`
- **preview → retired**  `muse-spark-1.2-contributor`
- **stable**  `muse-spark-1.2`, `muse-spark-1.3`

### openrouter

- **preview**  `meta/muse-spark-1.2`
- **stable**  `meta/muse-glimmer-30b`, `openai/gpt-4o-mini`, `openai/gpt-5.4-mini`

### ollama

- **stable**  `llama3.2`, `muse-glimmer:30b`, `muse-glimmer:30b-mlx`

### vllm

- **stable**  `meta-llama/Llama-4-Maverick-17B-128E-Instruct`, `meta-llama/Llama-4-Scout-17B-16E-Instruct`, `meta-models/Muse-Glimmer-30B`
