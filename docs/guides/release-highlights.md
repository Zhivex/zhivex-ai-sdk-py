# Release And Model Highlights

Version 0.32.0 was published on [PyPI](https://pypi.org/project/zhivex-ai-sdk/0.32.0/) on 2027-01-02 (UTC). It corrects agent history, approvals and streaming, normalizes finish reasons, errors and token usage, and keeps reasoning across turns. It adds declared model profiles, shared decisions, third-party Vertex models, model-aware Bedrock and new media clients. **Before upgrading**, read the [0.32.0 upgrade guide](../releases/0.32.0.md#upgrading). The [release notes](../releases/0.32.0.md) list the [verified distribution hashes](../releases/0.32.0.md#verification-and-publication) and cover Vertex Carbon, Kimi K3.1, Claude 5.2, Azure GPT-6.2/6.3, Terra, DeepSeek web tools and new media routes. For Gemini Developer API speech, migrate to `gemini-3.8-flash-tts` before January 30, 2027. The [Decisions example](../../examples/text/gemini_decisions.py) and [Live and Duplex example](../../examples/realtime/gemini_realtime.py) use Beta provider features.

Version 0.31.0 was published on [PyPI](https://pypi.org/project/zhivex-ai-sdk/0.31.0/)
on 2026-12-16 (UTC). It adds optional gateway replay limits and fixes
live-agent redaction, approval recovery and workflow retry keys.

**Before upgrading from an earlier version**, finish or reconcile in-flight retryable agent steps.
See the [upgrade guide](../releases/0.31.0.md#upgrading) and
[verified distribution hashes](../releases/0.31.0.md#verification-and-publication).

[Version 0.30.0](https://pypi.org/project/zhivex-ai-sdk/0.30.0/) was published
on 2026-12-12. It adds GPT-6.3 Astra, GPT-6.2, Gemini 4,
Qwen4-Max and Claude Haiku 5.5, and fixes streaming fallback, tool execution
and session recovery. See the [0.30.0 release notes](../releases/0.30.0.md)
for compatibility details and publication status.

Version 0.29.0 adds **Experimental**, application-owned
OpenAI Responses GA computer execution and independent task verification in
`zhivex_ai.experimental`. It preserves the Stable root API and existing preview
declarations. Protected exact-artifact certification and
[PyPI publication](https://pypi.org/project/zhivex-ai-sdk/0.29.0/) completed on
2026-10-06 in [release workflow 37500464382](https://github.com/Zhivex/zhivex-ai-sdk-py/actions/runs/37500464382),
from `b25230c9af18dcf6a70b3c67b4c73f95d9851975`. No native
computer parity across providers is claimed. See the
[0.29.0 release scope](../releases/0.29.0.md) and
[computer execution contracts and limitations](../COMPUTER_USE.md).

The prior 0.28.4 reliability release completed protected
certification and [PyPI publication](https://pypi.org/project/zhivex-ai-sdk/0.28.4/)
on 2026-10-04 in [release workflow 37220854989](https://github.com/Zhivex/zhivex-ai-sdk-py/actions/runs/37220854989),
from `73a5dd44ac8ce391104da4f19400af25b9a6e407`. It does not contain the
computer-use changes. See its [release history](../releases/0.28.4.md), the
[architecture guide](../ARCHITECTURE.md) and
[model refresh](../MODEL_REFRESH_2026_09_30.md).

## January model refresh

The [January 1 refresh](../MODEL_REFRESH_2027_01_01.md) adds Gemini Helium, Kimi K3.2 Flash, Claude 5.6, GPT-6.2 Cyber, GPT-Live 1.2 and Muse Wonder and Ember. Unprofiled IDs from these families inherit a family contract, and `entry.retirement_date` exposes announced retirements. The same guide covers [reasoning continuity across turns](../MODEL_REFRESH_2027_01_01.md#reasoning-continuity), [Claude thinking block binding](../MODEL_REFRESH_2027_01_01.md#claude-thinking-block-binding) and the [Gemini `store=False` default](../MODEL_REFRESH_2027_01_01.md#gemini-request-storage). Use the Beta `zhivex_ai.model_profiles` namespace to [declare a base model or capabilities](../MODEL_REFRESH_2027_01_01.md#declared-model-profiles) for an Azure deployment or a new model ID. Its [catalog completion](../MODEL_REFRESH_2027_01_01.md#catalog-completion) fills in prices and limits, and `ModelPricing` accepts `per_minute`, `per_image` and `per_request`.

`vertex("<publisher>/<model>")` routes Claude, Meta Muse, OpenAI GPT, Grok and DeepSeek to their own endpoints (Beta). See [third-party Vertex models](../providers/vertex-partner-models.md).

`create_bedrock` applies per-family reasoning, structured output and realtime contracts and can use the OpenAI-compatible APIs (Experimental). See the [Bedrock guide](../providers/bedrock.md).

`decide` from `zhivex_ai.decisions` (Beta) classifies and scores input with one contract across OpenAI, Gemini, Vertex, Qwen, Ollama and vLLM. See the [decisions guide](../DECISIONS.md).

## December model refresh

Use `create_openai()("gpt-6.3-astra")` for GPT-6.3 Astra on OpenAI Responses. The [Python example](../../examples/text/openai_text.py) uses low reasoning effort. Astra 6.3 accepts audio input and supports uploaded video with the native `video_read` tool. Existing 6.2 IDs keep their original routes. See [Astra 6.3 examples and compatibility](../MODEL_REFRESH_2026_12_08.md#gpt-63-astra).

The catalog adds Gemini 4, GPT-6.2 and Qwen4-Max across 14 provider and model combinations. Choose the route for the operation you need. Gemini Live uses a realtime model, OpenAI tools use Responses, and Qwen native JSON schemas use Chat Completions. Catalog entries now expose optional token limits and cache-write pricing. See the [host and operation table, examples and limits](../MODEL_REFRESH_2026_12_08.md).

## September model refresh

The catalog adds GPT-6 Astra (OpenAI and Azure deployment reference), Claude Fable 5.1 and restricted Mythos 5.1, Gemini 3.8 Flash (Gemini and Vertex), Qwen3.8-Max-0902, and Experimental DeepSeek V4 Flash Vision. New model IDs retain provider-specific validation and do not imply live release certification. See [verified sources and limitations](../MODEL_REFRESH_2026_09.md).

## Stable application-owned catalogs

The [December 16 review](../MODEL_REFRESH_2026_12_16.md) covers 188 older entries. Use `entry.pricing.for_date()` when pricing is present to read the current rate. It returns `None` outside the reviewed windows. The gateway follows consecutive prices automatically, including the January 1 Flash increase. For Vertex, configure a location-specific catalog as shown in the [example](../../examples/integrations/model_catalog.py).

Use `ModelCatalog`, `ModelCatalogEntry`, `ModelPricing`, and `create_model_catalog` from `zhivex_ai` for reviewed application metadata. The schema and lookup contract are Stable; `default_model_catalog` remains a Beta snapshot. See [the runnable catalog example](../../examples/integrations/model_catalog.py). Local agent persistence is also Stable within its [single-host and concurrency boundaries](../agents/durable-state.md#local-storage-guarantees). The distribution remains Beta.

## Adoption features from 0.24.0 and 0.25.0

Version `0.25.0`, published on 2026-09-18, adds Qwen3.8 Omni Flash multimodal support. See the [0.25.0 release plan](../releases/0.25.0.md).

Version `0.24.0`, published on 2026-09-16, adds Beta `zhivex init` and an [installed durable walkthrough](../QUICKSTART.md#installed-durable-walkthrough),
[OTLP recipes](../OBSERVABILITY.md#verified-otlp-recipe-hu16) and
[reproducible performance evidence](../PERFORMANCE.md). See the [0.24.0 release plan](../releases/0.24.0.md). The scaffold composes existing APIs. CLI and observability remain Beta; local
storage is promoted separately under the guarantees documented in [durable state](../agents/durable-state.md#local-storage-guarantees).

## September 16 provider update

DeepSeek V4.1 Flash and Meta `muse-spark-1.3` have explicit offline contracts. The Meta 1.3 model extension remains Beta; the existing 1.2 Stable cohort and its certification records are unchanged. OpenAI image 2.5 and Lyria 3.5 use existing native media clients. Gemini Live 3.8 and GPT-Live remain Experimental SDK integrations even though the upstream models are GA.

New native entrypoints are `openai.native.agent_sessions()` (Beta managed Agents sessions), `openai.native.live()` (Experimental GPT-Live WebSocket/WebRTC), and `anthropic.native.messages()` (Beta Messages/compaction). These do not replace the portable `Agent` runtime. See [usage, sources and evidence boundaries](../MODEL_REFRESH_2026_09_16.md). New model contracts do not certify a release wheel.

Published version `0.25.0` adds the September provider refresh and native session APIs. See the [release plan](../releases/0.25.0.md) for migration and validation notes.

Realtime event consumers can import every normalized event variant from
`zhivex_ai.live`, including `RealtimeGoAwayEvent` and
`RealtimeSessionResumptionEvent`; these notifications are Stable.

GPT-Live `gpt-live-1.1` uses a separate native WebSocket path with durable Agent client delegation. See the [GPT-Live contract and certification scope](../agents/gpt-live.md); `realtime_model("gpt-live-*")` opens a narrower Beta audio session on the same endpoint.

Vertex's catalog distinguishes restricted targets: Gemini 3.8 Flash Cyber is
`limited` and has no function/hosted tool support; Robotics ER 2 remains
early-access Preview. These entries do not imply project access or live
certification. See the [Vertex guide](../providers/vertex.md).

For the Beta native Vertex Responses API, see
[`examples/integrations/vertex.py`](../../examples/integrations/vertex.py) with
`--adc --project PROJECT --responses`. This requires access to a compatible model;
Grok 4.6 is not live-verified in the current integration project.

Vertex also catalogs the global Preview endpoint `gemini-3.1-pro-preview-customtools`; see the [Vertex guide](../providers/vertex.md#gemini-pro-custom-tools-endpoint) for scope and integration evidence.

Vertex also routes `openai/gpt-oss-120b-maas` (or `gpt-oss-120b-maas`) through Google's global Chat Completions endpoint. See the [coverage and integration evidence](../providers/vertex.md#openai-gpt-oss-120b-on-google).

Vertex Mistral Medium 3 has Beta normalized text/streaming routing through regional raw prediction endpoints. See [setup and current live limitations](../providers/vertex.md#mistral-partner-models).

Native Model Garden also exposes Beta endpoint lifecycle and explicit deploy/undeploy operations; see the [endpoint guide](../providers/vertex.md#endpoint-lifecycle-and-deployment-beta) for operation handling and validation limits.
It also provides a separate [project model registry](../providers/vertex.md#project-model-registry-beta) for registering existing cloud artifacts and managing model metadata.

Beta `vertex.native.rag()` exposes native RAG corpus/file management and retrieval; [scope and limitations](../providers/vertex.md#native-rag-engine-beta).

## September 2026 model refresh

The [September 30 refresh guide](../MODEL_REFRESH_2026_09_30.md) covers GPT-6 Sol/Luna and GPT-6.1 Sol, Claude Opus/Sonnet 5.5, Gemini 3.8 TTS/Voices, and Qwen 3.7 text reranking. OpenAI hosted multi-agent uses `provider.native.language_model(...)` with native provider options. Gemini Voices and Qwen rerank are Beta native clients; their contracts do not expand portable support. Azure and Bedrock support are unchanged.
