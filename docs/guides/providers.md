# Provider Factories And Behavior

The core package exposes portable and Tier-1 factories from `zhivex_ai`:

- `create_openai()`
- `create_azure_openai()`
- `create_anthropic()`
- `create_gemini()`
- `create_vertex()`
- `create_vllm()`
- `create_qwen()`
- `create_kimi()`
- `create_meta()`
- `create_deepseek()`

Native-only or compatibility providers are explicit Experimental imports:

- `from zhivex_ai.experimental import create_bedrock`
- `from zhivex_ai.experimental import create_openrouter`
- `from zhivex_ai.experimental import create_ollama`

Every factory now returns a `ProviderBundle`.

Portable usage:

- `provider("model-id")`
- `provider.language_model("model-id")`
- `provider.embedding_model(...)`
- `provider.transcription_model(...)`
- `provider.speech_model(...)`
- `provider.grounded_language_model(...)`

Native usage:

- `provider.native.language_model("model-id")`
- `provider.native.embedding_model(...)`
- `provider.native.transcription_model(...)`
- `provider.native.speech_model(...)`
- `provider.native.grounded_language_model(...)`
- `provider.native.realtime_model(...)`

Portable model construction fails fast when the provider does not hold the portable badge. That is intentional: the default path is the portability promise, and `provider.native` is the explicit escape hatch.

OpenAI-compatible providers such as OpenRouter, Qwen, Ollama, and vLLM reuse normalized adapter paths internally. Qwen and vLLM participate in the tier-1 portable story; Ollama and OpenRouter remain outside the tier-1 portable contract. Kimi/Moonshot and DeepSeek use dedicated Chat Completions adapters so their reasoning, tool replay, streaming, and error semantics remain faithful to their official APIs.

Meta uses a dedicated Model API adapter rather than the generic OpenAI-compatible helper. `create_meta()` with Standard `muse-spark-1.2` is Stable and tier-1 for portable text, streaming, structured output, callable tools, agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`; `tool_choice` is `auto` only. Portable retrieval is SDK-owned prompt context, not Meta Files or hosted search. Responses routing for hosted tools, file inputs, native `previous_response_id` continuation, and other native extras remains Beta.

Azure OpenAI supports API key authentication and Microsoft Entra ID authentication through the versionless `/openai/v1` route. API key usage reads `AZURE_OPENAI_API_KEY` plus `AZURE_OPENAI_ENDPOINT`; Entra ID usage passes a token or token provider explicitly and is mutually exclusive with API keys.

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from zhivex_ai import create_azure_openai

token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://ai.azure.com/.default",
)

provider = create_azure_openai(
    endpoint="https://YOUR-RESOURCE-NAME.openai.azure.com",
    entra_token_provider=token_provider,
)
```

The SDK does not depend on `azure-identity`; install it in your application if you want to use `DefaultAzureCredential`. Requests use the versionless `/openai/v1` API; the `api_version` argument is deprecated and can be removed.

Qwen/Alibaba Cloud Model Studio native usage:

```python
import asyncio

from zhivex_ai import ReasoningConfig, create_qwen, generate_text, qwen_web_search_tool


async def main() -> None:
    provider = create_qwen(region="intl")  # qwen3.8-max GA pay-as-you-go
    result = await generate_text(
        model=provider.native.language_model("qwen3.8-max"),
        prompt="Summarize the latest Qwen hosted tool surface.",
        tools={"search": qwen_web_search_tool()},
        reasoning=ReasoningConfig(effort="medium"),
    )
    print(result.text)


asyncio.run(main())
```

`create_qwen()` reads `QWEN_API_KEY` or the official `DASHSCOPE_API_KEY`. By default it targets Alibaba Cloud Model Studio's Singapore-compatible endpoint with `region="intl"` and uses the current `/compatible-mode/v1/responses` path; use `region="us"` for US Virginia or `region="cn"` for China Beijing. Existing DashScope domains remain supported, while a workspace-specific domain can be supplied with `base_url=...`; reserve `responses_base_url=...` for a gateway whose Responses root differs. GA `qwen3.8-max` uses Responses for text, streaming, images, reasoning, functions, and hosted tools. The adapter selects `/chat/completions` only for native JSON Schema output, `FilePart(url=..., media_type="video/mp4")` input, or a reasoning token budget; structured output is always sent with thinking disabled. Use `qwen3.8-max` for new requests. Alibaba redirects the old preview ID. Web Extractor must be registered together with Web Search, and explicit thinking cannot be combined with forced required/named tool choice. Singapore Batch currently supports the stable `qwen-max`, `qwen-plus`, `qwen-flash`, and `qwen-turbo` aliases, so check regional model availability before submitting a batch.

Qwen Audio 3.x and 4, Qwen-Image and Wan video are available through the native audio, realtime, `images()` and `videos()` APIs. See the [media guide](../providers/media.md#qwen-media-beta).

Qwen3.8 LiveTranslate has a Beta native WebSocket integration through
`provider.native.realtime_model("qwen3.8-livetranslate-flash-realtime")`:
bilingual text/audio streaming, terminology, speaker/voice metadata, JPEG context,
and graceful session finalization. See [configuration, examples and validation](../providers/qwen-live-translate.md).

Qwen3.8 Omni Flash is available through `provider.native.language_model("qwen3.8-omni-flash")`.
It accepts mixed text, `ImagePart`, and `FilePart` audio/video inputs and returns text.
Media uses Responses (`input_audio.audio_url`, `input_video.video_url`), including streaming;
`ReasoningConfig(budget_tokens=...)` selects Chat Completions. Hosted web search
on that route uses `search_strategy="agent"` and streaming internally, including
when called through `generate_text`; configured Responses search tools
require effort-based reasoning. Use URL or base64
`FilePart.data` with an explicit MIME type. Media belongs only in user messages.
For spatial audio, set `FilePart.provider_metadata={"qwen": {"use_multichannel": True}}`.
Use `ReasoningConfig(effort="none")` to disable default thinking. Callable tools and
`qwen_web_search_tool()` are supported; other hosted tools, speech output, and realtime
are outside this model's contract. `generate_object(mode="auto")` uses prompted JSON;
`mode="native"` is unsupported because no native JSON Schema guarantee is documented.
Omni's native multimodal extension remains Beta; model metadata and local smoke results
are distinct from exact-wheel release certification. See the
[official model guide](https://www.alibabacloud.com/help/en/model-studio/qwen-omni).

```python
from zhivex_ai import FilePart, ModelMessage, ReasoningConfig, TextPart, create_qwen, generate_text

provider = create_qwen(region="intl")
result = await generate_text(
    model=provider.native.language_model("qwen3.8-omni-flash"),
    messages=[ModelMessage(role="user", parts=[
        TextPart(text="Summarize this recording."),
        FilePart(url=audio_url, media_type="audio/wav"),
    ])],
    reasoning=ReasoningConfig(effort="low"),
)
```

See `examples/text/qwen_native.py` for a fuller provider-specific example covering Qwen3.8 text/reasoning, JSON Schema output, optional video, hosted web search, embeddings, optional Qwen Audio transcription, and optional Qwen Audio speech.

Meta Model API usage:

```python
import asyncio

from zhivex_ai import create_meta, generate_text, meta_web_search_tool


async def main() -> None:
    meta = create_meta()  # MODEL_API_KEY
    result = await generate_text(
        model=meta.native.language_model("muse-spark-1.2"),
        prompt="Summarize the latest relevant public information.",
        tools={"web_search": meta_web_search_tool()},
    )
    print(result.text)


asyncio.run(main())
```

Use `meta("muse-spark-1.2")` for the portable text/tool/structured-output path and `PortableRetrievalConfig` when the application already owns the retrieved document text. That retrieval path only adds bounded context to the portable request. Hosted `web_search` and `tool_search`, raw Responses continuation, and Files are Beta native features. Meta retired the Contributor API route on December 16, 2026. Muse Glimmer and Llama 4 are open-weight/host routes rather than direct Meta Model API IDs; their exact structured-output and tool behavior depends on the runtime. See [docs/providers/meta.md](../providers/meta.md) and [meta_text.py](../../examples/text/meta_text.py). Muse image, video and voice models and SAM segmentation are covered in the [media guide](../providers/media.md#meta-media-beta).

vLLM usage targets its OpenAI-compatible server:

```python
import asyncio

from zhivex_ai import create_vllm, generate_text


async def main() -> None:
    provider = create_vllm(base_url="http://localhost:8000/v1")
    result = await generate_text(
        model=provider("NousResearch/Meta-Llama-3-8B-Instruct"),
        prompt="Explain vLLM in one sentence.",
    )
    print(result.text)


asyncio.run(main())
```

`create_vllm()` reads `VLLM_API_KEY` and `VLLM_BASE_URL`; local development can omit the API key and use the default compatibility token `vllm`. The tier-1 guarantee covers the SDK primitives vLLM exposes through OpenAI-compatible routes: text generation, streaming, structured output/tools, embeddings, transcription, and realtime ASR. Realtime ASR takes mono 16 kHz PCM16 audio; see the [January 1 refresh](../MODEL_REFRESH_2027_01_01.md#adapter-corrections). Model-specific tasks still matter: embeddings require an embedding model, transcription/realtime require ASR-capable vLLM setup, and vLLM custom endpoints such as tokenize, rerank, classify, and score are intentionally outside the SDK surface for now. A Qwen2.5 server that should execute automatic tool calls must enable vLLM's parser explicitly with `--enable-auto-tool-choice --tool-call-parser hermes`; the SDK agent smoke fails closed when the server only returns unparsed tool-call text.

Kimi/Moonshot native usage:

```python
import asyncio

from zhivex_ai import ImagePart, ReasoningConfig, create_kimi, generate_text, user


async def main() -> None:
    kimi = create_kimi()  # MOONSHOT_API_KEY, then KIMI_API_KEY

    result = await generate_text(
        model=kimi.native.language_model("kimi-k3"),
        messages=[
            user(
                [
                    ImagePart(image="data:image/png;base64,..."),
                ]
            )
        ],
        reasoning=ReasoningConfig(effort="high"),
    )
    print(result.text)


asyncio.run(main())
```

Kimi files, batch jobs, token estimation, and official tools are native-only:

```python
kimi = create_kimi()

uploaded = await kimi.files().upload(
    data=b'{"custom_id":"1","method":"POST","url":"/v1/chat/completions","body":{"model":"kimi-k3","messages":[{"role":"user","content":"hi"}]}}\n',
    filename="batch.jsonl",
    media_type="application/jsonl",
    purpose="batch",
)

batch = await kimi.batches().create(
    {
        "input_file_id": uploaded.id,
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
    }
)

tokens = await kimi.tokens().count(model_id="kimi-k3", prompt="hello")
tools = await kimi.formulas().toolset(["moonshot/web-search:latest"])
```

DeepSeek V4.1 Flash usage:

```python
import asyncio

from zhivex_ai import ReasoningConfig, create_deepseek, generate_text


async def main() -> None:
    deepseek = create_deepseek()  # DEEPSEEK_API_KEY
    result = await generate_text(
        model=deepseek("deepseek-flash"),
        prompt="Explain the portable DeepSeek integration in one sentence.",
        reasoning=ReasoningConfig(effort="high"),
    )
    print(result.text)


asyncio.run(main())
```

DeepSeek thinking is enabled by default. The current `deepseek-flash` route and the provider-redirected legacy Flash IDs accept user images. Every model maps minimal/low to low, medium/high/xhigh to high, and max/ultra to max. Native `top_p` in [0.95, 1] works with thinking; custom values with thinking disabled are rejected. Temperature and forced tool choice retain the existing non-thinking selection. `tool_choice="auto"` and `"none"` keep thinking on. `deepseek-flash` accepts documents uploaded with `provider.files()` as `FilePart(file_id=...)`. V4 Pro keeps its separate text contract. See `examples/text/deepseek_native.py` and [the September 16 refresh](../MODEL_REFRESH_2026_09_16.md).

Local Ollama usage follows the same native escape hatch:

```python
import asyncio

from zhivex_ai import generate_text
from zhivex_ai.experimental import create_ollama


async def main() -> None:
    provider = create_ollama(base_url="http://localhost:11434/v1")
    result = await generate_text(
        model=provider.native.language_model("llama3.2"),
        prompt="Explain Zhivex AI SDK in one sentence.",
    )
    print(result.text)


asyncio.run(main())
```

For local Ollama installs, `api_key="ollama"` is the default compatibility token and is usually sufficient. `OLLAMA_API_KEY` is read only when `base_url` is `https://ollama.com/v1`. For a proxy or another hosted gateway, pass `api_key` explicitly.

Adapters may also expose optional factories such as:

- `provider.native.realtime_model("gpt-realtime-2.1")`
- `provider.files()`
- `provider.images()`
- `provider.videos()`
- `provider.media()`
- `provider.uploads()`
- `provider.tokens()`
- `provider.file_search_stores()`
- `provider.batches()`
- `provider.interactions()`
- `provider.formulas()`
- `provider.responses()`
- `provider.conversations()`

OpenAI and Azure OpenAI providers may additionally expose low-level lifecycle clients:

- `provider.responses()` for raw Responses API operations such as `create`, `create_background`, `retrieve`, `wait`, `cancel`, `compact`, and `list_input_items`
- `provider.conversations()` for raw Conversations API operations such as `create`, `retrieve`, `update`, `create_item`, and `list_items`
- `provider.file_search_stores()` for Vector Store / File Search lifecycle operations such as `create`, `update`, `search`, `upload`, `list_documents`, `get_operation`, and `wait_operation`
- `provider.images()` for standalone image generation and edit flows
- `provider.uploads()` for multi-part uploads that complete into reusable OpenAI Files
- `provider.moderations()` for raw Moderations API requests
- `provider.batches()` for raw Batch API lifecycle operations such as `create`, `retrieve`, `list`, and `cancel`
- `provider.containers()` for container lifecycle and container-file management
- `provider.skills()` for skill lifecycle and skill-version management

OpenAI helper builders cover the modern hosted-tool surface, including file search filters, code-interpreter containers, shell environments, MCP servers, inline skills, skill references, custom tools, namespaces, and tool search.

## Tool Calling Notes

Tool support now follows the same rule everywhere:

- The portable layer accepts only the SDK-owned contract. It rejects `provider_options` and any provider-managed tool payloads.
- `N/A` in the portable table means model construction through `provider(...)` is disabled for that provider; native capability values belong to the separate `Native Extras` table.
- Provider-specific hosted tools, raw Responses settings, Gemini built-in tools, and similar knobs must go through `provider.native.*`.
- First-class hosted tool definitions are the preferred native path for OpenAI, Azure OpenAI, Gemini, Vertex, and Anthropic. Legacy raw `provider_options` payloads remain accepted where already supported for backward compatibility.
- A forced `tool_choice` (`"required"` or `ToolChoiceName(...)`) applies only to the first step of a multi-step run. Later steps and agent handoffs use the provider default. `"auto"` and `"none"` apply to every step. `resume_agent_run(...)` does not inherit `tool_choice`; omit it on resume unless the first resumed step should force a tool again.
- With `ToolExecutionOptions(parallel=True, stop_on_error=True)`, the first tool failure stops queued tools and cancels running siblings.
- Hosted tools now fail fast in the shared foundation layer when they target the wrong provider, request an unsupported hosted-tool class, or use hosted-only combinations such as unsupported `tool_choice="none"` / `ToolChoiceName(...)`.
- The `Agent Capabilities` table in the [README](../../README.md) is beta metadata. It documents the current hosted-tool and provider-managed approval story, but it is not a stable promise that every provider will keep identical semantics release to release.
- Tier-1 support means the provider participates in the stable surface story, production API examples, and contract-level support assertions in this repository.
- Tier-1 is primarily an offline contract/support classification. It does not certify that every provider, model, or operation was live-smoked for the current release SHA; live claims apply only to the exact configured smoke evidence recorded for that artifact and SHA.
- Anthropic is part of the tier-1 text-generation story in this SDK. Claude Opus 5, Fable 5, Sonnet 5, restricted-access Mythos 5, and Opus 4.8 are cataloged. Opus 5 uses adaptive thinking by default; `ReasoningConfig(effort="low" | "medium" | "high" | "xhigh" | "max")` selects effort, while `ReasoningConfig(effort="none")` disables thinking only through `high`. Manual thinking budgets and non-default sampling are rejected for Opus 5. Forced tool choice is supported with adaptive thinking; the `auto`/`none` restriction applies only to manual extended thinking on older models.
- Claude Opus 5, Fable 5, restricted-access Mythos 5, and Opus 4.8 accept mid-conversation `ModelMessage(role="system", ...)` sections on the Anthropic native path when they follow Anthropic's placement rules. Opus 5 does not support assistant prefill or server-side Web Fetch. Fast mode remains a native escape hatch through `provider_options={"speed": "fast"}` and the adapter adds its required beta header.
- `TokenUsage.input_tokens` and `output_tokens` are inclusive totals on every provider. `cached_input_tokens`, `cache_write_input_tokens` and `reasoning_tokens` report the cache and reasoning share when the provider supplies it; see [cost and budget guards](../OPERATIONS.md#cost-and-budgets).
- `finish_reason` uses one vocabulary across providers: a turn that calls a tool reports `"tool-calls"`, a model refusal reports `"refusal"`, and a safety filter or blocked prompt reports `"content-filter"`. `provider_finish_reason` keeps the raw provider value. Network failures raise `ProviderConnectionError` and undecodable responses raise `ProviderResponseError`; see [retry and backoff](../OPERATIONS.md#retry-and-backoff).
- Anthropic `stop_reason="refusal"` is normalized as `finish_reason="refusal"` while preserving `provider_finish_reason` and `stop_details`; collected partial streaming text is discarded after a refusal. Gateway routes treat `"refusal"` and `"content-filter"` results from every provider the same way and use `fallback_on_refusal=False` by default so a primary refusal is not re-sent to fallbacks unless the route explicitly opts in with `fallback_on_refusal=True`. Anthropic server-side fallback remains a beta raw `provider_options` escape hatch.
- Anthropic hosted-tool helpers now default to `web_search_20260318`, `web_fetch_20260318`, and GA `code_execution_20260521`. `anthropic_mcp_server()` keeps its compatibility default; opt into current MCP with `version="current"` when the target account/model supports it.
- OpenAI, Anthropic, Azure OpenAI, Gemini, Vertex, Qwen, Kimi, DeepSeek, Meta Model API, and vLLM now participate in the tier-1 portable text-generation contract. Meta's Stable scope is Standard `muse-spark-1.2` text, streaming, structured output, callable tools, and agent tool loops with `tool_choice="auto"`; its native/hosted extensions remain Beta.
- vLLM is tier-1 for the SDK primitives backed by its OpenAI-compatible server. Embeddings, transcription, and realtime ASR depend on serving compatible model tasks in vLLM; vLLM custom endpoints such as tokenize, rerank, classify, and score are not SDK APIs yet.
- OpenAI catalog guidance tracks the GA GPT-5.6 family: `gpt-5.6-sol` (alias `gpt-5.6`) for flagship work, `gpt-5.6-terra` for balanced workloads, and `gpt-5.6-luna` for high-volume paths. Responses is the recommended route for reasoning and tools; `ReasoningConfig` supports efforts through `max`.
- Azure OpenAI hosted-tool helpers map OpenAI-style tool payloads for native model calls, and the Azure provider bundle mirrors the beta native lifecycle clients for vector-store/file-search administration, Responses, and Conversations through `/openai/v1`. The catalog tracks the GPT-5.6 family, `gpt-chat-latest`, and `gpt-realtime-2.1`; actual deployments remain region/quota dependent. The Beta `images()` client generates and edits images on a named deployment.
- Gemini and Vertex are portable for the core contract. Both support `gemini-4-carbon` for text; `gemini-3.6-flash` and `gemini-3.5-flash-lite` retain exact offline-contract evidence and reject unsupported custom sampling and prefilled assistant turns before dispatch. Gemini Developer API guidance also tracks GA Interactions-only `gemini-omni-1.2-flash`, Transcribe, and `gemini-3.1-flash-lite-image`; Vertex supports Omni 1.2 through native Interactions and retains the older Preview ID; see the [Vertex guide](../providers/vertex.md). Gemini built-in tools remain native-only entrypoints.
- Gemini function-calling preserves Google `functionCall.id` / `functionResponse.id` for Gemini 3 tool loops, while continuing to preserve `thoughtSignature` for reasoning-aware tool handoffs.
- Gateway routing emits exactly one terminal `on_attempt` payload for each executed retry or skipped target. Terminal events carry deterministic `attemptId`, `phase="finished"`, `terminal=True`, typed `errorType`, measured `latencyMs`, retry/target indexes, and a machine-readable `reason` for policy skips or refusals; observer failures do not change provider outcomes. A configured `model_catalog` actively ranks fallbacks from typed recommendations and supplies capability, availability, and cost evidence through `result.route_decision.target_evidence`; cataloged models never use `pro`/`flash`/`lite` name heuristics. Cost ceilings and required capabilities fail closed when their catalog evidence is missing. Uncataloged routes retain the legacy scoring path, and unknown-price targets remain eligible when no ceiling is configured. Use `GatewayConfig(fail_on_missing_adapter=True)` for production routes where a missing provider adapter should fail fast instead of falling through to a fallback. See [docs/GATEWAY.md](../GATEWAY.md) for behavior and migration guidance.
- Bedrock, OpenRouter, and Ollama remain available, but only through `provider.native` until they satisfy the portable contract end to end. OpenRouter media and Ollama audio are described in the [media guide](../providers/media.md#openrouter-media-experimental). Bedrock Converse has no `none` tool choice, so `tool_choice="none"` omits the tools and sends earlier tool calls and results as text.
- Qwen catalog guidance now starts with GA `qwen3.8-max` for pay-as-you-go Singapore. Text, streaming, image understanding, function tools, all seven portable reasoning efforts, and the five announced built-ins use the current `/compatible-mode/v1/responses` route. Mixed vision input follows Qwen's current Responses `input_text` / `input_image` content contract; the legacy `/api/v2/apps/protocols/compatible-mode/v1` route is not used.
- `qwen3.8-max` transparently selects Chat Completions for native JSON Schema output, `FilePart` image/video inputs, or `ReasoningConfig.budget_tokens`, because those operations are not part of Qwen Responses. Structured output disables thinking, video uses `video_url`, and Chat reasoning state is preserved as Qwen `provider-data` for replay. Qwen hosted helpers cover `web_search`, `web_extractor`, `code_interpreter`, `web_search_image`, and `image_search`; Web Extractor still requires Web Search. Alibaba redirects the deprecated `qwen3.8-max-preview` ID to `qwen3.8-max`.
- Qwen native support also includes raw `provider.responses()`, Files, Batch, Qwen Audio speech and transcription, Qwen-Image, and Wan video. File Search is exposed as a hosted Responses tool with `vector_store_ids`, not as a lifecycle client. Explicit reasoning-enabled requests must leave forced tool choice on `auto`; when no reasoning mode is selected, the `qwen3.8-max` adapter disables its default thinking only as needed to honor portable forced tool choice. Batch model availability is regional: Singapore currently documents the stable `qwen-max`, `qwen-plus`, `qwen-flash`, and `qwen-turbo` aliases.
- Kimi/Moonshot uses the official Chat Completions route for portable text generation, streaming, structured output, and callable tools. `create_kimi()` reads `MOONSHOT_API_KEY` first, then `KIMI_API_KEY`, and defaults to `https://api.moonshot.ai/v1`.
- Kimi native support includes K3.1 Pro, Highspeed and K3 (`kimi-k3`) with always-on reasoning, `reasoning_effort` values `low`/`high`/`max`, native vision, callable tools and strict structured output. K2.6/K2.5 retain their separate `thinking` contract. Moonshot Files, Batch, token estimation and the beta `provider.formulas()` client remain available; embeddings, speech, and transcription are not claimed.
- DeepSeek uses its official Chat Completions API for portable text generation, streaming, JSON structured output, callable tools, and V4 thinking. `create_deepseek()` reads `DEEPSEEK_API_KEY`, optionally `DEEPSEEK_BASE_URL`, and otherwise targets `https://api.deepseek.com`. `api_mode="responses"` selects the Beta Responses route with native JSON Schema output, and `deepseek_tools()` exposes Search, Fetch, OCR, ASR and TTS; see the [media guide](../providers/media.md#deepseek-responses-and-tools-beta).
- The current DeepSeek catalog entries are `deepseek-flash` and `deepseek-v4-pro`. The adapter rejects retired `deepseek-chat` / `deepseek-reasoner` IDs, preserves `reasoning_content` across tool loops, maps portable reasoning effort, and fails fast on combinations that DeepSeek thinking does not accept. Flash accepts images. Its Beta native web search and URL reading tools preserve server calls and citations.
- Ollama defaults to `base_url="http://localhost:11434/v1"` and `api_key="ollama"` for local compatibility setups. Use `provider.native.*` for Ollama examples and set `OLLAMA_API_KEY` for direct cloud access at `https://ollama.com/v1`. Pass `api_key` for any other gateway that requires auth.

## Capability Matrix

The canonical matrix now lives in runtime metadata:

- `provider.portable_support`
- `provider.native_support`
- `provider.tier`
- `default_model_catalog` is a source-backed Beta snapshot with per-entry review dates (latest refresh on 2027-01-01). It tracks OpenAI/Azure GPT-5.6, GPT Image and Realtime as distinct API IDs; Claude 5 and 4.x versions separately; Gemini/Vertex 3.7 Flash, GA Gemini Omni 1.2 Flash, Transcribe, media, and lifecycle replacements; Qwen3.8 Max/Flash plus distinct snapshots and embedding versions; Kimi K3/K2.x; DeepSeek V4; Meta Muse; and hosted routes. Every entry carries reviewed capabilities, lifecycle, sources, and a verification date. Only true provider aliases resolve to a canonical ID—older versions and previews are never silently remapped. When explicitly passed to `GatewayConfig.model_catalog`, the metadata drives fallback ranking and route evidence; it remains guidance rather than live certification.
- Catalog recommendations affect ranking, not capability authorization. Retired or non-language entries fail closed in text routing. Source-backed `ModelPricing` is available from `zhivex_ai.catalog`; it preserves per-million input/output rates, per-minute, per-image and per-request rates, and effective dates, while regional/tiered prices remain application-owned overrides.

To regenerate the markdown tables used above:

```bash
.venv/bin/python scripts/generate_support_matrix.py
```

Notes:

- `provider("model-id")` is shorthand for the portable namespace.
- `provider.native.*` is the only place where provider-specific request shapes belong.
- Meta Model API is Stable and tier-1 only for `create_meta()` with Standard `muse-spark-1.2` portable text, streaming, structured output, callable tools, agent tool loops, and application-supplied retrieval through `PortableRetrievalConfig`. This retrieval capability injects bounded `PortableDocument` text and does not use Meta Files, hosted search, or raw Responses. `meta_hosted_tool()`, `meta_web_search_tool()`, and `meta_tool_search_tool()` remain Beta; forced, disabled, and named tool choice are rejected because the current API accepts only `auto`.
- Some providers support a capability only for specific model IDs even when the adapter exposes the factory.
- `create_gemini().files()` exposes the Gemini Files API. `create_vertex()` does not expose a hosted files client; on Vertex, pass `FilePart(file_uri="gs://...")` or inline media instead.
- `create_anthropic().tokens()` exposes Anthropic message token counting.
- Anthropic defaults to 16000 output tokens on thinking models, and `anthropic_version="2026-10-21"` opts in to the newer API version. See [defaults and content mapping](../providers/tier-1.md#defaults-and-content-mapping) for this and for Gemini media and history handling.
- `anthropic_web_search_tool(...)`, `anthropic_web_fetch_tool(...)`, `anthropic_mcp_server(...)`, and `anthropic_code_execution_tool(...)` build the current hosted-tool payloads for Claude-native runs.
- `create_gemini().tokens()` and `create_vertex().tokens()` expose token counting clients.
- `create_gemini().caches()` exposes Gemini explicit context caching through `cachedContents`; pass the returned cache name with `provider_options={"cached_content": cache.name}` or `provider_options={"cachedContent": cache.name}`.
- `create_gemini().file_search_stores()` exposes Gemini File Search store management.
- `embed_content(...)` and `embed_content_many(...)` accept text plus `TextPart`, `ImagePart`, and `FilePart` values for Gemini Embedding 2 style multimodal embeddings; `embed(...)` and `embed_many(...)` remain text-compatible.
- `create_gemini().images()` covers current Gemini/Nano Banana image models such as `gemini-nano-banana-3`, `gemini-3.1-flash-lite-image`, and `gemini-3-pro-image` through `generateContent`. The default is `gemini-3.1-flash-lite-image` (1K output). Retired `imagen-*` IDs raise `UnsupportedFeatureError`.
- `create_vertex().images()` mirrors Google image routes through Vertex publisher model endpoints.
- `create_gemini().videos()` and `create_vertex().videos()` expose Veo long-running operation creation, polling, and download helpers, including the current `veo-3.1-*` model IDs where available.
- `create_gemini().media()` and `create_vertex().media()` expose Lyria-style native audio/music generation where the Google model route supports it, including `lyria-3-pro-preview` and `lyria-3-clip-preview`.
- `create_gemini().realtime_model("gemini-3.5-live-translate-preview")` exposes Gemini Live Translate with typed `RealtimeSessionConfig(translation_target_language_code="es", translation_echo_target_language=True, input_audio_media_type="audio/pcm;rate=16000", output_audio_media_type="audio/pcm")` setup. Live Translate is audio-only; text input, tools, and instructions fail fast for that model. The catalog tracks `gemini-3.7-flash` as the latest regular-generation reference while retaining exact evidence for `gemini-3.6-flash` and `gemini-3.5-flash-lite`.
- `create_gemini().batches()` exposes Gemini Batch API generation and embedding jobs. Generation batches default to `gemini-3.5-flash-lite`.
- `create_gemini().interactions()` exposes Gemini Interactions and Deep Research polling/streaming helpers as a raw beta client, including GA `gemini-omni-1.2-flash` payloads on the Gemini Developer API. The deprecated `gemini-omni-flash-preview` remains a separate lifecycle record through its announced shutdown window. Deep Research payloads default to background storage; Vertex supports Omni 1.2 through native Interactions and retains the older Preview ID; see the [Vertex guide](../providers/vertex.md).
- `create_openai().file_search_stores()` exposes OpenAI Vector Store / File Search management.
- `create_azure_openai().file_search_stores()` exposes Azure OpenAI Vector Store / File Search management through the versionless `/openai/v1` endpoint and works with either API key or Entra ID authentication.
- `create_vertex()` now exports native grounding helpers such as `vertex_google_search_tool(...)`, `vertex_google_maps_tool(...)`, `vertex_vertex_ai_search_tool(...)`, and `vertex_external_search_tool(...)`.
- `create_vertex().native.language_model(...)` and `create_vertex().native.grounded_language_model(...)` also accept `provider_options={"vertex_ai_search": {...}}` and `provider_options={"external_search": {...}}`, which are normalized into the Vertex tool payloads automatically.
- `create_openai().images()` and `create_openai().uploads()` expose standalone OpenAI Images and Uploads APIs, including GPT Image 2.6 via `model="gpt-image-2.6-sunburst"`.
- `create_openai().containers()` and `create_openai().skills()` expose the raw OpenAI Containers and Skills APIs.
- OpenAI/Azure Sora or video-generation lifecycle clients are intentionally not exposed in this SDK release.
- `create_vertex().realtime_model(...).create_browser_token()` is intentionally unsupported. Vertex realtime sessions use server-side authentication instead of OpenAI/Gemini-style ephemeral browser tokens in this SDK.
- OpenAI and Azure OpenAI browser bootstrap now follows the official `realtime/client_secrets` flow, while Gemini browser tokens still come from `v1alpha/authTokens`.
- Realtime sessions emit `realtime-response-complete` when a model turn finishes and reserve `realtime-end` for actual session shutdown or transport closure.
- `Gemini` and `Vertex` speech generation return PCM audio in the current examples, so the demo writes a `.wav` container around the bytes.
