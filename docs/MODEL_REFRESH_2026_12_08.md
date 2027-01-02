# December model refresh

See the [0.32.0 release notes](releases/0.32.0.md) for Carbon continuations, Vertex availability and current model migrations. This page records the earlier December 8 and 12 contracts.

## GPT-6.3 Astra

The December 12 update adds [`gpt-6.3-astra`](https://developers.openai.com/api/docs/models/gpt-6.3-astra) on direct OpenAI. Choose the exact ID to opt in. Its catalog entry records a combined 1,050,000-token context, a 922,000-token input ceiling and a 128,000-token output ceiling. It retains the standard GPT-6.2 Astra token rates and long-context threshold. Use `fast` or the default service tier when migrating. Remove Pro mode and Ultrafast settings as described in the [migration guide](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.3-astra).

The default Responses route supports text, streaming, native structured output, tools, images and [audio input](https://developers.openai.com/api/docs/guides/audio-understanding). For inline audio, use `FilePart(data=base64_audio, media_type="audio/wav")`. For raw PCM, include `provider_metadata={"sample_rate": 16000}` with the actual sample rate. Audio output is unavailable. The SDK's explicit Chat Completions route supports text, images, document file IDs and structured output. Use Responses for tools, audio and video.

```python
from zhivex_ai import FilePart, ModelMessage, TextPart, create_openai, generate_text, openai_hosted_tool

async def describe_video(file_id: str) -> str:
    model = create_openai().native.language_model("gpt-6.3-astra")
    result = await generate_text(
        model=model,
        messages=[ModelMessage(role="user", parts=[
            TextPart(text="Describe the first ten seconds."),
            FilePart(file_id=file_id, media_type="video/mp4"),
        ])],
        tools={"video": openai_hosted_tool("video_read", execution="server")},
    )
    return result.text
```

Use an uploaded file ID for [hosted video understanding](https://developers.openai.com/api/docs/guides/tools-video-understanding). For Beta [persistent reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning), use `provider.native.responses().create_background(...)`, include `{"type": "clock"}` in `tools`, set `reasoning.experimental.persistent.deadline` to `"24h"` and omit fixed effort. This option can incur extended usage and requires explicit opt-in.

## December 8 routes

Python adds 14 model and provider combinations from the TypeScript SDK. Each entry in `default_model_catalog` records its host, operation, source and offline contract evidence. The comparison uses [TypeScript SDK 9fc1131](https://github.com/Zhivex/zhivex-ai-sdk/tree/9fc1131/packages/sdk/src/catalog/providers).

| Provider | Model IDs | Operations and route |
| --- | --- | --- |
| Gemini Developer API | `gemini-4-carbon`, `gemini-4-argon`, `gemini-4-hydrogen`, `gemini-4-neon` | Text, streaming, structured objects, function calls, grounding and native Interactions. Neon follows foreground continuations. |
| Gemini Developer API | `gemini-4-live`, `gemini-4-live-translate` | Realtime audio. Live accepts tools. Live Translate requires a target language and supports audio translation. |
| Vertex | `gemini-4-argon`, `gemini-4-hydrogen`, `gemini-4-neon` | Gemini language operations on the global, US and EU endpoints. Neon long generation uses `v1beta1`. |
| OpenAI | `gpt-6.2-astra`, `gpt-6.2-sol` | Responses handles text, streaming, native objects, tools and hosted web search. Explicit Chat Completions accepts text, vision, file IDs and native objects. Tool calls require Responses. |
| OpenRouter (Experimental) | `openai/gpt-6.2-sol` | Native Chat Completions with text, streaming, images and function calls. Structured objects use prompted mode. |
| Qwen | `qwen4-max`, `qwen4-max-preview` | Text, streaming, images, video and function calls. Native JSON schemas use Chat Completions. Hosted tools use Responses, with prompted mode available for structured output. The retired preview has a historical Token Plan route. |

## Choosing an operation

Use the top-level provider factory for portable generation. Select the native model when specifying an API mode.

```python
from zhivex_ai import ReasoningConfig, create_gemini, create_openai, create_qwen, generate_text

async def compare():
    neon = create_gemini()("gemini-4-neon")
    gemini = await generate_text(model=neon, prompt="Summarize the lunar cycle.",
                                 reasoning=ReasoningConfig(effort="high"))

    sol = create_openai().native.language_model("gpt-6.2-sol")
    openai = await generate_text(model=sol, prompt="Name two lunar phases.",
                                 provider_options={"api_mode": "chat"})

    qwen = create_qwen()("qwen4-max")
    answer = await generate_text(model=qwen, prompt="Explain a lunar eclipse.")
    return gemini.text, openai.text, answer.text
```

For OpenRouter, select `create_openrouter().native.language_model("openai/gpt-6.2-sol")` from `zhivex_ai.experimental`. For Vertex, set `location="global"`, `"us"` or `"eu"`. Gemini Live uses `create_gemini().realtime_model("gemini-4-live")`. The public realtime session supports sending audio. The image input described by the upstream Live model has no Python session method in this release.

## Tool calls, history and citations

- GPT-6.2 and Qwen4 Responses streams use the first terminal response to finalize calls. The SDK rejects incomplete calls before local execution. Applications should still use idempotency keys for side effects across separate requests.
- For Qwen4, a turn sent with `store=False` keeps its messages in local history. Reuse the returned messages on the next turn, even when switching to `store=True`.
- For Neon grounding on Gemini and Vertex, `support.source_indices` indexes the returned `sources` list across continuations. The normalized offsets refer to UTF-8 bytes in the combined visible text. Slice `result.text.encode("utf-8")[support.start_index:support.end_index]` when both indices are present. The original [Gemini segment offsets](https://ai.google.dev/api/generate-content) remain in `support.provider_metadata`.

## Limits, pricing and lifecycle

- **Gemini 4.** Carbon and Hydrogen have a documented foreground maximum of 65,536 output tokens. Neon shares a 1,048,576-token context between input and output. Each segment can generate up to 65,536 tokens. The SDK aggregates segments before reporting completion. Argon on the direct Gemini API was deprecated December 1. Its provider ID is scheduled to route to Carbon on December 15. The catalog records Carbon as the replacement and preserves both IDs. The Vertex entry has its own lifecycle. [Neon model](https://aistudio.google.com/docs/models/gemini-4-neon) · [Gemini deprecations](https://aistudio.google.com/docs/deprecations#gemini-4-models)
- **GPT-6.2.** Direct Astra and Sol have a combined context of 1,050,000 tokens, up to 922,000 input and 128,000 output. Their supported reasoning efforts are `low`, `medium`, `high`, `xhigh` and `max`. Both reject sampling and logprob overrides. The catalog records standard and long-context prices for both models and the OpenRouter Sol route. Other service tiers may have different rates. [OpenAI pricing](https://developers.openai.com/api/docs/pricing) · [OpenRouter Sol endpoint](https://openrouter.ai/api/v1/models/openai/gpt-6.2-sol/endpoints)
- **Qwen4-Max.** The 262,144-token maximum includes reasoning and final output. Turning thinking off lowers the output maximum to 131,072. The preview had a 393,216-token combined output limit on Token Plan and retired November 25. Its catalog replacement is `qwen4-max`. [Qwen model lifecycle](https://docs.qwencloud.com/developer-guides/getting-started/latest-model) · [Qwen Chat reference](https://docs.qwencloud.com/api-reference/chat/openai-chat)

`ModelCatalogEntry.context_window_tokens` describes a combined context window. `max_input_tokens` and `max_output_tokens` record documented ceilings. Each field defaults to `None` when the source does not establish a limit. `ModelPricing.cache_write_per_1m_tokens` records the standard cache-write rate when available. Vertex rates depend on location, and Qwen has no single sourced rate for these IDs. Supply deployment-specific prices in an application-owned catalog when using cost-based routing.

Tests use recorded protocol shapes and simulated transports. They verify request routing, supported inputs, streaming, normalized results and local rejection of unsupported combinations. Paid account availability and live model execution require provider credentials.
