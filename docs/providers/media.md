# Media clients

This guide covers the media routes added for current provider models. They were verified offline against the providers' published contracts. No live certification covers them yet.

`generate_speech`, `transcribe_audio`, `images()` and `videos()` keep their existing contracts. New provider-native clients live in the focused Beta namespace `zhivex_ai.experimental.media`.

## OpenAI speech over Realtime

OpenAI shuts down `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` on 2027-01-06. Its recommended replacement, `gpt-realtime-2.1-mini`, runs only on the Realtime API. Install `zhivex-ai-sdk[realtime]` and change the model ID:

```python
from zhivex_ai import PortableSpeechConfig, create_openai, generate_speech

openai = create_openai()
result = await generate_speech(
    model=openai.speech_model("gpt-realtime-2.1-mini"),
    input="Your order has shipped.",
    config=PortableSpeechConfig(voice="marin", audio_format="wav"),
)
```

Each call opens a short-lived WebSocket, asks the model to read the text as written and closes the connection. `timeout_ms` bounds the whole attempt (300 seconds by default). Incomplete, failed or empty responses raise an error.

| | `/audio/speech` | Realtime speech |
|---|---|---|
| Default output | MP3 | 24 kHz mono WAV (`audio/wav`) |
| Other formats | opus, aac, flac, wav, pcm | `pcm`, `pcmu`, `pcma` |
| Default voice | `alloy` | The model's default |
| Voices | 13 | `fable`, `nova` and `onyx` are unavailable |
| `speed` | 0.25–4 | 0.25–1.5 |

OpenAI warns that the model can change the wording. `result.raw_response["transcript"]` holds the model's transcript, and `usage` is in the same dictionary. Check the recording when exact wording matters.

`provider.native.speech_model(...)` accepts `response_format`, `instructions` (delivery guidance appended to the read-aloud instruction), `speed`, `voice`, `reasoning`, `max_output_tokens` and `safety_identifier`. A voice ID starting with `voice_` is sent as a custom voice. Other options and formats fail before connecting.

Legacy IDs still go to `/audio/speech`. The SDK does not substitute another model.

## OpenAI transcription

`gpt-transcribe` replaces `whisper-1` and the `gpt-4o-*-transcribe` models, which shut down on 2027-02-26. The portable `language` argument is sent as `languages[]`. Native `provider_options` accept `languages`, `keywords` and `include` lists. Detected languages are in `raw_response["languages"]`.

## GPT-Live through `realtime_model()` (Beta)

`realtime_model("gpt-live-1.2")` connects to `/live/sessions` and returns an `OpenAILiveRealtimeSession` for full-duplex audio:

- `send_audio` takes frames in the session format. Keep sending audio, including silence.
- Events cover audio output, non-final transcripts, errors and closure. GPT-Live has no per-turn completion event.
- `append_context` and `update(instructions=...)` add context of up to 500 bytes. `send_text`, tools, tool results, turn detection and browser tokens raise `UnsupportedFeatureError`.
- `provider_options` accepts `input`, `store`, `speech_eagerness`, `safety_identifier` and `close_timeout_ms`.
- `aclose()` waits up to five seconds for `session.closed`. `final_event` holds the final usage, or `None` when closure was not confirmed.

`stream_live_agent()` rejects these models. Use [native GPT-Live](../agents/gpt-live.md) for delegation, Responses backends and WebRTC, which is also the only transport for GPT-Live 1.2 video.

## OpenAI custom voices (Beta)

```python
from zhivex_ai.experimental.media import openai_voices

voice = await openai_voices(openai).create_from_prompt(name="Support", prompt="A calm adult voice.")
```

Prompt-generated voices work only with GPT-Live. `create_from_sample` needs a consent from `create_consent` and an eligible account. The client also deletes voices and lists, reads, renames and deletes consents.

## OpenAI image markup

Pass a transparent PNG as `extra_body={"markup": png_bytes}` to `images().edit(...)` on GPT-Image 2.5 and 2.6. It cannot be combined with `mask`.

Sources: [text to speech](https://developers.openai.com/api/docs/guides/text-to-speech), [deprecations](https://developers.openai.com/api/docs/deprecations), [file transcription](https://developers.openai.com/api/docs/guides/speech-to-text), [custom voices](https://developers.openai.com/api/docs/guides/custom-voices), [GPT-Live sessions](https://developers.openai.com/api/docs/guides/live-conversations), [image generation](https://developers.openai.com/api/docs/guides/image-generation).

## Qwen media (Beta)

Qwen retires `qwen3-asr-flash` and `qwen3-tts-flash` on 2027-03-01. Their replacements use other DashScope APIs, which the SDK selects from the `qwen-audio-3*` and `qwen-audio-4*` IDs. Older IDs keep their previous routes.

```python
from zhivex_ai import create_qwen, generate_speech, transcribe_audio
from zhivex_ai.experimental.media import qwen_tasks

qwen = create_qwen(region="intl", workspace_id="llm-example").native
speech = await generate_speech(model=qwen.speech_model("qwen-audio-4-tts"), input="Your order has shipped.")
transcript = await transcribe_audio(model=qwen.transcription_model("qwen-audio-4-asr"), audio=audio, language="en")
image = await qwen.images().generate(prompt="A paper map", size="1024x1024")
job = await qwen.videos().generate(prompt="A paper boat", model="happywan", config={"duration": 5})
```

Alibaba documents these APIs on workspace endpoints. Pass `workspace_id` or set `DASHSCOPE_WORKSPACE_ID` to use one. Without it, requests go to the configured host, except Qwen Audio Live, which requires a workspace endpoint or `realtime_url`. Model availability varies by region. Result files are downloaded without credentials and only from Alibaba Cloud storage or the configured gateway host.

### Speech

`provider_options` are sent as `input` fields such as `format`, `sample_rate`, `rate`, `instruction` and `language_hints`. Output defaults to WAV. Each cataloged TTS model has a default voice, and newer IDs require `voice`. For `qwen-audio-3.1-tts-next`, `input` describes the audio to generate and no voice is accepted. The legacy `language_type` option does not apply.

### Transcription

| Model | Route |
|---|---|
| `qwen-audio-4-asr`, `*-asr-flash` | Synchronous, from bytes or an HTTP(S) URL in `audio.data` |
| `*-asr-flash-filetrans` | Asynchronous task for a public URL. `timeout_ms` bounds polling |
| `*-streaming`, `*-message` | WebSocket, through `transcription_model()` or `realtime_model()` |
| `qwen-audio-3.1-understanding` | Answers `prompt` about the recording; `provider_options["instruction"]` sets a persona |

For recognition models, `prompt` becomes context, `language` becomes `language_hints`, and other `provider_options` are sent as `parameters`. `qwen_tasks(qwen).submit_transcription()` returns a task to poll later with `wait()` and read with `transcript()`.

Streaming recognition reads the sample rate from WAV headers and otherwise assumes 16 kHz. In a `realtime_model()` session, `instructions` is the context. Call `finish()` or send a final frame, then read events until the session ends. Custom connections need a `send_bytes()` method.

### Realtime and Live

Both take 16 kHz mono PCM16 and return 24 kHz audio. `provider_options` are merged into the session settings. `send_native()` and `native_event_stream()` expose provider events.

- `qwen-audio-3.*-realtime-*` sessions emit tool calls after the response ends and request the next response once every result is sent. Set `provider_options={"turn_detection": None}` for push-to-talk, where a final frame commits the audio. `create_response()` and `cancel_response()` control turns.
- `qwen-audio-4-live` disables delegation by default and `qwen-audio-3.1-live` uses client delegation. Override this with `provider_options["delegation"]`. Delegation events arrive on `native_event_stream()`; answer them with `append_context()`. `stream_live_agent()` rejects Live and streaming recognition models.

### Images and video

`images()` defaults to `qwen-image-3.5`. `edit()` accepts bytes, data URLs and HTTP(S) URLs. `extra_body` is sent as `parameters`, `size` accepts `1024x1024`, and `background="transparent"` sets `force_rgba` on 3.5. `quality`, `mask`, `moderation`, `user` and variations raise `UnsupportedFeatureError`. Use `qwen_tasks(qwen).submit_image()` for asynchronous generation.

For `videos()`, `config` is sent as `parameters` and `extra_body` as `input` fields such as `media`. The result URL is in `raw_response["generated_media"]`.

Sources: [TTS](https://docs.qwencloud.com/api-reference/speech-synthesis/qwen-audio-tts/http-api), [ASR](https://docs.qwencloud.com/api-reference/speech-recognition/qwen-audio-asr/http-api), [streaming ASR](https://docs.qwencloud.com/api-reference/speech-recognition/qwen-audio-asr-streaming/websocket-api), [realtime](https://docs.qwencloud.com/api-reference/qwen-audio-realtime/websocket-access), [Live](https://docs.qwencloud.com/api-reference/qwen-audio-live/client-events), [Qwen-Image](https://docs.qwencloud.com/api-reference/image-generation/qwen-text-to-image), [HappyWan](https://docs.qwencloud.com/api-reference/video-generation/happywan-video/create-task).

## Meta media (Beta)

```python
from zhivex_ai import create_meta, transcribe_audio
from zhivex_ai.experimental.media import meta_segmentation

meta = create_meta().native
image = await meta.images().generate(prompt="A paper map", output_format="png")
job = await meta.videos().generate(prompt="A paper boat", model="muse-video-2.0", config={"duration": 5})
job = await meta.videos().wait_operation(job.name)
clip = await meta.videos().download(job.name)
transcript = await transcribe_audio(model=meta.transcription_model("muse-voice-transcribe-1.0"), audio=audio)
found = await meta_segmentation(meta).segment("bus", image=photo, include_confidence=True)
```

### Images, video and segmentation

`images()` defaults to `muse-image-2.0`. `edit()` accepts bytes, data URLs and HTTP(S) URLs. Pass `n`, `reasoning_strength` and other fields in `extra_body`. Meta ignores `quality` and `background`, so the client rejects them, along with masks and variations.

For `videos()`, `config` and `extra_body` are request fields such as `duration`, `ratio` and `reference_images`. `download()` takes a job ID or the content URL in `raw_response["generated_media"]`.

`segment()` takes one of `image`, `video` or `video_file_id` and returns boxes in source pixels. Masks stay encoded; decode the original `text` with Meta's `meta-sam-parser`.

### Transcription

`muse-voice-transcribe-1.0` accepts mono 16 or 24 kHz WAV and Ogg Opus. `language` becomes `languageBias`. Use `provider_options["keywords"]` in place of `prompt`.

The same ID on `realtime_model()` streams PCM16. Pace audio at about real time. Call `finish()` or send a final frame, then read until the session ends. Partial transcripts replace each other by default. With `provider_options["mode"]` set to `ENDPOINTING` or `DIARIZATION`, each turn ends with one final transcript. Custom connections need a `send_bytes()` method.

### Realtime voice

`muse-realtime-voice-1.0` uses 24 kHz mono PCM16. Keep sending audio, including silence. `provider_options` are merged into the session. Tools run on a backend model, so set `provider_options={"delegation": {"type": "RESPONSES", "responses": {"model": "muse-ember-1.1"}}}`. Results are sent in call order. For client delegation, read events from `native_event_stream()` and answer with `send_delegation_result()`. `send_text()` adds a developer instruction and asks for a reply. `stream_live_agent()` rejects both Meta realtime models.

Sources: [Muse Image](https://dev.meta.ai/docs/muse-image), [Muse Video](https://dev.meta.ai/docs/muse-video), [speech to text](https://dev.meta.ai/docs/speech-to-text), [realtime voice](https://dev.meta.ai/docs/muse-realtime-voice), [segmentation](https://dev.meta.ai/docs/sam/reading-segmentation).

## DeepSeek Responses and tools (Beta)

```python
from zhivex_ai import create_deepseek, generate_object
from zhivex_ai.experimental.media import deepseek_tools

deepseek = create_deepseek(api_mode="responses")
result = await generate_object(model=deepseek("deepseek-flash"), schema=Forecast, prompt="Forecast for today")

tools = deepseek_tools(deepseek)
hits = await tools.search("DeepSeek release notes", count=5)
page = await tools.fetch("https://api-docs.deepseek.com/")
document = await tools.ocr(pdf_bytes, filename="report.pdf")
speech = await tools.generate_speech("Your order has shipped.", voice="tide")
```

### Responses

Chat Completions remains the default. With `api_mode="responses"`, `generate_object` sends a native JSON Schema and `deepseek-v4-pro` accepts `hosted_tool(type="web_search")`. Reasoning and sampling follow the same rules as Chat Completions, and reasoning text carries over between turns on either route. `web_search_call` items are replayed on the Responses route. `FilePart(file_id=...)` is sent as `input_file`; inline image files are sent as `input_image`, because `input_file` only accepts a `file_id`.

The API is stateless. Options DeepSeek would ignore, such as `previous_response_id` and `store=True`, raise `UnsupportedFeatureError`, as do strict tools, prefix completion and Chat-only options. `provider.responses().create()` sends a raw body; the other methods of that client are unsupported.

### Standalone tools

These APIs take no model ID, so they live on `deepseek_tools()`.

- `search()` runs text search. Pass `type="text_to_image"` or an `image` for image search.
- `fetch()` returns a page title and Markdown content.
- `ocr()` reads PDF, Word, PowerPoint and image files. Failures reported inside a successful response raise `ProviderHTTPError`.
- `transcribe()` accepts up to 120 seconds of 16-bit WAV or Ogg Opus and detects the language.
- `generate_speech()` returns WAV or 24 kHz PCM. `stream_speech()` synthesizes text chunks over WebSocket and needs the `realtime` extra, or a custom connection with `recv()`.

Sources: [Responses](https://api-docs.deepseek.com/guides/responses_api), [Search](https://api-docs.deepseek.com/guides/search), [Fetch](https://api-docs.deepseek.com/guides/fetch), [OCR](https://api-docs.deepseek.com/guides/ocr), [ASR](https://api-docs.deepseek.com/guides/asr), [TTS](https://api-docs.deepseek.com/guides/tts).

## Gemini and Vertex media (Beta)

### Live video frames

Sessions from Gemini and Vertex `realtime_model(...).connect()` are `GeminiLiveSession` instances. Send camera or screen frames with `send_image()`, at most one per second:

```python
session = await gemini.realtime_model("gemini-live-1").connect()
try:
    await session.send_image(jpeg_bytes)  # bytes, base64 text or a data URL
    await session.send_text("What do you see?")
finally:
    await session.aclose()
```

Bidi sessions accept JPEG and PNG. `gemini-live-duplex-1` accepts JPEG only and now reports `vision=True`; Google bills Duplex video at a higher rate. Transcription and translation models reject frames.

### Omni video

`videos().generate()` sends `gemini-omni-*` models to the Interactions API. Other IDs keep the Veo route.

```python
videos = gemini.native.videos()
job = await videos.generate(prompt="A paper boat on a river", model="gemini-omni-1.2-flash",
                            config={"aspect_ratio": "16:9", "duration": 5, "delivery": "uri"})
clip = await videos.download(job.raw_response["generated_media"][0].url)
```

- `config` accepts `aspect_ratio`, `resolution`, `duration` (seconds or `"5s"`), `delivery`, `gcs_uri` and `task`. The Veo names `aspectRatio`, `durationSeconds` and `storageUri` also work.
- `extra_body` holds Interactions fields such as `previous_interaction_id`, `store` and `background`. Put reference media in `extra_body["input"]` as `ImagePart`, `FilePart` or raw content objects.
- Requests are synchronous by default. With `background=True`, call `wait_operation(job.name)`.
- Inline results are in `b64_data`. Google recommends `delivery="uri"` above 4 MB. Gemini file results appear as `files/<id>`, and `download()` waits until the file is ready. `download(job.name)` works only for stored interactions.
- On Vertex, use `location="global"` and pass `gcs_uri` for Cloud Storage output. Express Mode is unsupported.

### Lyria editing

`generate_music()` keeps using generateContent. Pass `provider_options={"api_mode": "interactions"}` to start a stored interaction, then edit it:

```python
media = gemini.native.media()
first = await media.generate_music(prompt="Slow jazz trio", model="lyria-4",
                                   provider_options={"api_mode": "interactions"})
second = await media.generate_music(
    prompt="Add brushed drums", model="lyria-4",
    provider_options={"previous_interaction_id": first.media[0].metadata["interaction_id"]},
)
```

`previous_interaction_id` and `response_format` (for example `{"type": "audio", "mime_type": "audio/wav"}`) also select this route. On `lyria-4`, `parts` takes one instrumental clip as a `FilePart`; earlier Lyria models take images and a single turn. Google retains stored interactions for 55 days. The `create_gemini(store=...)` default applies only to the generateContent route; pass `provider_options["store"]` to set it on Interactions. This route is available on the Gemini Developer API only.

### Later model IDs

New IDs in a known family use the contract of its latest profiled model, while requests keep the ID you pass:

| Family | Contract |
|---|---|
| `gemini-live-N` | `gemini-live-1` |
| `gemini-N-live` | `gemini-4-live` |
| `gemini-N-live-translate`, `gemini-live-translate-N` | `gemini-4-live-translate` |
| `gemini-live-duplex-N` | `gemini-live-duplex-1` |
| `gemini-transcribe-N`, `gemini-transcribe-live-N` | `gemini-transcribe-1`, `gemini-transcribe-live-1` |
| `gemini-N-*-tts` from 3.8, `gemini-tts-N` | Gemini 3.8 TTS voices |
| `lyria-N` from 4 | `lyria-4` |
| `gemini-nano-banana-N` from 3 | `gemini-nano-banana-3` |
| `gemini-embedding-N` from 2 | `gemini-embedding-2` |

Vertex applies only the last two rows. As with profiled IDs, a live-only ID raises `UnsupportedFeatureError` on text routes.

Sources: [Live capabilities](https://aistudio.google.com/docs/live-api/capabilities), [Live Interactions](https://aistudio.google.com/docs/live-api/live-interactions), [Omni](https://aistudio.google.com/docs/omni), [Omni on Vertex](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/video/generate-videos-from-text), [music](https://aistudio.google.com/docs/music-generation).

## Azure OpenAI images (Beta)

```python
azure = create_azure_openai()
result = await azure.images().generate(prompt="A paper map", model="my-image-deployment", size="1024x1024")
```

`model` is required and names the deployment. `generate()` and `edit()` call `/openai/v1/images/*?api-version=preview`, the route Microsoft documents for these operations. API key and Entra ID authentication both work. Pass `n` and other fields in `extra_body`. Variations and streaming are unsupported. The catalog adds `gpt-image-2.6-sunburst`.

Source: [Azure image generation](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/dall-e).

## OpenRouter media (Experimental)

```python
from zhivex_ai import generate_speech, transcribe_audio
from zhivex_ai.experimental import create_openrouter

router = create_openrouter().native
image = await router.images().generate(prompt="A paper map", model="google/gemini-nano-banana-3")
job = await router.videos().generate(prompt="A paper boat", model="google/gemini-omni-1.2-flash")
job = await router.videos().wait_operation(job.name, poll_interval_ms=30_000)
clip = await router.videos().download(job.name)
song = await router.media().generate_music(prompt="Slow jazz trio")
speech = await generate_speech(model=router.speech_model("google/gemini-3.8-flash-tts"), input="Hello", voice="Kore")
transcript = await transcribe_audio(model=router.transcription_model("openai/gpt-transcribe"), audio=audio)
```

- `images()` uses `/images` and requires `model`. `edit()` sends images as `input_references`. Put `aspect_ratio`, `resolution`, `n` and `provider` in `extra_body`. OpenAI `moderation` goes in `extra_body["provider"]["options"]["openai"]`.
- `videos()` takes request fields in `config` and `extra_body`. Models that work from media alone accept `prompt=""` with `input_references` or `frame_images`.
- `generate_music()` defaults to `google/lyria-4`, takes text only and returns bytes in `media[0].data`.
- `speech_model()` uses `/audio/speech`, which defaults to PCM. `PortableSpeechConfig.audio_format` sets `response_format`. Signed URL and timestamped responses are decoded for you. `openai/*` and `google/lyria*` models keep the Chat Completions audio route.
- `transcription_model()` sends base64 JSON. Override the inferred format with `provider_options["format"]`.

SSE speech, track separation, asynchronous speech jobs and the realtime alpha are not covered.

Sources: [images](https://openrouter.ai/docs/guides/overview/multimodal/image-generation), [video](https://openrouter.ai/docs/guides/overview/multimodal/video-generation), [TTS](https://openrouter.ai/docs/guides/overview/multimodal/tts), [STT](https://openrouter.ai/docs/guides/overview/multimodal/stt), [music](https://openrouter.ai/docs/cookbook/gaming/2d-game-generator).

## Ollama audio (Experimental)

```python
from zhivex_ai.experimental import create_ollama

ollama = create_ollama().native
speech = await generate_speech(model=ollama.speech_model("phonon"), input="Hello", voice="Zoey")
transcript = await transcribe_audio(model=ollama.transcription_model("gemma4:e2b"), audio=audio)
```

Speech returns 24 kHz mono WAV, or `pcm` through `PortableSpeechConfig.audio_format`. The client fills in the length fields that Ollama leaves open in the WAV header. Transcription accepts WAV; `provider_options["response_format"]` can be `json`, `text` or `verbose_json`.

Sources: [speech](https://docs.ollama.com/api/audio-speech), [transcription](https://docs.ollama.com/api/audio-transcriptions).
