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
