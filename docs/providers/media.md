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
