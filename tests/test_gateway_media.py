"""Offline contracts for Azure OpenAI, Ollama and OpenRouter media."""

import json
import struct

import pytest

from tests.media_fakes import FakeHTTP, b64, reply
from zhivex_ai import (
    AudioInput, ParseError, PortableSpeechConfig, ProviderHTTPError, UnsupportedFeatureError, ValidationError,
    create_azure_openai, generate_speech, transcribe_audio,
)
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.experimental import create_ollama, create_openrouter
from zhivex_ai.providers._media import pcm_to_wav
from zhivex_ai.types import TextPart

ROUTER = "https://openrouter.ai/api/v1"
OLLAMA = "http://localhost:11434/v1"
PNG = b"\x89PNG" + bytes(30)
WAV = pcm_to_wav(b"\x01\x00\x02\x00")
AUDIO = AudioInput(WAV, "audio/wav")
IMAGES = {"data": [{"b64_json": b64(PNG), "media_type": "image/png"}]}


def router(*responses):
    http = FakeHTTP(*responses)
    return create_openrouter(api_key="secret", fetch=http).native, http


def ollama(*responses):
    http = FakeHTTP(*responses)
    return create_ollama(fetch=http).native, http


def sse(*chunks, done=True):
    events = [": OPENROUTER PROCESSING\n\n", *(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)]
    return reply(("".join(events) + ("data: [DONE]\n\n" if done else "")).encode(),
                 headers={"content-type": "text/event-stream"})


def delta(audio=None, content=None, reason=None):
    part = {"content": content, **({"audio": {"data": audio}} if audio else {})}
    return {"id": "g1", "choices": [{"delta": part, "finish_reason": reason}]}


def test_catalog():
    assert default_model_catalog.find("azure-openai", "gpt-image-2.6-sunburst").retirement_date == "2027-11-04"
    assert default_model_catalog.find("azure-openai", "gpt-image-2.6-flare").support_evidence == "offline-contract"
    assert default_model_catalog.find("openrouter", "google/lyria-4").api_surface == "media"
    assert default_model_catalog.find("ollama", "phonon").api_surface == "speech"


async def test_azure_images():
    http = FakeHTTP(IMAGES, IMAGES, IMAGES)
    endpoint = "https://res.openai.azure.com"
    images = create_azure_openai(api_key="key", endpoint=endpoint, fetch=http).images()
    result = await images.generate(prompt="p", model="deploy", size="1024x1024")
    assert http.last["url"] == f"{endpoint}/openai/v1/images/generations?api-version=preview"
    assert http.last["headers"]["api-key"] == "key"
    assert http.last["json"] == {"prompt": "p", "model": "deploy", "size": "1024x1024"}
    assert result.images[0].provider == "azure-openai"
    await images.edit(prompt="p", image=PNG, extra_body={"model": "deploy"})
    assert http.last["url"] == f"{endpoint}/openai/v1/images/edits?api-version=preview"
    assert http.last["body"]["files"][0][0] == "image[]"
    with pytest.raises(ValidationError, match="deployment"):
        await images.generate(prompt="p")
    with pytest.raises(UnsupportedFeatureError):
        await images.generate(prompt="p", model="deploy", extra_body={"stream": True})
    with pytest.raises(UnsupportedFeatureError):
        await images.variation(image=PNG)
    entra = create_azure_openai(entra_token="tok", endpoint=endpoint, fetch=http).images()
    await entra.generate(prompt="p", model="deploy")
    assert http.last["headers"]["authorization"] == "Bearer tok"


async def test_ollama_speech():
    streamed = bytearray(WAV)
    struct.pack_into("<I", streamed, 4, 0xFFFFFFFF)
    struct.pack_into("<I", streamed, 40, 0xFFFFFFFF)
    native, http = ollama(reply(bytes(streamed), headers={"Content-Type": "audio/wav"}), reply(b"\x00\x01"),
                          reply(b""), reply({"error": {"message": "x"}}, headers={"content-type": "application/json"}))
    model = native.speech_model("phonon")
    result = await generate_speech(model=model, input="Hello", voice="Zoey")
    assert http.last["url"] == f"{OLLAMA}/audio/speech"
    assert http.last["json"] == {"model": "phonon", "input": "Hello", "voice": "Zoey"}
    assert http.last["headers"]["authorization"] == "Bearer ollama"
    assert (result.audio, result.media_type) == (WAV, "audio/wav")
    result = await generate_speech(model=model, input="Hello", config=PortableSpeechConfig(audio_format="pcm"))
    assert http.last["json"]["response_format"] == "pcm" and result.media_type == "audio/pcm"
    with pytest.raises(ParseError):
        await model.generate_speech(input="Hello")
    with pytest.raises(ProviderHTTPError):
        await model.generate_speech(input="Hello")
    with pytest.raises(UnsupportedFeatureError):
        await model.generate_speech(input="Hello", provider_options={"stream_format": "sse"})


async def test_ollama_transcription():
    native, http = ollama({"text": "Hola."}, reply(b"Hola."), {"error": {"message": "x"}}, {})
    model = native.transcription_model("gemma4:e2b")
    result = await transcribe_audio(model=model, audio=AUDIO, language="es", provider_options={"temperature": 0.5})
    assert result.text == "Hola." and http.last["url"] == f"{OLLAMA}/audio/transcriptions"
    assert http.last["body"] == {"data": {"temperature": "0.5", "language": "es", "model": "gemma4:e2b"},
                                 "files": {"file": ("audio.wav", WAV, "audio/wav")}}
    assert (await model.transcribe(audio=AUDIO, provider_options={"response_format": "text"})).text == "Hola."
    with pytest.raises(ProviderHTTPError):
        await model.transcribe(audio=AUDIO)
    with pytest.raises(ParseError):
        await model.transcribe(audio=AUDIO)
    with pytest.raises(UnsupportedFeatureError):
        await model.transcribe(audio=AUDIO, provider_options={"stream": True})


async def test_openrouter_images():
    native, http = router(IMAGES, IMAGES)
    images = native.images()
    result = await images.generate(prompt="p", model="google/gemini-nano-banana-3", background="transparent",
                                   extra_body={"aspect_ratio": "16:9"})
    assert http.last["url"] == f"{ROUTER}/images" and http.last["headers"]["authorization"] == "Bearer secret"
    assert http.last["json"] == {"aspect_ratio": "16:9", "background": "transparent",
                                 "model": "google/gemini-nano-banana-3", "prompt": "p"}
    assert result.images[0].media_type == "image/png"
    await images.edit(prompt="p", image=[PNG, "https://x.test/a.png"], model="m/i")
    assert http.last["url"] == f"{ROUTER}/images"
    assert http.last["json"]["input_references"] == [
        {"type": "image_url", "image_url": {"url": url}}
        for url in (f"data:image/png;base64,{b64(PNG)}", "https://x.test/a.png")]
    with pytest.raises(UnsupportedFeatureError):
        await images.generate(prompt="p", model="m/i", moderation="low")


async def test_openrouter_videos():
    urls = [f"{ROUTER}/videos/j1/content?index={index}" for index in (0, 1)]
    http_videos, http = router({"id": "j1", "status": "pending"},
                               {"id": "j1", "status": "completed", "unsigned_urls": [*urls, "https://evil.test/x"]},
                               reply(b"mp4"), {"id": "j2", "status": "pending"})
    videos = http_videos.videos()
    job = await videos.generate(prompt="p", model="google/veo-3.1", config={"duration": 8})
    assert http.last["url"] == f"{ROUTER}/videos" and http.last["json"] == {
        "duration": 8, "model": "google/veo-3.1", "prompt": "p"}
    job = await videos.wait_operation(job.name, poll_interval_ms=1)
    assert [media.url for media in job.raw_response["generated_media"]] == urls
    assert await videos.download(urls[1]) == b"mp4" and http.last["url"] == urls[1]
    references = [{"type": "video_url", "video_url": {"url": "https://x.test/v.mp4"}}]
    await videos.generate(prompt="", model="m/upscale", config={"input_references": references})
    assert http.last["json"] == {"input_references": references, "model": "m/upscale"}


async def test_openrouter_speech():
    json_headers = {"content-type": "application/json"}
    native, http = router(
        reply(b"\x00\x01"),
        reply({"url": f"{ROUTER}/audio/speech/media/x", "media_type": "audio/mpeg"}, headers=json_headers),
        reply(b"mp3"),
        reply({"audio": b64(b"wav"), "media_type": "audio/wav", "words": []}, headers=json_headers),
        reply({"error": {"message": "x"}}, headers=json_headers))
    model = native.speech_model("google/gemini-3.8-flash-tts")
    result = await generate_speech(model=model, input="Hi", voice="Kore")
    assert http.last["url"] == f"{ROUTER}/audio/speech" and result.media_type == "audio/pcm"
    result = await generate_speech(model=model, input="Hi", config=PortableSpeechConfig(audio_format="mp3"),
                                   provider_options={"output_delivery": "url"})
    assert http.calls[1]["json"]["response_format"] == "mp3"
    assert (result.audio, result.media_type) == (b"mp3", "audio/mpeg") and http.last["headers"] == {}
    result = await model.generate_speech(input="Hi", provider_options={"timestamp_granularities": ["word"]})
    assert result.audio == b"wav" and result.raw_response["words"] == []
    with pytest.raises(ProviderHTTPError):
        await model.generate_speech(input="Hi")
    with pytest.raises(UnsupportedFeatureError):
        await model.generate_speech(input="Hi", provider_options={"separate_tracks": True})
    with pytest.raises(ValidationError):
        await model.generate_speech(input="Hi", provider_options={"audio": {"format": "wav"}})
    for chat in ("openai/gpt-audio", "google/lyria-4", "~openai/gpt-audio"):
        assert type(native.speech_model(chat)) is not type(model)


async def test_openrouter_transcription():
    native, http = router({"text": "Hola"}, {"text": "Hi"})
    model = native.transcription_model("openai/gpt-transcribe")
    assert (await transcribe_audio(model=model, audio=AUDIO, prompt="names", language="es")).text == "Hola"
    assert http.last["url"] == f"{ROUTER}/audio/transcriptions"
    assert http.last["json"] == {"prompt": "names", "language": "es", "model": "openai/gpt-transcribe",
                                 "input_audio": {"data": b64(WAV), "format": "wav"}}
    await model.transcribe(audio=AudioInput(b"x", "application/octet-stream"), provider_options={"format": "mp3"})
    assert http.last["json"]["input_audio"]["format"] == "mp3"
    with pytest.raises(UnsupportedFeatureError):
        native.transcription_model("openai/gpt-6.2-sol")


async def test_openrouter_music():
    native, http = router(
        sse(delta(b64(b"I"), "la"), delta(b64(b"D3").rstrip("="), reason="stop"), {"usage": {"cost": 1}}),
        sse(delta(b64(WAV), reason="stop"), done=False),
        sse(delta(b64(b"x")), done=False), sse(), sse(delta(reason="error")), sse({"error": {"message": "x"}}),
        reply({"error": {"message": "x"}}, headers={"content-type": "application/json"}))
    media = native.media()
    result = await media.generate_music(prompt="Jazz")
    assert http.last["url"] == f"{ROUTER}/chat/completions"
    assert http.last["json"] == {"model": "google/lyria-4", "stream": True, "modalities": ["audio", "text"],
                                 "messages": [{"role": "user", "content": "Jazz"}]}
    assert (result.media[0].data, result.media[0].media_type, result.text) == (b"ID3", "audio/mpeg", "la")
    assert result.raw_response == {"id": "g1", "usage": {"cost": 1}}
    assert (await media.generate_music(prompt="p")).media[0].media_type == "audio/wav"
    for error in (ParseError, ParseError, ProviderHTTPError, ProviderHTTPError, ProviderHTTPError):
        with pytest.raises(error):
            await media.generate_music(prompt="p")
    with pytest.raises(UnsupportedFeatureError):
        await media.generate_music(prompt="p", parts=[TextPart(text="x")])
