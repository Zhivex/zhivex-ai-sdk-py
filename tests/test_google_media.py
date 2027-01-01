"""Offline contracts for Gemini live frames, Omni video, Lyria editing and media families."""

import pytest

from tests.media_fakes import FakeConnector, FakeHTTP, FakeSocket, b64, reply
from tests.test_gemini_4 import client
from zhivex_ai import (
    AudioInput, ParseError, ProviderHTTPError, RealtimeSessionConfig, UnsupportedFeatureError, ValidationError,
    create_vertex, transcribe_audio,
)
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.experimental.media import GeminiLiveSession
from zhivex_ai.providers._gemini_media_families import media_profile, uses_unified_voice
from zhivex_ai.types import FilePart, ImagePart, RetryOptions

API = "https://generativelanguage.googleapis.com/v1beta"
VERTEX = "https://aiplatform.googleapis.com/v1beta1/projects/project/locations/global"
OMNI = "gemini-omni-1.2-flash"
JPEG = b"\xff\xd8frame"


def interaction(*content, status="completed", id="i1"):
    return {"id": id, "status": status, "steps": [
        {"type": "thought", "content": [{"type": "text", "text": "hidden"}]},
        {"type": "model_output", "content": list(content)},
    ]}


def candidate(*parts):
    return {"candidates": [{"content": {"parts": list(parts)}, "finishReason": "STOP"}]}


async def live(model, host="gemini", config=None):
    ready = {"event_type": "interaction.created"} if "duplex" in model else {"setupComplete": {}}
    socket = FakeSocket(ready)
    provider = client(host, FakeHTTP(), realtime_connection_factory=FakeConnector(socket))
    return await provider.realtime_model(model).connect(config), socket


@pytest.mark.parametrize(("model", "profile"), [
    ("gemini-live-2", "gemini-live-1"), ("gemini-live-1.5-preview", "gemini-live-1"),
    ("gemini-live-2.5-flash-native-audio", "gemini-live-2.5-flash-native-audio"),
    ("gemini-5-live", "gemini-4-live"), ("gemini-4.5-live-translate", "gemini-4-live-translate"),
    ("gemini-live-translate-1", "gemini-4-live-translate"), ("gemini-live-duplex-2", "gemini-live-duplex-1"),
    ("gemini-transcribe-2", "gemini-transcribe-1"), ("gemini-transcribe-live-2", "gemini-transcribe-live-1"),
    ("gemini-nano-banana-4", "gemini-nano-banana-3"), ("gemini-nano-banana-2.1", "gemini-nano-banana-2.1"),
    ("gemini-embedding-3", "gemini-embedding-2"), ("gemini-embedding-001", "gemini-embedding-001"),
    ("lyria-5", "lyria-4"), ("lyria-3.5", "lyria-3.5"), ("gemini-3.8-live", "gemini-3.8-live"), (None, None),
])
def test_media_profile(model, profile):
    assert media_profile(model) == profile


def test_profile_limits():
    assert media_profile("gemini-live-2", "vertex") == "gemini-live-2"
    assert media_profile("gemini-nano-banana-4", "vertex") == "gemini-nano-banana-3"
    assert uses_unified_voice("models/gemini-3.8-flash-tts") and uses_unified_voice("gemini-4-flash-tts")
    assert uses_unified_voice("gemini-tts-1") and not uses_unified_voice("gemini-3.1-flash-tts-preview")


async def test_later_models_keep_their_id():
    http = FakeHTTP(candidate({"text": "hola"}), candidate({"inlineData": {"mimeType": "image/png", "data": "YQ=="}}),
                    {"name": "auth_tokens/1"})
    provider = client("gemini", http)
    with pytest.raises(UnsupportedFeatureError, match="gemini-live-2"):
        provider("gemini-live-2")
    with pytest.raises(UnsupportedFeatureError, match="gemini-live-2"):
        await provider.interactions().create({"model": "gemini-live-2", "input": "x"})
    result = await transcribe_audio(model=provider.transcription_model("gemini-transcribe-2"),
                                    audio=AudioInput(b"a", "audio/wav"), language="es-ES")
    assert result.text == "hola" and "gemini-transcribe-2:" in http.last["url"]
    assert http.last["json"]["generationConfig"]["audioTranscriptionConfig"]["languageCodes"] == ["es-ES"]
    await provider.images().generate(prompt="p", model="gemini-nano-banana-4", background="transparent")
    assert http.last["json"]["generationConfig"]["imageConfig"]["background"] == "TRANSPARENT"
    await provider.realtime_model("gemini-5-live-translate").create_browser_token(
        RealtimeSessionConfig(translation_target_language_code="es"))
    assert http.last["json"]["authToken"]["liveConnectConstraints"]["model"] == "gemini-5-live-translate"

    session, socket = await live("gemini-live-2")
    await session.update(instructions="Be brief")
    await session.aclose()
    assert [event["setup"]["model"] for event in socket.sent[:2]] == ["models/gemini-live-2"] * 2
    assert socket.sent[0]["setup"]["generationConfig"]["responseModalities"] == ["AUDIO"]

    http = FakeHTTP({"embedding": {"values": [1.0]}})
    await client("vertex", http).embedding_model("gemini-embedding-3").embed(["x"])
    assert http.last["url"].endswith("/gemini-embedding-3:embedContent")


@pytest.mark.parametrize(("host", "model"), [("gemini", "gemini-live-1"), ("vertex", "gemini-3.8-live")])
async def test_bidi_frames(host, model):
    session, socket = await live(model, host)
    assert isinstance(session, GeminiLiveSession)
    await session.send_image(JPEG)
    await session.send_image("data:image/png;base64," + b64(JPEG))
    assert socket.sent[1:] == [
        {"realtimeInput": {"video": {"mimeType": kind, "data": b64(JPEG)}}} for kind in ("image/jpeg", "image/png")]
    with pytest.raises(UnsupportedFeatureError):
        await session.send_image(JPEG, media_type="image/webp")
    await session.aclose()
    with pytest.raises(ValidationError):
        await session.send_image(JPEG)


async def test_duplex_frames():
    assert default_model_catalog.find("gemini", "gemini-live-duplex-1").capabilities.vision
    session, socket = await live("gemini-live-duplex-2")
    await session.send_image(JPEG)
    assert socket.sent[0]["model"] == "gemini-live-duplex-2"
    assert socket.sent[1] == {"event_type": "input.video.append", "mime_type": "image/jpeg", "data": b64(JPEG)}
    with pytest.raises(UnsupportedFeatureError):
        await session.send_image(JPEG, media_type="image/png")
    await session.aclose()


async def test_frames_rejected_without_vision():
    session, _ = await live("gemini-transcribe-live-1")
    with pytest.raises(UnsupportedFeatureError, match="video input"):
        await session.send_image(JPEG)
    await session.aclose()


async def test_omni_inline_video():
    done = interaction({"type": "video", "mime_type": "video/mp4", "data": b64(b"mp4")})
    http = FakeHTTP(done, interaction(status="in_progress"), done, done)
    videos = client("gemini", http).videos()
    job = await videos.generate(prompt="Waves", model=OMNI, config={"aspectRatio": "9:16", "duration": 5})
    assert http.last["url"] == f"{API}/interactions" and http.last["headers"]["x-goog-api-key"] == "test"
    assert http.last["json"] == {"model": OMNI, "input": "Waves",
                                 "response_format": {"type": "video", "aspect_ratio": "9:16", "duration": "5s"}}
    assert job.done and job.name == "interactions/i1" and job.error is None
    assert job.raw_response["generated_media"][0].b64_data == b64(b"mp4")

    job = await videos.generate(prompt="Move", model=OMNI, config={"task": "image_to_video"}, extra_body={
        "background": True, "input": [ImagePart(image=b64(JPEG), media_type="image/jpeg")]})
    assert http.last["json"] == {
        "model": OMNI, "background": True, "generation_config": {"video_config": {"task": "image_to_video"}},
        "input": [{"type": "image", "mime_type": "image/jpeg", "data": b64(JPEG)}, {"type": "text", "text": "Move"}]}
    assert not job.done
    assert (await videos.wait_operation(job.name, poll_interval_ms=1)).done
    assert http.last["url"] == f"{API}/interactions/i1"
    assert await videos.download(job.name) == b"mp4"


async def test_omni_file_video():
    uri = f"{API}/files/abc-1:download?alt=media"
    http = FakeHTTP(interaction({"type": "video", "uri": uri}), {"state": "ACTIVE"}, reply(b"mp4"),
                    {"state": "ACTIVE"}, reply(b"", 302, {"Location": "https://cdn.test/v"}), reply(b"cdn"),
                    {"state": "FAILED"}, {"state": "ACTIVE"}, reply(b"", 302, {"location": "http://cdn.test"}))
    videos = client("gemini", http).videos()
    job = await videos.generate(prompt="Waves", model=OMNI, config={"delivery": "uri"})
    media = job.raw_response["generated_media"][0]
    assert media.url == media.file_uri == "files/abc-1"
    assert await videos.download(media.url) == b"mp4"
    assert http.last["url"] == f"{API}/files/abc-1:download?alt=media"
    assert await videos.download(media.url) == b"cdn"
    assert http.last["url"] == "https://cdn.test/v" and http.last["headers"] == {}
    with pytest.raises(ProviderHTTPError):
        await videos.download(media.url)
    with pytest.raises(ParseError):
        await videos.download(media.url)


async def test_omni_errors():
    failed = {"id": "i2", "status": "failed", "errors": [{"code": "prohibited_content"}]}
    http = FakeHTTP(failed, failed, {"status": "in_progress"})
    videos = client("gemini", http).videos()
    job = await videos.generate(prompt="p", model=OMNI)
    assert job.done and job.response is None and job.error == {"code": "prohibited_content"}
    with pytest.raises(ValidationError):
        await videos.download(job.name)
    with pytest.raises(ParseError):
        await videos.generate(prompt="p", model=OMNI)
    for kwargs, error in [
        ({"config": {"sampleCount": 2}}, UnsupportedFeatureError),
        ({"extra_body": {"stream": True}}, UnsupportedFeatureError),
        ({"extra_body": {"input": "x"}}, ValidationError),
        ({"extra_body": {"input": [b"x"]}}, ValidationError),
        ({"extra_body": {"input": [{"type": "audio", "data": "YQ=="}]}}, UnsupportedFeatureError),
    ]:
        with pytest.raises(error):
            await videos.generate(prompt="p", model=OMNI, **kwargs)


async def test_vertex_omni():
    stored = interaction({"type": "video", "uri": "gs://bucket/v.mp4"})
    http = FakeHTTP(stored, stored, reply(b"mp4"), interaction({"type": "video", "data": b64(b"inline")}),
                    interaction(status="failed"))
    videos = client("vertex", http).videos()
    job = await videos.generate(prompt="Waves", model=OMNI, config={"storageUri": "gs://bucket/"},
                                options=RetryOptions(timeout_ms=1000))
    assert http.last["url"] == f"{VERTEX}/interactions" and http.last["timeout_ms"] == 1000
    assert http.last["json"] == {
        "model": OMNI, "input": [{"type": "text", "text": "Waves"}],
        "response_format": [{"type": "video", "gcs_uri": "gs://bucket/", "delivery": "uri"}]}
    assert job.raw_response["generated_media"][0].file_uri == "gs://bucket/v.mp4"
    assert await videos.download(job.name) == b"mp4"
    assert http.calls[1]["url"] == f"{VERTEX}/interactions/i1" and "storage.googleapis.com" in http.last["url"]
    assert await videos.download(job.name) == b"inline"
    with pytest.raises(ValidationError):
        await videos.download(job.name)
    express = create_vertex(api_key="k", express_mode=True, fetch=http).videos()
    with pytest.raises(UnsupportedFeatureError):
        await express.generate(prompt="p", model=OMNI)


async def test_lyria_interactions():
    song = interaction({"type": "text", "text": "la"}, {"type": "audio", "mime_type": "audio/mp3", "data": "YQ=="})
    http = FakeHTTP(song, song, song, {"status": "failed"})
    media = client("gemini", http).media()
    first = await media.generate_music(prompt="Jazz", model="lyria-4", provider_options={
        "api_mode": "interactions", "response_format": {"mime_type": "audio/mpeg"}})
    assert http.last["url"] == f"{API}/interactions" and http.last["headers"]["Api-Revision"] == "2026-05-20"
    assert http.last["json"] == {"model": "lyria-4", "input": "Jazz",
                                 "response_format": {"type": "audio", "mime_type": "audio/mp3"}}
    assert first.text == "la" and first.media[0].media_type == "audio/mpeg"
    previous = first.media[0].metadata["interaction_id"]
    clip = FilePart(data="YQ==", media_type="audio/wav")
    await media.generate_music(prompt="Faster", model="lyria-4", parts=[clip],
                               provider_options={"previous_interaction_id": previous})
    assert http.last["json"] == {"model": "lyria-4", "previous_interaction_id": "i1", "input": [
        {"type": "text", "text": "Faster"}, {"type": "audio", "mime_type": "audio/wav", "data": "YQ=="}]}
    route = {"api_mode": "interactions"}
    await media.generate_music(prompt="p", parts=[ImagePart(image="YQ==")], provider_options=route)
    assert http.last["json"]["input"][1]["type"] == "image"
    with pytest.raises(ProviderHTTPError):
        await media.generate_music(prompt="p", model="lyria-4", provider_options=route)
    for model, parts, options, error in [
        ("lyria-3.5", None, {"previous_interaction_id": "i1"}, UnsupportedFeatureError),
        ("lyria-4", [clip, clip], route, ValidationError),
        ("lyria-4", [ImagePart(image="YQ==")], route, UnsupportedFeatureError),
        ("lyria-4", None, {**route, "background": True}, UnsupportedFeatureError),
        ("lyria-4", None, {"api_mode": "other"}, ValidationError),
    ]:
        with pytest.raises(error):
            await media.generate_music(prompt="p", model=model, parts=parts, provider_options=options)
