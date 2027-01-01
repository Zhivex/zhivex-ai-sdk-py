"""Offline contracts for Meta image, video, voice and segmentation."""

import asyncio
import json

import pytest

from tests.media_fakes import BinarySocket, FakeConnector, FakeHTTP, FakeSocket, b64, collect, reply, take
from zhivex_ai import (
    AudioFrame, AudioInput, ParseError, ProviderHTTPError, RealtimeSessionConfig, ToolExecutionResult,
    UnsupportedFeatureError, ValidationError, create_meta, tool, transcribe_audio,
)
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.experimental.media import MetaTranscriptionSession, MetaVoiceSession, meta_segmentation
from zhivex_ai.providers._media_clients import JSONImagesClient, images_result
from zhivex_ai.providers._meta_media import parse_segmentation

API = "https://api.meta.ai/v1"
PNG = b"\x89PNG" + bytes(30)
PCM = b"\x01\x00\x02\x00"
ASR = "muse-voice-transcribe-1.0"
VOICE = "muse-realtime-voice-1.0"
SEGMENTS = ("<0f>0<|box;x1=211;y1=228;x2=270;y2=254;w=320;h=334;c=0.9|><|mask;x=0;y=0;c=0.9;data=27,60,~!M!0c|>,"
            "1<|box;x1=1;y1=2;x2=3;y2=4;w=320;h=334|><|mask;x=0;y=0;data=3,3,!abc|>")


def http_meta(*responses):
    http = FakeHTTP(*responses)
    return create_meta(api_key="secret", fetch=http).native, http


def ws_meta(*sockets):
    connector = FakeConnector(*sockets)
    return create_meta(api_key="secret", realtime_connection_factory=connector).native, connector


def event(kind, **fields):
    return {"type": kind, "message": {"type": kind, **fields}}


def test_catalog():
    for model_id, surface in (("muse-image-2.0", "image"), ("muse-video-2.0", "video"), (ASR, "transcription"),
                              (VOICE, "realtime"), ("sam-3.1", "media")):
        assert default_model_catalog.find("meta", model_id).api_surface == surface


async def test_images():
    meta, http = http_meta({"data": [{"b64_json": b64(PNG)}]}, {"data": [{"url": "https://cdn.test/a"}]})
    images = meta.images()
    result = await images.generate(prompt="Map", size="1024x1024", extra_body={"n": 1})
    assert http.last["url"] == API + "/images/generations"
    assert http.last["headers"]["authorization"] == "Bearer secret"
    assert http.last["json"] == {"n": 1, "size": "1024x1024", "model": "muse-image-2.0", "prompt": "Map"}
    assert result.images[0].media_type == "image/png"
    result = await images.edit(prompt="Red", image=[PNG], output_format="jpg")
    assert http.last["url"] == API + "/images/edits"
    assert http.last["json"]["images"] == [{"image_url": f"data:image/png;base64,{b64(PNG)}"}]
    assert result.images[0].media_type == "image/jpeg"
    for call in (images.generate(prompt="x", quality="high"), images.generate(prompt="x", extra_body={"stream": True}),
                 images.edit(prompt="x", image=PNG, mask=PNG), images.variation(image=PNG)):
        with pytest.raises(UnsupportedFeatureError):
            await call
    with pytest.raises(ValidationError):
        await JSONImagesClient(images.http).generate(prompt="x")
    with pytest.raises(ParseError):
        images_result("meta", {"data": []})
    with pytest.raises(ProviderHTTPError):
        images_result("meta", {"error": {"message": "no"}})
    assert images_result("meta", {"data": [{"b64_json": b64(b"unknown")}]}, "webp").images[0].media_type == "image/webp"


async def test_videos():
    meta, http = http_meta({"id": "v1", "status": "queued"}, {"id": "v1", "status": "in_progress"},
                           {"id": "v1", "status": "completed"}, b"MP4",
                           reply(b"", 302, {"Location": "https://cdn.test/v"}), b"MP4",
                           reply(b"", 302, {"location": "http://cdn.test/v"}),
                           {"id": "v2", "status": "failed", "error": {"code": "x"}}, {"id": "v3", "status": "expired"}, {})
    videos = meta.videos()
    job = await videos.generate(prompt="Boat", model="muse-video-2.0", config={"duration": 5})
    assert http.last["json"] == {"duration": 5, "model": "muse-video-2.0", "prompt": "Boat"} and not job.done
    job = await videos.wait_operation("v1", poll_interval_ms=1)
    url = job.raw_response["generated_media"][0].url
    assert url == API + "/videos/v1/content"
    assert await videos.download(url) == b"MP4" and http.last["url"] == url
    assert await videos.download("v1") == b"MP4"
    assert http.last["url"] == "https://cdn.test/v" and http.last["headers"] == {}
    with pytest.raises(ParseError):
        await videos.download("v1")
    for bad in ("https://evil.test/v", API + "/videos/../files"):
        with pytest.raises(ValidationError):
            await videos.download(bad)
    assert (await videos.get_operation("v2")).error == {"code": "x"}
    assert (await videos.get_operation("v3")).error["code"] == "expired"
    with pytest.raises(ParseError):
        await videos.get_operation("v4")


async def test_transcription():
    meta, http = http_meta({"transcript": "hola"}, {})
    model = meta.transcription_model(ASR)
    audio = AudioInput(b"RIFF", "audio/wav")
    result = await transcribe_audio(model=model, audio=audio, language="es-AR",
                                    provider_options={"sessionId": "s1", "keywords": ["Zhivex"]})
    assert result.text == "hola" and http.last["url"] == API + "/asr/transcribe?sessionId=s1"
    files = http.last["body"]["files"]
    assert json.loads(files["request"][1]) == {
        "keywords": ["Zhivex"], "audioEncoding": "WAV", "languageBias": ["Spanish"], "model": ASR}
    assert files["audio"] == ("audio.wav", b"RIFF", "audio/wav")
    with pytest.raises(ParseError):
        await model.transcribe(audio=audio)
    with pytest.raises(UnsupportedFeatureError):
        await model.transcribe(audio=audio, prompt="x")
    with pytest.raises(UnsupportedFeatureError):
        await model.transcribe(audio=AudioInput(b"x", "audio/mpeg"))


async def test_segmentation():
    answer = {"status": "completed", "output": [{"content": [{"type": "output_text", "text": SEGMENTS}]}]}
    meta, http = http_meta(answer, {"output": []}, {"output": []}, {"status": "failed"})
    client = meta_segmentation(meta)
    result = await client.segment("bus", image=PNG, include_confidence=True, mask_encoding="one_bit")
    assert http.last["url"] == API + "/responses"
    assert http.last["json"]["metadata"] == {"include_confidence": "true", "mask_encoding": "one_bit"}
    first, second = result.segments
    assert first.box == (211, 228, 270, 254) and first.frame_size == (320, 334) and first.mask_size == (60, 27)
    assert (first.confidence, first.mask_encoding, first.mask_payload) == (0.9, "lossless", "!M!0c")
    assert second.mask_encoding == "one_bit" and second.confidence is None
    assert (await client.segment("bus", video=b"mp4")).segments == []
    assert http.last["json"]["input"][0]["content"][1]["video_url"].startswith("data:video/mp4")
    await client.segment("bus", video_file_id="f1")
    assert http.last["json"]["input"][0]["content"][1] == {"type": "input_video", "file_id": "f1"}
    with pytest.raises(ProviderHTTPError):
        await client.segment("bus", image=PNG)
    with pytest.raises(ValidationError):
        await client.segment("bus")
    for bad in ("nope", "<0f>nope", "<0f>0<|box;x1=1|><|mask;data=1,1,~a|>"):
        with pytest.raises(ParseError):
            parse_segmentation(bad)


def asr_socket(*events, end=None):
    return BinarySocket({"sessionId": "s1"}, *events,
                        on_send=lambda sent: [end or EOFError()] if sent.get("type") == "endStream" else ())


async def test_streaming_transcription():
    turns = asr_socket({"type": "speechStart", "turnId": 1}, {"type": "speaker", "label": "A"},
                       {"type": "transcript", "transcript": "ho", "final": True},
                       {"type": "speechComplete", "turnId": 1, "transcript": "hola"})
    single = asr_socket({"type": "transcript", "transcript": "hi", "final": True})
    failed = asr_socket({"type": "error", "message": "bad"})
    meta, connector = ws_meta(turns, single, failed, BinarySocket({"type": "error"}))
    model = meta.realtime_model(ASR)
    session = await model.connect(RealtimeSessionConfig(input_sample_rate_hz=16000,
                                                        provider_options={"mode": "DIARIZATION"}))
    assert isinstance(session, MetaTranscriptionSession)
    assert connector.calls[0] == ("wss://api.meta.ai/v1/asr/realtime", {})
    assert turns.sent[0] == {"mode": "DIARIZATION", "authorization": {"accessToken": "Bearer secret"},
                             "audioEncoding": "PCM_16KHZ", "model": ASR}
    await session.send_audio(AudioFrame(PCM, "audio/pcm", is_final=True))
    events = await collect(session)
    assert turns.binary == [PCM] and turns.sent[-1] == {"type": "endStream"}
    assert [e.is_final for e in events[1:3]] == [False, True]
    assert events[2].item_id == "1" and events[2].provider_metadata["speaker"] == "A"
    assert events[-1].reason == "completed"
    session = await model.connect()
    await session.aclose()
    events = await collect(session)
    assert events[1].is_final and events[-1].reason == "completed"
    session = await model.connect()
    await session.finish()
    assert (await collect(session))[-1].reason == "error"
    with pytest.raises(ProviderHTTPError):
        await model.connect()
    with pytest.raises(ValidationError):
        await model.connect(RealtimeSessionConfig(input_sample_rate_hz=8000))
    with pytest.raises(UnsupportedFeatureError):
        await model.connect(RealtimeSessionConfig(provider_options={"audioEncoding": "x"}))


async def test_realtime_voice():
    call = {"type": "function_call", "delegation_id": "d1", "name": "lookup", "arguments": '{"q": 1}'}
    socket = FakeSocket(
        event("session.created", session={"id": "s1"}),
        event("response.output_audio.delta", delta=b64(PCM), response_id="r1"),
        event("response.output_audio_transcript.done", transcript="hi"),
        event("response.done", response={"status": "completed"}),
        event("error", error={"message": "bad"}), event("safety_violation"),
        event("delegation.tool_call", call_id="c1", **call), event("delegation.tool_call", call_id="c2", **call),
        event("delegation.response.done", delegation_id="d1"),
    )
    meta, connector = ws_meta(socket, FakeSocket(event("error", error={"message": "no"})))
    model = meta.realtime_model(VOICE)
    tools = {"lookup": tool(name="lookup", schema={"type": "object"}, execute=lambda _: "ok")}
    with pytest.raises(ValidationError, match="delegation"):
        await model.connect(RealtimeSessionConfig(tools=tools))
    session = await model.connect(RealtimeSessionConfig(
        instructions="Hi", voice="v", tools=tools, turn_detection={"vad_settings": {"type": "manual_endpointing"}},
        provider_options={"delegation": {"type": "RESPONSES", "responses": {"model": "muse-ember-1.1"}}}))
    assert isinstance(session, MetaVoiceSession)
    assert connector.calls[0][0] == "wss://api.meta.ai/v1/voice/realtime"
    setup = socket.sent[0]
    assert setup["authorization"] == {"access_token": "secret"}
    assert setup["session"]["audio"]["output"]["voice"] == "v"
    assert setup["session"]["delegation"]["responses"]["tools"][0]["name"] == "lookup"
    events = await take(aiter(session.event_stream()), 8)
    assert events[0].session_id == "s1" and events[1].audio == PCM and events[2].is_final
    assert events[3].reason == "completed" and events[4].message == "bad"
    assert [e.tool_call.id for e in events[6:]] == ["c1", "c2"]
    await session.send_tool_result(ToolExecutionResult(tool_call_id="c2", tool_name="lookup", output=2))
    assert len(socket.sent) == 1
    with pytest.raises(ValidationError):
        await session.send_tool_result(ToolExecutionResult(tool_call_id="c2", tool_name="lookup"))
    await session.send_tool_result(ToolExecutionResult(tool_call_id="c1", tool_name="lookup", output=1))
    assert [e["message"]["item"]["call_id"] for e in socket.sent[1:3]] == ["c1", "c2"]
    assert socket.sent[3]["type"] == "delegation.response.create"
    await session.send_audio(AudioFrame(PCM, "audio/pcm", is_final=True))
    await session.send_text("hello")
    await session.send_delegation_result("d2", "done")
    await session.cancel_response()
    assert [e["type"] for e in socket.sent[4:]] == [
        "input_audio_buffer.append", "input_audio_buffer.commit", "conversation.item.create", "response.create",
        "conversation.item.create", "response.create", "response.cancel"]
    await session.aclose()
    with pytest.raises(ProviderHTTPError):
        await model.connect()

async def test_realtime_voice_concurrent_results_and_empty_commit():
    class SlowSocket(FakeSocket):
        async def send_json(self, payload):
            await asyncio.sleep(0)
            await super().send_json(payload)

    call = {"type": "function_call", "delegation_id": "d1", "name": "lookup", "arguments": "{}"}
    socket = SlowSocket(event("session.created", session={"id": "s1"}),
                        *(event("delegation.tool_call", call_id=i, **call) for i in ("c1", "c2")),
                        event("delegation.response.done", delegation_id="d1"))
    meta, _ = ws_meta(socket)
    session = await meta.realtime_model(VOICE).connect(
        RealtimeSessionConfig(turn_detection={"vad_settings": {"type": "manual_endpointing"}}))
    await take(aiter(session.event_stream()), 3)
    await asyncio.gather(*(session.send_tool_result(ToolExecutionResult(tool_call_id=i, tool_name="lookup", output=1))
                           for i in ("c1", "c2")))
    await session.send_audio(AudioFrame(b"", "audio/pcm", is_final=True))
    assert [e["type"] for e in socket.sent[1:]] == [
        "delegation.item.create", "delegation.item.create", "delegation.response.create", "input_audio_buffer.commit"]
    await session.aclose()
