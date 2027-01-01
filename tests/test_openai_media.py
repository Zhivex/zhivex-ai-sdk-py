"""Offline contracts for Realtime speech, gpt-transcribe, voices and GPT-Live routing."""

import asyncio
import io
import wave
from types import SimpleNamespace

import httpx
import pytest

from tests.media_fakes import FakeConnector, FakeHTTP, FakeSocket, b64, reply
from zhivex_ai import (
    Agent, AudioFrame, AudioInput, ConfigurationError, ParseError, PortableSpeechConfig, ProviderHTTPError,
    RealtimeSessionConfig, ToolExecutionResult, UnsupportedFeatureError, ValidationError, create_openai,
    generate_speech, transcribe_audio,
)
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.experimental.media import OpenAILiveRealtimeSession, openai_voices
from zhivex_ai.live import stream_live_agent
from zhivex_ai.providers import _media
from zhivex_ai.providers._openai_live_realtime import is_gpt_live_model
from zhivex_ai.providers._openai_speech import is_realtime_speech_model
from zhivex_ai.providers.openai_compat import OpenAICompatibleRealtimeModel, OpenAICompatibleSpeechModel

PCM = b"\x01\x00\x02\x00"
AUDIO = AudioInput(data=b"RIFF", media_type="audio/wav")


def speech_socket(*chunks, status="completed", **extra):
    return FakeSocket(
        {"type": "session.created"},
        *({"type": "response.output_audio.delta", "delta": b64(chunk)} for chunk in chunks),
        {"type": "response.output_audio_transcript.done", "transcript": "Hello"},
        {"type": "response.done", "response": {"status": status, "usage": {"total_tokens": 9}, **extra}},
    )


def provider(*sockets, **kwargs):
    connector = FakeConnector(*sockets)
    return create_openai(api_key="secret", realtime_connection_factory=connector, **kwargs), connector


@pytest.mark.parametrize("model_id,expected", [
    ("gpt-realtime-2.1-mini", True), ("gpt-realtime-3", True), ("gpt-realtime", True),
    ("gpt-4o-mini-realtime", True), ("gpt-realtime-translate", False), ("gpt-realtime-whisper", False),
    ("gpt-4o-mini-tts", False), ("tts-1", False),
])
def test_speech_routing(model_id, expected):
    assert is_realtime_speech_model(model_id) is expected
    model = create_openai(api_key="k").native.speech_model(model_id)
    assert isinstance(model, OpenAICompatibleSpeechModel) is not expected


async def test_realtime_speech_returns_wav():
    socket = speech_socket(PCM[:2], PCM[2:])
    openai, connector = provider(socket)
    result = await generate_speech(model=openai.speech_model("gpt-realtime-2.1-mini"), input="Hello")
    assert connector.calls == [("wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1-mini",
                                {"authorization": "Bearer secret"})]
    assert socket.sent == [{"type": "response.create", "response": {
        "output_modalities": ["audio"],
        "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}}},
        "instructions": "Read the supplied text aloud exactly as written.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]}],
    }}]
    assert result.media_type == "audio/wav" and socket.closed
    with wave.open(io.BytesIO(result.audio)) as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 24000)
        assert audio.readframes(10) == PCM
    assert result.raw_response["transcript"] == "Hello"
    assert "secret" not in repr(openai.native.speech_model("gpt-realtime-2.1-mini"))


async def test_realtime_speech_options():
    first, second, third = speech_socket(PCM), speech_socket(b"\x01"), speech_socket(PCM)
    openai, connector = provider(first, second, third, realtime_url="wss://proxy.test/rt")
    result = await generate_speech(model=openai.speech_model("gpt-realtime-2"), input="Hi",
                                   config=PortableSpeechConfig(voice="marin", audio_format="pcm"))
    assert (result.audio, result.media_type, result.input) == (PCM, "audio/pcm", "Hi")
    assert first.sent[0] == {"type": "session.update",
                             "session": {"type": "realtime", "audio": {"output": {"voice": "marin"}}}}
    native = openai.native.speech_model("gpt-realtime-2")
    result = await generate_speech(model=native, input="Hi", voice="voice_123", provider_options={
        "response_format": "ulaw", "speed": 1.2, "instructions": "Cheerful.", "reasoning": {"effort": "minimal"},
        "safety_identifier": "user-1"})
    assert result.media_type == "audio/pcmu"
    assert connector.calls[1] == ("wss://proxy.test/rt",
                                  {"authorization": "Bearer secret", "OpenAI-Safety-Identifier": "user-1"})
    assert second.sent[0]["session"]["audio"]["output"] == {"voice": {"id": "voice_123"}, "speed": 1.2}
    response = second.sent[1]["response"]
    assert response["instructions"].endswith("Delivery: Cheerful.") and response["reasoning"] == {"effort": "minimal"}
    result = await generate_speech(model=native, input="Hi", config=PortableSpeechConfig(audio_format="pcm"))
    assert result.media_type == "audio/pcm"


@pytest.mark.parametrize("kwargs,error", [
    ({"input": " "}, ValidationError), ({"voice": "nova"}, ValidationError),
    ({"provider_options": {"response_format": "mp3"}}, UnsupportedFeatureError),
    ({"provider_options": {"stream_format": "sse"}}, UnsupportedFeatureError),
    ({"provider_options": {"speed": 2}}, ValidationError),
    ({"provider_options": {"safety_identifier": "x" * 129}}, ValidationError),
    ({"timeout_ms": 0}, ValidationError),
])
async def test_realtime_speech_rejects_invalid_requests(kwargs, error):
    openai, connector = provider()
    with pytest.raises(error):
        await generate_speech(model=openai.native.speech_model("gpt-realtime-2.1-mini"), **{"input": "Hi", **kwargs})
    assert not connector.calls


@pytest.mark.parametrize("socket,error", [
    (speech_socket(PCM, status="incomplete", status_details={"reason": "max_output_tokens"}), ParseError),
    (speech_socket(), ParseError), (speech_socket(b"x"), ParseError),
    (FakeSocket(None), ParseError), (FakeSocket(ConnectionError()), ParseError), (FakeSocket([]), ParseError),
    (FakeSocket({"type": "response.output_audio.delta", "delta": "!!"}), ParseError),
    (FakeSocket({"type": "response.done"}), ParseError),
    (FakeSocket({"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}), ProviderHTTPError),
    (speech_socket(status="failed", status_details={"error": {"code": "x"}}), ProviderHTTPError),
    (FakeSocket(), TimeoutError),
])
async def test_realtime_speech_failures_close_the_socket(socket, error):
    openai, _ = provider(socket)
    with pytest.raises(error):
        await generate_speech(model=openai.speech_model("gpt-realtime-2.1-mini"), input="Hi", timeout_ms=200)
    assert socket.closed


async def test_realtime_speech_retries_and_transport_errors(monkeypatch):
    limited = FakeSocket({"type": "error", "error": {"code": "rate_limit_exceeded"}})
    handshake = RuntimeError("rejected")
    handshake.response = SimpleNamespace(status_code=503)
    openai, connector = provider(handshake, limited, speech_socket(PCM))
    await generate_speech(model=openai.speech_model("gpt-realtime-2.1-mini"), input="Hi",
                          max_retries=2, retry_backoff_ms=0)
    assert len(connector.calls) == 3

    async def missing(*args, **kwargs):
        raise RuntimeError('Realtime support requires the "websockets" package.')

    monkeypatch.setattr(_media, "open_websocket_connection", missing)
    with pytest.raises(ConfigurationError):
        await generate_speech(model=create_openai(api_key="k").speech_model("gpt-realtime-2.1-mini"), input="Hi")


async def test_gpt_transcribe_encodes_lists():
    http = FakeHTTP({"text": "hola", "languages": [{"code": "es"}]}, {"text": "ok"}, {})
    openai = create_openai(api_key="k", fetch=http)
    result = await transcribe_audio(model=openai.transcription_model("gpt-transcribe"), audio=AUDIO,
                                    language="es", prompt="ctx")
    assert result.text == "hola" and result.raw_response["languages"]
    assert http.last["body"]["data"] == {"model": "gpt-transcribe", "prompt": "ctx", "languages[]": ["es"]}
    assert http.last["body"]["files"]["file"] == ("audio.wav", b"RIFF", "audio/wav")
    native = openai.native.transcription_model("gpt-transcribe")
    await transcribe_audio(model=native, audio=AUDIO,
                           provider_options={"keywords": ["a", "b"], "languages": ["en"], "temperature": 0.2})
    encoded = httpx.Request("POST", "https://x.test", **http.last["body"]).read()
    assert encoded.count(b'name="keywords[]"') == 2
    for kwargs, error in [
        ({"provider_options": {"stream": True}}, UnsupportedFeatureError),
        ({"provider_options": {"response_format": "srt"}}, UnsupportedFeatureError),
        ({"provider_options": {"model": "x"}}, ValidationError),
        ({"language": "en", "provider_options": {"languages": ["es"]}}, ValidationError),
        ({"provider_options": {"keywords": ["<a>"]}}, ValidationError),
        ({}, ParseError),
    ]:
        with pytest.raises(error):
            await transcribe_audio(model=native, audio=AUDIO, **kwargs)
    assert default_model_catalog.find("openai", "gpt-transcribe").api_surface == "transcription"


async def test_custom_voices():
    http = FakeHTTP({"id": "voice_1"})
    openai = create_openai(api_key="secret", fetch=http)
    voices = openai_voices(openai)
    assert openai_voices(openai.native) is voices and "secret" not in repr(voices)
    assert (await voices.create_from_prompt(name="n", prompt="calm", script_hint="hi", model="auto"))["id"] == "voice_1"
    assert http.last["url"].endswith("/v1/audio/voices")
    assert http.last["json"] == {"type": "prompt", "name": "n", "prompt": "calm", "script_hint": "hi", "model": "auto"}
    await voices.create_from_sample(name="n", audio_sample=AudioInput(b64(b"abc"), "audio/webm;codecs=opus"),
                                    consent="cons_1")
    assert http.last["body"] == {"data": {"name": "n", "consent": "cons_1"},
                                 "files": {"audio_sample": ("audio.webm", b"abc", "audio/webm")}}
    await voices.create_consent(name="n", language="en", recording=AUDIO)
    assert "recording" in http.last["body"]["files"]
    await voices.list_consents(limit=5)
    assert http.last["url"].endswith("/audio/voice_consents?limit=5")
    await voices.get_consent("c")
    await voices.rename_consent("c", "m")
    assert http.last["json"] == {"name": "m"}
    await voices.delete_consent("c")
    await voices.delete("v")
    assert http.last["method"] == "DELETE" and http.last["url"].endswith("/audio/voices/v")
    with pytest.raises(ValidationError):
        await voices.create_from_prompt(name="n", prompt="p", script_hint="x" * 2001)
    with pytest.raises(ValidationError):
        await voices.create_consent(name="n", language="en", recording=AudioInput(b"x" * (10 * 1024 * 1024 + 1), "audio/wav"))
    with pytest.raises(ValidationError):
        await voices.delete("..")
    http.responses += [reply({}, 404), reply(b"nope"), reply([])]
    for error in (ProviderHTTPError, ParseError, ParseError):
        with pytest.raises(error):
            await voices.delete("v")
    with pytest.raises(UnsupportedFeatureError):
        openai_voices(type(openai.native)("other", openai.native.language_model_factory))


def live_socket(*events, ack=True):
    def on_send(event):
        if event["type"] == "session.start":
            return [{"type": "session.started", "session": {"id": "live_1"}}]
        if event["type"] == "session.close" and ack:
            return [{"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 3}}]

    socket = FakeSocket(on_send=on_send)
    original = socket.send_json

    async def send(event):
        await original(event)
        if event["type"] == "session.start":
            for item in events:
                socket.incoming.put_nowait(item)

    socket.send_json = send
    return socket


async def collect(session):
    async with asyncio.timeout(2):
        return [event async for event in session.event_stream()]


async def test_gpt_live_uses_live_sessions():
    socket = live_socket(
        {"type": "session.usage.updated"},
        {"type": "session.input_transcript.delta", "delta": "Hi", "start_ms": 0},
        {"type": "session.output_audio.delta", "delta": b64(PCM)},
        {"type": "session.output_transcript.delta", "delta": "Hello"},
        {"type": "error", "error": {"message": "nope"}},
    )
    openai, connector = provider(socket)
    session = await openai.realtime_model("gpt-live-1.2").connect(RealtimeSessionConfig(
        instructions="Be brief", voice="voice_9",
        provider_options={"speech_eagerness": "low", "safety_identifier": "u"}))
    assert isinstance(session, OpenAILiveRealtimeSession)
    assert connector.calls == [("wss://api.openai.com/v1/live/sessions",
                                {"authorization": "Bearer secret", "OpenAI-Safety-Identifier": "u"})]
    assert socket.sent[0] == {"type": "session.start", "session": {
        "speech_eagerness": "low", "model": "gpt-live-1.2", "delegation": {"type": "client"},
        "instructions": "Be brief",
        "audio": {"format": {"type": "audio/pcm", "rate": 24000}, "output": {"voice": {"id": "voice_9"}}}}}
    await session.send_audio(AudioFrame(PCM, "audio/pcm", 24000))
    assert socket.sent[-1] == {"type": "session.input_audio.append", "audio": b64(PCM)}
    with pytest.raises(ValidationError):
        await session.send_audio(AudioFrame(PCM, "audio/pcm", 16000))
    await session.update(instructions="Slow down")
    assert socket.sent[-1]["type"] == "session.instructions.append"
    await session.append_context("Ready")
    assert socket.sent[-1]["type"] == "session.commentary.append"
    for call in (session.send_text("x"), session.update(voice="marin"),
                 session.send_tool_result(ToolExecutionResult(tool_call_id="1", tool_name="t", is_error=False))):
        with pytest.raises(UnsupportedFeatureError):
            await call
    await session.aclose()
    await session.aclose()
    events = await collect(session)
    assert [e.type for e in events] == ["realtime-start", "realtime-transcript", "realtime-audio-output",
                                        "realtime-transcript", "realtime-error", "realtime-end"]
    assert events[0].session_id == "live_1" and events[1].role == "user"
    assert events[2].audio == PCM and events[2].sample_rate_hz == 24000
    assert session.final_event["usage"] == {"seconds": 3} and socket.closed


async def test_gpt_live_g711_and_unconfirmed_close():
    socket = live_socket(ack=False)
    openai, _ = provider(socket, live_socket({"type": "session.output_transcript.delta"}))
    model = openai.realtime_model("gpt-live-1.1")
    session = await model.connect(RealtimeSessionConfig(input_audio_media_type="audio/pcmu",
                                                        provider_options={"close_timeout_ms": 20}))
    await session.send_audio(AudioFrame(b"\x01", "audio/pcmu"))
    await session.aclose()
    assert session.final_event is None and socket.closed
    assert (await collect(session))[-1].reason == "client-close"
    session = await model.connect()
    assert (await collect(session))[-1].reason == "error"
    await session.aclose()


@pytest.mark.parametrize("config,error", [
    (RealtimeSessionConfig(tool_choice="auto"), UnsupportedFeatureError),
    (RealtimeSessionConfig(provider_options={"delegation": {}}), UnsupportedFeatureError),
    (RealtimeSessionConfig(provider_options={"speech_eagerness": "x"}), ValidationError),
    (RealtimeSessionConfig(provider_options={"close_timeout_ms": 0}), ValidationError),
    (RealtimeSessionConfig(input_sample_rate_hz=16000, output_sample_rate_hz=24000), ValidationError),
    (RealtimeSessionConfig(input_sample_rate_hz=48000), ValidationError),
])
async def test_gpt_live_rejects_unsupported_config(config, error):
    openai, connector = provider()
    with pytest.raises(error):
        await openai.realtime_model("gpt-live-1.2").connect(config)
    assert not connector.calls


async def test_gpt_live_routing_boundaries():
    openai, _ = provider()
    assert is_gpt_live_model("gpt-live-2") and is_gpt_live_model("gpt-live-1-2026-09-10")
    assert isinstance(openai.realtime_model("gpt-live-transcribe"), OpenAICompatibleRealtimeModel)
    model = openai.realtime_model("gpt-live-1.2")
    with pytest.raises(UnsupportedFeatureError):
        await model.create_browser_token()
    with pytest.raises(UnsupportedFeatureError, match="native.live"):
        stream_live_agent(agent=Agent(name="voice", model=model))


async def test_image_markup():
    http = FakeHTTP({"data": []})
    images = create_openai(api_key="k", fetch=http).images()
    await images.edit(prompt="p", image=b"img", model="gpt-image-2.6-flare", extra_body={"markup": b"png"})
    assert http.last["body"]["files"][-1] == ("markup", ("markup.png", b"png", "image/png"))
    assert "markup" not in http.last["body"]["data"]
    with pytest.raises(ValidationError):
        await images.edit(prompt="p", image=b"img", mask=b"m", extra_body={"markup": b"png"})
