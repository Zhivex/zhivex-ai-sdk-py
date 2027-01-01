"""Offline contracts for Qwen Audio, Qwen-Image and Wan video."""

import pytest

from tests.media_fakes import BinarySocket, FakeConnector, FakeHTTP, FakeSocket, b64, collect, reply, take
from zhivex_ai import (
    AudioFrame, AudioInput, ConfigurationError, ParseError, PortableSpeechConfig, ProviderHTTPError,
    RealtimeConnectOptions, RealtimeSessionConfig, ToolExecutionResult, UnsupportedFeatureError, ValidationError,
    create_qwen, generate_speech, hosted_tool, tool, transcribe_audio,
)
from zhivex_ai._media_catalog import media_catalog_entries
from zhivex_ai.catalog import default_model_catalog
from zhivex_ai.experimental.media import (
    QwenAudioLiveSession, QwenAudioRealtimeSession, QwenStreamingASRSession, qwen_tasks,
)
from zhivex_ai.providers import _media
from zhivex_ai.providers._qwen_audio_realtime import qwen_socket_url
from zhivex_ai.providers._qwen_media import qwen_audio_family, qwen_media_origin
from zhivex_ai.providers.qwen import QwenSpeechModel, QwenTranscriptionModel

API = "https://dashscope-intl.aliyuncs.com/api/v1"
RESULT = "https://dashscope-result.oss-cn-beijing.aliyuncs.com/out"
PCM = b"\x01\x00\x02\x00"
AUDIO = AudioInput(data=b"RIFF", media_type="audio/wav")
PNG = b"\x89PNG....."
TOOLS = {"lookup": tool(name="lookup", description="Look up", schema={"type": "object"}, execute=lambda _: "ok")}
CALL = {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": '{"q": 1}'}
DONE = ToolExecutionResult(tool_call_id="c1", tool_name="lookup", output={"a": 1})


@pytest.fixture(autouse=True)
def no_workspace(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_WORKSPACE_ID", raising=False)


def http_qwen(*responses, **kwargs):
    http = FakeHTTP(*responses)
    return create_qwen(api_key="secret", fetch=http, **kwargs).native, http


def ws_qwen(*sockets, **kwargs):
    connector = FakeConnector(*sockets)
    return create_qwen(api_key="secret", realtime_connection_factory=connector, **kwargs).native, connector


def task(status="PENDING", **output):
    return {"output": {"task_id": "t1", "task_status": status, **output}}


def image(value=RESULT):
    return {"choices": [{"message": {"content": [{"image": value}]}}]}


def test_catalog_routes_and_replacements():
    qwen, _ = http_qwen(workspace_id="ws1")
    for entry in media_catalog_entries():
        if entry.provider != "qwen":
            continue
        factory = {"speech": qwen.speech_model, "transcription": qwen.transcription_model,
                   "realtime": qwen.realtime_model, "live": qwen.realtime_model}.get(entry.api_surface)
        if factory:
            assert type(factory(entry.model_id)).__module__.split(".")[-1].startswith("_qwen_")
    assert default_model_catalog.find("qwen", "qwen3-tts-flash").replacement_model_id == "qwen-audio-3.1-tts-flash"
    assert isinstance(qwen.speech_model("qwen3-tts-flash"), QwenSpeechModel)
    assert isinstance(qwen.transcription_model("qwen3-asr-flash"), QwenTranscriptionModel)
    assert qwen_audio_family("qwen-audio-2-tts") is None and qwen_audio_family("qwen-audio-4-other") is None
    with pytest.raises(UnsupportedFeatureError):
        qwen.speech_model("qwen-audio-4-asr")
    with pytest.raises(UnsupportedFeatureError):
        qwen.transcription_model("qwen-audio-4-tts")


def test_endpoints():
    assert qwen_media_origin("http://localhost:9/compatible-mode/v1", "intl", None) == "http://localhost:9"
    assert qwen_socket_url("", "wss://gw.test/api-ws/v1/realtime?a=1&model=x", "live", "m") == (
        "wss://gw.test/api-ws/v1/live?a=1&model=m")
    with pytest.raises(ConfigurationError):
        qwen_socket_url("", "ws://gw.test", "live")
    with pytest.raises(ConfigurationError, match="workspace_id"):
        http_qwen()[0].realtime_model("qwen-audio-4-live")


async def test_speech():
    qwen, http = http_qwen({"output": {"audio": {"url": RESULT.replace("https", "http")}}}, b"WAV",
                           {"output": {"audio": {"data": b64(b"MP3")}}}, {"output": {}},
                           {"code": "InvalidParameter"}, {"output": {"audio": {"url": "https://evil.test/a"}}})
    model = qwen.speech_model("qwen-audio-4-tts")
    result = await generate_speech(model=model, input="Hi", provider_options={"rate": 1.2})
    assert (result.audio, result.media_type) == (b"WAV", "audio/wav")
    assert http.calls[0]["url"] == API + "/services/audio/tts/SpeechSynthesizer"
    assert http.calls[0]["json"] == {"model": "qwen-audio-4-tts", "input": {
        "rate": 1.2, "format": "wav", "text": "Hi", "voice": "longanhuan_v4"}}
    assert http.calls[1]["url"] == RESULT and http.calls[1]["headers"] == {}
    result = await generate_speech(model=qwen.speech_model("qwen-audio-3.1-tts-next"), input="Rain",
                                   config=PortableSpeechConfig(audio_format="mp3"))
    assert result.media_type == "audio/mpeg"
    assert http.last["json"]["input"] == {"format": "mp3", "text_prompt": "Rain"}
    with pytest.raises(ParseError):
        await model.generate_speech(input="Hi")
    with pytest.raises(ProviderHTTPError):
        await model.generate_speech(input="Hi")
    with pytest.raises(Exception, match="evil.test|allowed|host"):
        await model.generate_speech(input="Hi")
    for model_id, kwargs, error in (
        ("qwen-audio-4-tts", {"provider_options": {"format": "flac"}}, UnsupportedFeatureError),
        ("qwen-audio-3.1-tts-next", {"voice": "v"}, UnsupportedFeatureError),
        ("qwen-audio-5-tts", {}, ValidationError),
    ):
        with pytest.raises(error):
            await qwen.speech_model(model_id).generate_speech(input="Hi", **kwargs)


async def test_transcription():
    qwen, http = http_qwen(
        {"text": "four"}, {"output": {"sentences": [{"text": "a"}, {"text": "b"}]}},
        {"output": {"choices": [{"message": {"content": [{"text": "c"}]}}]}},
        {"output": {"choices": [{"message": {"content": "d"}}]}}, {}, workspace_id="ws1")
    model = qwen.transcription_model("qwen-audio-4-asr")
    result = await transcribe_audio(model=model, audio=AUDIO, prompt="Kellera", language="en",
                                    provider_options={"sample_rate": 16000})
    assert result.text == "four"
    assert http.last["url"] == ("https://ws1.ap-southeast-1.maas.aliyuncs.com/api/v1"
                                "/services/aigc/multimodal-generation/generation")
    assert http.last["headers"]["X-DashScope-SSE"] == "disable"
    assert http.last["json"]["parameters"] == {"sample_rate": "16000", "language_hints": ["en"], "format": "wav"}
    assert http.last["json"]["input"]["messages"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "Kellera"}]},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {
            "data": f"data:audio/wav;base64,{b64(b'RIFF')}"}}]}]
    assert (await model.transcribe(audio=AudioInput("https://x.test/a.mp3", "application/octet-stream"))).text == "ab"
    assert http.last["json"]["parameters"] == {"format": "mp3"}
    understanding = qwen.transcription_model("qwen-audio-3.1-understanding")
    assert (await understanding.transcribe(audio=AUDIO, language="en",
                                           provider_options={"instruction": "Clerk"})).text == "c"
    assert http.last["json"]["instruction"] == "Clerk"
    assert (await understanding.transcribe(audio=AUDIO, prompt="Summarize")).text == "d"
    with pytest.raises(ParseError):
        await model.transcribe(audio=AUDIO)
    with pytest.raises(ValidationError):
        await model.transcribe(audio=AUDIO, provider_options={"context": "x"})
    with pytest.raises(ValidationError):
        await model.transcribe(audio=AudioInput(b"x", "application/octet-stream"))


async def test_file_transcription():
    done = task("SUCCEEDED", results=[{"subtask_status": "SUCCEEDED", "transcription_url": RESULT}])
    qwen, http = http_qwen(task(), task("RUNNING"), done, {"transcripts": [{"text": "long"}]}, b"nope",
                           task(), reply(b"req-1"), {"request_id": "r"})
    model = qwen.transcription_model("qwen-audio-3.1-asr-flash-filetrans")
    audio = AudioInput("https://x.test/a.mp3", "audio/mpeg")
    result = await model.transcribe(audio=audio, prompt="ctx", provider_options={"poll_interval_ms": 1})
    assert result.text == "long" and result.audio is audio
    assert http.calls[0]["url"] == API + "/services/audio/asr/transcription"
    assert http.calls[0]["headers"]["X-DashScope-Async"] == "enable"
    assert http.calls[0]["json"]["input"]["file_urls"] == ["https://x.test/a.mp3"]
    assert http.calls[1]["url"] == API + "/tasks/t1" and http.calls[1]["method"] == "GET"
    with pytest.raises(ValidationError):
        await model.transcribe(audio=AUDIO)
    tasks = qwen_tasks(qwen)
    with pytest.raises(ParseError):
        await tasks.transcript(tasks._task(done))
    pending = await tasks.submit_transcription("https://x.test/a.mp3")
    assert await tasks.cancel(pending.id) == {"request_id": "req-1"}
    assert http.last["url"] == API + "/tasks/t1/cancel"
    assert await tasks.cancel(pending.id) == {"request_id": "r"}
    for bad, error in ((pending, ValidationError), (tasks._task(task("FAILED")), ProviderHTTPError),
                       (tasks._task(task("SUCCEEDED")), ParseError),
                       (tasks._task(task("SUCCEEDED", results=[{"subtask_status": "FAILED"}])), ProviderHTTPError)):
        with pytest.raises(error):
            await tasks.transcript(bad)
    with pytest.raises(ParseError):
        tasks._task({})
    http.responses.extend([task("RUNNING")] * 50)
    with pytest.raises(TimeoutError):
        await tasks.wait("t1", poll_interval_ms=5, timeout_ms=20)
    with pytest.raises(ValidationError):
        await tasks.wait("t1", poll_interval_ms=0)


async def test_images():
    qwen, http = http_qwen({"output": image()}, {"output": image(f"data:image/png;base64,{b64(PNG)}")},
                           {"output": {}}, task(), task("SUCCEEDED", **image()))
    images = qwen.images()
    result = await images.generate(prompt="cat", size="1024x768", background="transparent", extra_body={"n": 2})
    assert result.images[0].url == RESULT
    assert http.last["json"] == {"model": "qwen-image-3.5", "input": {"messages": [
        {"role": "user", "content": [{"text": "cat"}]}]},
        "parameters": {"n": 2, "size": "1024*768", "force_rgba": True}}
    result = await images.edit(prompt="dog", image=[PNG, RESULT], model="qwen-image-3.0",
                               extra_body={"response_format": "b64_json"})
    assert result.images[0].b64_json == b64(PNG)
    content = http.last["json"]["input"]["messages"][0]["content"]
    assert content[:2] == [{"image": f"data:image/png;base64,{b64(PNG)}"}, {"image": RESULT}]
    with pytest.raises(ParseError):
        await images.generate(prompt="cat")
    for call, error in (
        (images.generate(prompt="c", quality="high"), UnsupportedFeatureError),
        (images.generate(prompt="c", output_format="jpeg"), UnsupportedFeatureError),
        (images.generate(prompt="c", background="opaque"), UnsupportedFeatureError),
        (images.generate(prompt="c", extra_body={"response_format": "b64_json", "n": 2}), ValidationError),
        (images.edit(prompt="c", image=PNG, mask=PNG), UnsupportedFeatureError),
        (images.edit(prompt="c", image=[]), ValidationError),
        (images.edit(prompt="c", image=b"??"), ValidationError),
        (images.edit(prompt="c", image=PNG, image_media_type=[]), ValidationError),
        (images.variation(image=PNG), UnsupportedFeatureError),
    ):
        with pytest.raises(error):
            await call
    assert _media.image_media_type(b"RIFF0000WEBP") == "image/webp"
    assert _media.image_media_type(b"??", filename="a.jpg") == "image/jpeg"
    tasks = qwen_tasks(qwen)
    pending = await tasks.submit_image(prompt="cat", images=[RESULT])
    assert http.last["url"] == API + "/services/aigc/image-generation/generation"
    assert tasks.images(await tasks.get(pending.id)).images[0].url == RESULT
    for bad, error in ((pending, ValidationError), (tasks._task(task("CANCELED")), ProviderHTTPError)):
        with pytest.raises(error):
            tasks.images(bad)
    with pytest.raises(ValidationError):
        await tasks.submit_image(prompt="cat", parameters={"response_format": "b64_json"})


async def test_videos():
    qwen, http = http_qwen(task(), task("FAILED", code="Bad", message="no"),
                           task("SUCCEEDED", video_url=RESULT, output_format="mov"), b"MOV")
    videos = qwen.videos()
    media = [{"type": "first_frame", "url": RESULT}]
    operation = await videos.generate(prompt="run", model="happywan", config={"duration": 5},
                                      extra_body={"media": media})
    assert operation.name == "t1" and not operation.done
    assert http.last["url"] == API + "/services/aigc/video-generation/video-synthesis"
    assert http.last["json"] == {"model": "happywan", "input": {"media": media, "prompt": "run"},
                                 "parameters": {"duration": 5}}
    assert (await videos.get_operation("t1")).error == {"code": "Bad", "message": "no"}
    operation = await videos.wait_operation("t1", poll_interval_ms=1)
    generated = operation.raw_response["generated_media"][0]
    assert generated.media_type == "video/quicktime"
    assert await videos.download(generated.url) == b"MOV"
    with pytest.raises(ValidationError):
        await videos.generate(prompt="", model="happywan")


def voice_socket(*events):
    def on_send(payload):
        if payload["type"] == "session.close":
            return [{"type": "session.closed", "reason": "closed"}]
    return FakeSocket({"type": "session.created"}, {"type": "session.updated", "session": {"id": "s1"}},
                      *events, on_send=on_send)


async def test_realtime():
    socket = voice_socket(
        {"type": "response.audio.delta", "delta": b64(PCM)},
        {"type": "response.text.delta", "delta": "a"},
        {"type": "response.audio_transcript.delta", "delta": "b"},
        {"type": "response.audio_transcript.done", "transcript": "b"},
        {"type": "conversation.item.input_audio_transcription.delta", "text": "c", "stash": "d"},
        {"type": "conversation.item.input_audio_transcription.completed", "transcript": "cd"},
        {"type": "error", "error": {"message": "bad"}},
        {**CALL, "type": "response.function_call_arguments.done"},
        {"type": "response.done", "response": {"status": "completed", "output": [CALL, {**CALL, "call_id": "c2"}]}},
        {"type": "response.done", "response": {"status": "cancelled"}},
    )
    qwen, connector = ws_qwen(socket, FakeSocket({"type": "error", "error": {}}))
    model = qwen.realtime_model("qwen-audio-3.1-realtime-flash")
    session = await model.connect(RealtimeSessionConfig(instructions="Hi", voice="v", tools=TOOLS,
                                                        provider_options={"turn_detection": None}))
    assert isinstance(session, QwenAudioRealtimeSession)
    assert connector.calls[0][0] == (
        "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen-audio-3.1-realtime-flash")
    setup = socket.sent[0]["session"]
    assert setup["tools"][0]["function"]["name"] == "lookup" and setup["voice"] == "v"
    events = await take(aiter(session.event_stream()), 12)
    assert events[0].session_id == "s1" and events[1].audio == PCM
    assert events[4].is_final and events[5].text == "cd" and events[7].message == "bad"
    assert [e.tool_call.id for e in events[8:10]] == ["c1", "c2"] and events[8].tool_call.input == {"q": 1}
    assert [e.reason for e in events[10:]] == ["tool-calls", "cancelled"]
    await session.send_tool_result(DONE)
    assert socket.sent[-1]["item"]["type"] == "function_call_output"
    await session.send_tool_result(ToolExecutionResult(tool_call_id="c2", tool_name="lookup"))
    assert socket.sent[-1] == {"type": "response.create"}
    await session.send_audio(AudioFrame(PCM, "audio/pcm", 16000, is_final=True))
    assert [e["type"] for e in socket.sent[-3:]] == [
        "input_audio_buffer.append", "input_audio_buffer.commit", "response.create"]
    await session.send_audio(AudioFrame(b"", "audio/pcm", is_final=True))
    assert [e["type"] for e in socket.sent[-3:]] == [
        "response.create", "input_audio_buffer.commit", "response.create"]
    await session.send_text("hello")
    await session.cancel_response()
    assert socket.sent[-1] == {"type": "response.cancel"}
    await session.update(instructions="Bye", turn_detection={"type": "server_vad"})
    assert socket.sent[-1]["session"]["instructions"] == "Bye"
    with pytest.raises(UnsupportedFeatureError):
        await session.update(voice="w")
    for frame in (AudioFrame(PCM, "audio/wav"), AudioFrame(b"x", "audio/pcm")):
        with pytest.raises(ValidationError):
            await session.send_audio(frame)
    await session.aclose()
    assert socket.closed
    with pytest.raises(ValidationError):
        await session.send_text("late")
    with pytest.raises(ProviderHTTPError):
        await model.connect()
    with pytest.raises(ValidationError):
        await model.connect(RealtimeSessionConfig(input_sample_rate_hz=24000))
    with pytest.raises(ValidationError):
        await model.connect(options=RealtimeConnectOptions(timeout_ms=0))
    with pytest.raises(UnsupportedFeatureError):
        await model.connect(options=RealtimeConnectOptions(browser_client=True))
    with pytest.raises(UnsupportedFeatureError):
        await model.create_browser_token()
    with pytest.raises(UnsupportedFeatureError):
        _media.function_tools({"x": hosted_tool(name="x", type="web_search")})
    for bad in ({}, {**CALL, "arguments": "{"}):
        with pytest.raises(ParseError):
            _media.tool_call(bad)


async def test_live():
    socket = voice_socket(
        {"type": "session.output_audio.delta", "delta": b64(PCM)},
        {"type": "session.input_transcript.delta", "delta": "hi"},
        {"type": "session.delegation.created"},
        {"type": "session.event", "event": {"type": "response.output_item.done", "item": CALL}},
        {"type": "error", "error": {"message": "bad"}},
    )
    legacy = FakeSocket({"type": "session.updated"}, EOFError())
    qwen, connector = ws_qwen(socket, legacy, workspace_id="ws1")
    model = qwen.realtime_model("qwen-audio-4-live")
    assert model._live_agent_unsupported
    session = await model.connect(RealtimeSessionConfig(instructions="Hi", tools=TOOLS))
    assert isinstance(session, QwenAudioLiveSession)
    assert connector.calls[0][0] == "wss://ws1.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/live?model=qwen-audio-4-live"
    assert socket.sent[0]["event_id"] and socket.sent[0]["session"]["delegation"] == {"type": "none"}
    assert socket.sent[0]["session"]["tools"][0]["name"] == "lookup"
    await session.send_audio(AudioFrame(PCM, "audio/pcm"))
    await session.send_text("hi")
    await session.send_tool_result(DONE)
    await session.set_muted(True)
    await session.append_context("done", delegation_id="d1", error={"message": "x"})
    await session.append_context("working", delegation_id="d1", kind="thinking")
    assert [e["type"] for e in socket.sent[1:]] == [
        "session.input_audio.append", "session.item.create", "session.item.create", "session.input_audio.mute",
        "session.commentary.append", "session.thinking.append"]
    for kwargs in ({"kind": "thinking"}, {"kind": "other"}):
        with pytest.raises(ValidationError):
            await session.append_context("x", **kwargs)
    with pytest.raises(UnsupportedFeatureError):
        await session.update(instructions="x")
    await session.aclose()
    events = await collect(session)
    assert next(e for e in events if e.type == "realtime-transcript").role == "user" and events[-1].reason == "closed" and session.final_event
    assert "session.delegation.created" in [e["type"] async for e in session.native_event_stream()]
    with pytest.raises(UnsupportedFeatureError):
        await model.connect(RealtimeSessionConfig(auto_response=False))
    session = await qwen.realtime_model("qwen-audio-3.1-live").connect()
    assert legacy.sent[0]["session"]["model"] == "qwen-audio-4.0-realtime-preview"
    assert (await collect(session))[-1].reason == "error"


def asr_event(event, **sentence):
    return {"header": {"event": event}, "payload": {"output": {"sentence": sentence}, "usage": {"duration": 1}}}


def asr_socket():
    def on_send(payload):
        if payload["header"]["action"] == "run-task":
            return [asr_event("task-started"), asr_event("result-generated", text="he", sentence_end=False),
                    asr_event("result-generated", heartbeat=True)]
        if payload["header"]["action"] == "finish-task":
            return [asr_event("result-generated", text="hello", sentence_end=True, sentence_id=1),
                    asr_event("task-finished")]
    return BinarySocket(on_send=on_send)


async def test_streaming_asr_session():
    first, second = asr_socket(), asr_socket()
    qwen, connector = ws_qwen(first, second, FakeSocket(asr_event("other")), FakeSocket(asr_event("task-failed")))
    model = qwen.realtime_model("qwen-audio-4-asr-streaming")
    session = await model.connect(RealtimeSessionConfig(instructions="ctx", input_sample_rate_hz=8000))
    assert isinstance(session, QwenStreamingASRSession)
    assert connector.calls[0][0] == "wss://dashscope-intl.aliyuncs.com/api-ws/v1/inference"
    start = first.sent[0]["payload"]
    assert start["parameters"] == {"format": "pcm", "sample_rate": 8000} and start["input"]["context"]
    await session.send_audio(AudioFrame(PCM, "audio/pcm"))
    await session.update_context([])
    assert first.sent[-1]["header"]["action"] == "continue-task"
    await session.send_audio(AudioFrame(b"", "audio/pcm", is_final=True))
    with pytest.raises(ValidationError):
        await session.send_audio(AudioFrame(PCM, "audio/pcm"))
    for call in (session.send_text("x"), session.send_tool_result(DONE)):
        with pytest.raises(UnsupportedFeatureError):
            await call
    events = await collect(session)
    assert first.binary == [PCM] and events[2].is_final and events[2].item_id == "1"
    assert events[-1].reason == "task-finished"
    session = await model.connect(RealtimeSessionConfig(input_audio_media_type="audio/ogg"))
    assert second.sent[0]["payload"]["parameters"]["format"] == "opus"
    await session.send_audio(AudioFrame(b"OggS", "audio/ogg"))
    await session.aclose()
    assert (await collect(session))[-1].reason == "task-finished"
    with pytest.raises(ParseError):
        await model.connect()
    with pytest.raises(ProviderHTTPError):
        await model.connect()
    with pytest.raises(UnsupportedFeatureError):
        await model.connect(RealtimeSessionConfig(input_audio_media_type="audio/flac"))


async def test_streaming_asr_one_shot():
    socket = asr_socket()
    qwen, _ = ws_qwen(socket, asr_socket(), FakeSocket(asr_event("task-started")), FakeSocket(asr_event("x")))
    model = qwen.transcription_model("qwen-audio-4-asr-streaming")
    wav = _media.pcm_to_wav(PCM * 2000, rate=8000)
    result = await transcribe_audio(model=model, audio=AudioInput(wav, "audio/wav"), language="en")
    assert result.text == "hello" and result.raw_response["usage"] == {"duration": 1}
    assert b"".join(socket.binary) == wav and socket.closed
    assert socket.sent[0]["payload"]["parameters"] == {"language_hints": ["en"], "format": "wav", "sample_rate": 8000}
    assert (await model.transcribe(audio=AudioInput(PCM, "audio/pcm"))).text == "hello"
    with pytest.raises(UnsupportedFeatureError):
        await model.transcribe(audio=AudioInput(PCM, "audio/pcm"))
    with pytest.raises(ParseError):
        await model.transcribe(audio=AudioInput(PCM, "audio/pcm"))
    with pytest.raises(ValidationError):
        await model.transcribe(audio=AUDIO)
