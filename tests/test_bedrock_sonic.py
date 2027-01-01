"""Offline contracts for the Nova Sonic realtime protocol."""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from tests.test_model_families import lookup_tools
from zhivex_ai import ConfigurationError, ToolChoiceName, UnsupportedFeatureError
from zhivex_ai.errors import ValidationError
from zhivex_ai.experimental import create_bedrock
from zhivex_ai.providers import _bedrock_sonic
from zhivex_ai.types import AudioFrame, RealtimeConnectOptions, RealtimeSessionConfig, ToolExecutionResult

MODEL = "amazon.nova-2-5-sonic"


def ev(name, **body):
    return {"event": {name: {"completionId": "c1", **body}}}


def names(events):
    return [next(iter(event["event"])) for event in events]


def fields(event):
    return next(iter(event["event"].values()))


class Connection:
    def __init__(self):
        self.sent, self.queue, self.closed = [], asyncio.Queue(), False

    async def send_json(self, payload):
        self.sent.append(payload)

    async def recv_json(self):
        return await self.queue.get()

    async def close(self):
        self.closed = True


async def connect(**config):
    connection, opened = Connection(), []

    async def factory(url, headers, options):
        opened.append(url)
        return connection

    model = create_bedrock(region="us-east-1", realtime_connection_factory=factory).realtime_model(MODEL)
    session = await model.connect(RealtimeSessionConfig(**config), RealtimeConnectOptions(timeout_ms=1000))
    return session, connection, opened[0]


async def collect(session, connection, *events):
    for event in (*events, None):
        connection.queue.put_nowait(event)
    return [event async for event in session.event_stream()][1:]


async def test_session_lifecycle():
    session, connection, url = await connect(
        instructions="Be brief.", voice="tiffany", tools=lookup_tools([]), tool_choice=ToolChoiceName("lookup"),
        turn_detection={"endpointingSensitivity": "high"},
        provider_options={"inferenceConfiguration": {"maxTokens": 500}, "history": [{"role": "user", "text": "hi"}]})
    assert url == f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{MODEL}/invoke-with-bidirectional-stream"
    start, prompt = fields(connection.sent[0]), fields(connection.sent[1])
    assert start["inferenceConfiguration"]["maxTokens"] == 500
    assert start["turnDetectionConfiguration"] == {"endpointingSensitivity": "HIGH"}
    assert prompt["audioOutputConfiguration"]["voiceId"] == "tiffany"
    assert prompt["toolConfiguration"]["toolChoice"] == {"tool": {"name": "lookup"}}
    assert json.loads(prompt["toolConfiguration"]["tools"][0]["toolSpec"]["inputSchema"]["json"])["type"] == "object"
    assert [fields(e)["role"] for e in connection.sent if names([e]) == ["contentStart"]] == ["SYSTEM", "USER"]

    connection.sent.clear()
    await session.send_audio(AudioFrame(data=b"\x01\x02", media_type="audio/pcm", sample_rate_hz=16000))
    await session.send_audio(AudioFrame(data=b"\x01\x02", media_type="audio/pcm"))
    await session.send_tool_result(ToolExecutionResult(tool_call_id="t1", tool_name="lookup", output="found"))
    with pytest.raises(UnsupportedFeatureError):
        await session.update(instructions="other")
    await session.aclose()
    assert names(connection.sent) == ["contentStart", "audioInput", "audioInput", "contentStart", "toolResult",
                                      "contentEnd", "contentEnd", "promptEnd", "sessionEnd"]
    assert fields(connection.sent[3])["toolResultInputConfiguration"]["toolUseId"] == "t1"
    assert json.loads(fields(connection.sent[4])["content"]) == {"result": "found"}
    assert {fields(e)["promptName"] for e in connection.sent[:-1]} == {prompt["promptName"]}
    assert connection.closed


async def test_text_input_keeps_audio_flowing():
    session, connection, _ = await connect(tools=lookup_tools([]), tool_choice="required")
    assert fields(connection.sent[1])["toolConfiguration"]["toolChoice"] == {"any": {}}
    connection.sent.clear()
    await session.send_text("hello")
    await asyncio.sleep(0.01)
    assert names(connection.sent)[:5] == ["contentStart", "contentStart", "textInput", "contentEnd", "audioInput"]
    assert fields(connection.sent[1])["interactive"] is True
    await session.send_audio(AudioFrame(data=b"\x00\x00", media_type="audio/pcm", is_final=True))
    assert names(connection.sent)[-1] == "contentEnd"
    await session.aclose()


def block(cid, role, kind="TEXT", stage=None, stop="PARTIAL_TURN", **content):
    extra = {"additionalModelFields": json.dumps({"generationStage": stage})} if stage else {}
    name = {"TEXT": "textOutput", "AUDIO": "audioOutput", "TOOL": "toolUse"}[kind]
    return [ev("contentStart", contentId=cid, role=role, type=kind, **extra), ev(name, contentId=cid, **content),
            ev("contentEnd", contentId=cid, type=kind, stopReason=stop)]


async def test_output_events():
    session, connection, _ = await connect()
    audio = base64.b64encode(b"\x01\x02").decode()
    events = await collect(
        session, connection, ev("completionStart"), ev("usageEvent", totalTokens=7),
        *block("1", "USER", stage="FINAL", content="weather?"),
        *block("2", "TOOL", "TOOL", stop="TOOL_USE", toolUseId="t1", toolName="lookup", content='{"value":"a"}'),
        *block("3", "ASSISTANT", stage="SPECULATIVE", content="Sunny."),
        *block("4", "ASSISTANT", "AUDIO", content=audio),
        *block("5", "ASSISTANT", stage="FINAL", stop="END_TURN", content="Sunny."),
        *block("6", "ASSISTANT", "AUDIO", content=audio),
        *block("7", "ASSISTANT", stage="FINAL", stop="INTERRUPTED", content='{ "interrupted" : true }'),
        ev("completionEnd", stopReason="END_TURN"),
    )
    assert [e.type for e in events] == [
        "realtime-transcript", "realtime-tool-call", "realtime-text-delta", "realtime-audio-output",
        "realtime-transcript", "realtime-response-complete", "realtime-audio-output",
        "realtime-response-complete", "realtime-end"]
    assert (events[0].role, events[0].text, events[0].response_id) == ("user", "weather?", "c1")
    assert events[1].tool_call.input == {"value": "a"}
    assert (events[3].audio, events[3].sample_rate_hz) == (b"\x01\x02", 24000)
    assert events[4].is_final and events[4].role == "assistant"
    assert events[5].reason == "END_TURN" and events[5].provider_metadata["usage"]["totalTokens"] == 7
    assert events[7].reason == "INTERRUPTED" and events[8].reason == "stream-closed"
    await session.aclose()
    assert connection.closed


@pytest.mark.parametrize("config", [
    {"input_sample_rate_hz": 44100}, {"channels": 2}, {"output_audio_media_type": "audio/mpeg"},
    {"turn_detection": {"type": "server_vad"}}, {"provider_options": {"other": 1}},
    {"provider_options": {"history": [{"role": "system", "text": "x"}]}},
])
async def test_invalid_configuration(config):
    with pytest.raises(ValidationError):
        await connect(**config)


async def test_legacy_protocol_remains_available():
    session, connection, url = await connect(provider_options={"protocol": "legacy"})
    assert url.startswith("wss://") and connection.sent[0]["type"] == "session.start"
    await session.aclose()


def fake_sdk(monkeypatch, output):
    state = SimpleNamespace(sent=[], closed=[])

    async def send(event):
        state.sent.append(json.loads(event.value.bytes_))

    async def receive():
        return output.pop(0) if output else None

    def closer(name):
        async def close():
            state.closed.append(name)
        return close

    async def await_output():
        return None, SimpleNamespace(receive=receive)

    class Client:
        close = staticmethod(closer("client"))

        def __init__(self, **options):
            state.options = options

        async def invoke_model_with_bidirectional_stream(self, request):
            state.model = request.model_id
            return SimpleNamespace(input_stream=SimpleNamespace(send=send, close=closer("input")),
                                   await_output=await_output, close=closer("stream"))

    modules = {
        "aws_sdk_bedrock_runtime.aio": SimpleNamespace(AsyncBedrockRuntimeClient=Client),
        "aws_sdk_bedrock_runtime.models": SimpleNamespace(
            BidirectionalInputPayloadPart=SimpleNamespace, InvokeModelWithBidirectionalStreamInputChunk=SimpleNamespace,
            InvokeModelWithBidirectionalStreamOperationInput=SimpleNamespace),
        "smithy_http.aio.crt": SimpleNamespace(AWSCRTHTTPClient=lambda: "crt"),
    }
    monkeypatch.setattr(_bedrock_sonic, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    return state


async def test_default_aws_transport(monkeypatch):
    chunk = SimpleNamespace(value=SimpleNamespace(bytes_=json.dumps(ev("audioOutput", content="AQI=")).encode()))
    state = fake_sdk(monkeypatch, [SimpleNamespace(tag="x"), chunk])
    model = create_bedrock(region="eu-north-1").realtime_model("amazon.nova-2-sonic-v1:0")
    session = await model.connect()
    events = [event async for event in session.event_stream()]
    assert [e.type for e in events] == ["realtime-start", "realtime-audio-output", "realtime-end"]
    await session.aclose()
    assert state.options == {"transport": "crt", "region": "eu-north-1"}
    assert names(state.sent)[0] == "sessionStart" and state.closed == ["input", "stream", "client"]
    with pytest.raises(UnsupportedFeatureError):
        await model.create_browser_token()


async def test_missing_aws_transport(monkeypatch):
    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(_bedrock_sonic, "importlib", SimpleNamespace(import_module=missing))
    with pytest.raises(ConfigurationError, match="aws-sdk-bedrock-runtime"):
        await create_bedrock(region="us-east-1").realtime_model(MODEL).connect()
