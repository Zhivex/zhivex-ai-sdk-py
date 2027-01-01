"""Offline contracts for DeepSeek Responses and the standalone tools APIs."""

import asyncio
import json

import pytest

from tests.media_fakes import FakeConnector, FakeHTTP, FakeSocket, b64
from zhivex_ai import (
    AudioInput, ImagePart, ModelMessage, ParseError, ProviderDataPart, ProviderHTTPError, ReasoningConfig, TextPart,
    ToolChoiceName, UnsupportedFeatureError, ValidationError, create_deepseek, generate_object, generate_text, hosted_tool,
    stream_text, tool, user,
)
from zhivex_ai.experimental.media import deepseek_tools
from zhivex_ai.providers._deepseek_responses import _content
from zhivex_ai.providers.deepseek import DeepSeekChatLanguageModel

API = "https://api.deepseek.com"
USAGE = {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 5,
         "output_tokens_details": {"reasoning_tokens": 2}, "total_tokens": 15}
SEARCH = {"type": "web_search_call", "id": "w1", "status": "completed", "signature": "sig"}
CALL = {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": '{"q": 1}'}
TOOLS = {"lookup": tool(name="lookup", schema={"type": "object"}, execute=lambda _: {"a": 1})}


def answer(text="Hello", *extra, status="completed", **fields):
    output = [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "think"}]}, *extra,
              {"type": "message", "content": [{"type": "output_text", "text": text, "annotations": [{"u": 1}]}]}]
    return {"id": "r1", "status": status, "output": output, "usage": USAGE, **fields}


def sse(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def deepseek(*responses, **kwargs):
    http = FakeHTTP(*responses)
    return create_deepseek(api_key="secret", fetch=http, **{"api_mode": "responses", **kwargs}), http


async def test_responses_multi_turn_with_tools():
    provider, http = deepseek({"status": "completed", "output": [answer()["output"][0], CALL]}, answer())
    result = await generate_text(model=provider("deepseek-flash"), prompt="Hi", tools=TOOLS, max_steps=2,
                                 max_tokens=50, reasoning=ReasoningConfig(effort="low"))
    assert result.text == "Hello" and result.finish_reason == "stop"
    first, second = (call["json"] for call in http.calls)
    assert http.last["url"] == API + "/responses"
    assert first["max_output_tokens"] == 50 and first["reasoning"] == {"effort": "low"}
    assert first["tools"] == [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}]
    assert [item["type"] for item in second["input"]] == [
        "message", "reasoning", "function_call", "function_call_output"]
    assert second["input"][1]["content"] == [{"type": "reasoning_text", "text": "think"}]
    assert second["input"][3] == {"type": "function_call_output", "call_id": "c1", "output": '{"a": 1}'}


async def test_responses_options_and_history():
    provider, http = deepseek(*[answer(title="T")] * 6)
    model = provider.native("deepseek-flash")
    result = await generate_text(model=model, prompt="Hi", temperature=0.5,
                                 provider_options={"user_id": "u", "store": False, "title": {"enabled": True}})
    assert http.last["json"]["reasoning"] == {"effort": "none"} and http.last["json"]["user"] == "u"
    assert result.usage.cached_input_tokens == 4 and result.usage.reasoning_tokens == 2
    data = [part.data for part in result.messages[-1].parts if isinstance(part, ProviderDataPart)]
    assert {"title": "T"} in data and {"annotations": [{"u": 1}]} in data
    history = [ModelMessage("assistant", [ProviderDataPart(provider="deepseek", data={"web_search_call": SEARCH})]),
               ModelMessage("assistant", [TextPart("a"), ProviderDataPart(provider="deepseek",
                                                                          data={"web_search_call": SEARCH})]),
               ModelMessage("user", [TextPart("b"), ImagePart(image="https://x.test/a.png")])]
    await generate_text(model=model, messages=history, provider_options={"reasoning": {"effort": "high"}})
    assert [item["type"] for item in http.last["json"]["input"]] == [
        "web_search_call", "web_search_call", "message", "message"]
    assert http.last["json"]["input"][-1]["content"][1] == {"type": "input_image", "image_url": "https://x.test/a.png"}
    assert http.last["json"]["reasoning"] == {"effort": "high"}
    await generate_text(model=model, prompt="Hi", tools=TOOLS, tool_choice="required",
                        provider_options={"reasoning": {"effort": "none"}})
    assert http.last["json"]["tool_choice"] == "required"
    await generate_text(model=model, prompt="Hi", tools=TOOLS, tool_choice=ToolChoiceName(tool_name="lookup"))
    assert http.last["json"]["tool_choice"] == {"type": "function", "name": "lookup"}
    pro = provider.native("deepseek-v4-pro")
    await generate_text(model=pro, prompt="Hi", tools={"s": hosted_tool(name="s", type="web_search")})
    assert http.last["json"]["tools"] == [{"type": "web_search"}]
    web = hosted_tool(name="s", provider="deepseek", type="deepseek_web_search")
    await generate_text(model=model, prompt="Hi", tools={"s": web})
    assert http.last["json"]["tools"] == [{"type": "deepseek_web_search"}]


async def test_responses_structured_output_and_failures():
    failed = {"status": "failed", "error": {"code": "server_error"}}
    provider, http = deepseek(answer('{"a": 1}'), failed, answer(status="incomplete",
                                                                 incomplete_details={"reason": "max_output_tokens"}))
    model = provider("deepseek-flash")
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    result = await generate_object(model=model, schema=schema, prompt="Hi")
    assert result.object == {"a": 1}
    assert http.last["json"]["text"]["format"]["type"] == "json_schema"
    assert len(http.last["json"]["input"]) == 1
    result = await generate_text(model=model, prompt="Hi", max_retries=1, retry_backoff_ms=1)
    assert result.finish_reason == "length"


async def test_responses_rejections():
    provider, http = deepseek()
    model = provider.native("deepseek-flash")
    strict = {"t": tool(name="t", schema={"type": "object"}, execute=lambda _: 1, strict=True)}
    prefix = ModelMessage("assistant", [TextPart("a"), ProviderDataPart(provider="deepseek", data={"prefix": True})])
    for kwargs, error in (
        ({"provider_options": {"previous_response_id": "r"}}, UnsupportedFeatureError),
        ({"provider_options": {"store": True}}, UnsupportedFeatureError),
        ({"provider_options": {"stop": ["x"]}}, UnsupportedFeatureError),
        ({"provider_options": {"input": "x"}}, ValidationError),
        ({"provider_options": {"reasoning": {}}, "reasoning": ReasoningConfig(effort="low")}, ValidationError),
        ({"tools": strict}, UnsupportedFeatureError),
        ({"tools": {"s": hosted_tool(name="s", type="web_search")}}, UnsupportedFeatureError),
    ):
        with pytest.raises(error):
            await generate_text(model=model, prompt="Hi", **kwargs)
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=model, messages=[user("Hi"), prefix])
    with pytest.raises(ValidationError):
        await generate_object(model=model, schema={"type": "object"}, prompt="Hi", provider_options={"text": {}})
    with pytest.raises(ValidationError):
        create_deepseek(api_key="k", api_mode="other")
    assert not http.calls
    assert _content([{"type": "file", "file_id": "f"}, {"type": "image_url", "image_url": {"url": "u", "detail": "low"}}]) == [
        {"type": "input_file", "file_id": "f"}, {"type": "input_image", "image_url": "u", "detail": "low"}]
    with pytest.raises(UnsupportedFeatureError):
        _content([{"type": "other"}])


async def test_responses_stream():
    provider, http = deepseek(
        sse({"type": "response.reasoning_text.delta", "delta": "think"},
            {"type": "response.output_text.delta", "delta": "Hello"},
            {"type": "response.completed", "response": answer("Hello", SEARCH)}),
        sse({"type": "response.completed", "response": {"status": "completed", "output": [CALL]}}),
        sse({"type": "response.output_text.delta", "delta": "Hello"},
            {"type": "response.completed", "response": answer()}),
        sse({"type": "response.failed", "response": {"status": "failed"}}),
        sse({"type": "response.created"}),
    )
    model = provider("deepseek-flash")
    result = await stream_text(model=model, prompt="Hi").collect()
    assert http.last["json"]["stream"] is True and result.text == "Hello"
    data = [part.data for part in result.messages[-1].parts if isinstance(part, ProviderDataPart)]
    assert data.count({"reasoning_content": "think"}) == 1 and {"web_search_call": SEARCH} in data
    result = await stream_text(model=model, prompt="Hi", tools=TOOLS, max_steps=2).collect()
    assert result.text == "Hello" and http.last["json"]["input"][-1]["type"] == "function_call_output"
    assert (await stream_text(model=model, prompt="Hi").collect()).finish_reason == "error"
    with pytest.raises(ParseError):
        await stream_text(model=model, prompt="Hi").collect()


async def test_raw_responses_client():
    provider, http = deepseek(answer(), api_mode="chat", base_url=API + "/beta")
    assert isinstance(provider.native("deepseek-flash"), DeepSeekChatLanguageModel)
    client = provider.responses()
    assert (await client.create({"model": "deepseek-flash", "input": "Hi"}))["id"] == "r1"
    assert http.last["url"] == API + "/responses"
    for call in (client.retrieve("r1"), client.create_background({}), client.create({"stream": True})):
        with pytest.raises(UnsupportedFeatureError):
            await call


def tools_client(*responses, **kwargs):
    provider, http = deepseek(*responses, **{"api_mode": "chat", **kwargs})
    return deepseek_tools(provider), http


async def test_search_and_fetch():
    client, http = tools_client({"type": "text", "results": [{"url": "u"}]}, {"results": []}, {"results": []}, {},
                                {"title": "T", "content": "# C"}, {}, base_url=API + "/v1")
    result = await client.search("q", count=5, original_question="why", need_content=True)
    assert http.last["url"] == API + "/v1/tools/search" and result.results == [{"url": "u"}]
    assert http.last["json"] == {"type": "text", "query": "q", "count": 5, "ori_question": "why", "need_content": True}
    result = await client.search(image=b"img", region={"x_min": 0.1})
    assert result.type == "image_to_image"
    assert http.last["json"] == {"type": "image_to_image", "image": {"base64": b64(b"img"), "region": {"x_min": 0.1}}}
    await client.search("q", image="https://x.test/a.png")
    assert http.last["json"]["image"] == {"url": "https://x.test/a.png"}
    with pytest.raises(ParseError):
        await client.search("q")
    for kwargs in ({}, {"query": "q", "type": "x"}, {"query": "q", "count": 51}, {"query": "q", "region": {}},
                   {"query": "q", "type": "image_to_image"}):
        with pytest.raises(ValidationError):
            await client.search(**kwargs)
    page = await client.fetch("https://x.test")
    assert (page.title, page.content) == ("T", "# C") and http.last["json"] == {"url": "https://x.test"}
    with pytest.raises(ParseError):
        await client.fetch("https://x.test")


async def test_ocr_and_audio():
    client, http = tools_client(
        b'\n\n{"id": "o1", "pages": [{"index": 0, "text": "a", "finish_reason": "stop"}, {"index": 1, "text": "b"}]}',
        {"error": {"message": "OCR did not finish in time"}}, {}, {"text": "hi", "duration_ms": 10}, {}, b"WAV", b"")
    result = await client.ocr(b"%PDF", filename="a.pdf")
    assert result.text == "a\n\nb" and result.pages[0].finish_reason == "stop"
    assert http.last["body"] == {"data": {"purpose": "text_recognition"},
                                 "files": {"file": ("a.pdf", b"%PDF", "application/pdf")}}
    with pytest.raises(ProviderHTTPError):
        await client.ocr(b"%PDF", filename="a.pdf")
    with pytest.raises(ParseError):
        await client.ocr(b"%PDF", filename="a.pdf")
    with pytest.raises(ValidationError):
        await client.ocr(b"x", filename="a", purpose="other")
    audio = AudioInput(b"RIFF", "audio/wav")
    assert (await client.transcribe(audio)).text == "hi"
    assert http.last["url"] == API + "/v1/tools/asr"
    with pytest.raises(ParseError):
        await client.transcribe(audio)
    with pytest.raises(ValidationError):
        await client.transcribe(AudioInput(bytes(8 * 1024 * 1024 + 1), "audio/wav"))
    speech = await client.generate_speech("Hi", voice="tide", filter_markdown=False)
    assert (speech.audio, speech.media_type) == (b"WAV", "audio/wav")
    assert http.last["json"] == {"text": "Hi", "voice_id": "tide", "format": "wav", "filter_markdown": False}
    with pytest.raises(ParseError):
        await client.generate_speech("Hi")
    with pytest.raises(UnsupportedFeatureError):
        await client.generate_speech("Hi", format="mp3")


class SpeechSocket(FakeSocket):
    def __init__(self, *end):
        super().__init__(on_send=lambda sent: end if sent["event"] == "finish_text" else ())

    async def recv(self):
        return await self.recv_json()


async def test_stream_speech():
    def finish(code):
        return json.dumps({"event": "finish", "code": code})

    good = SpeechSocket(b"ab", b"cd", finish("success"))
    connector = FakeConnector(good, SpeechSocket(finish("content_filter")), SpeechSocket("nope"), SpeechSocket("[]"),
                              FakeSocket(), SpeechSocket())
    client, _ = tools_client(realtime_connection_factory=connector)

    async def chunks(fail=False):
        yield "Hel"
        await asyncio.sleep(0)
        if fail:
            raise RuntimeError("source failed")
        yield "lo"

    async def run(text, **kwargs):
        async with asyncio.timeout(2):
            return [chunk async for chunk in client.stream_speech(text, **kwargs)]

    assert await run(chunks(), voice="tide", filter_markdown=True) == [b"ab", b"cd"]
    assert connector.calls[0] == ("wss://api.deepseek.com/v1/tools/tts?voice_id=tide&format=pcm&filter_markdown=true",
                                  {"authorization": "Bearer secret"})
    assert [e.get("text") for e in good.sent] == ["Hel", "lo", None] and good.closed
    for text, error in (("Hi", ProviderHTTPError), (["Hi"], ParseError), ("Hi", ParseError),
                        ("Hi", UnsupportedFeatureError), (chunks(fail=True), RuntimeError)):
        with pytest.raises(error):
            await run(text)
    with pytest.raises(UnsupportedFeatureError):
        await run("Hi", format="wav")
