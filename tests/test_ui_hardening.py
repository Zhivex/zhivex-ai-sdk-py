from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from tests.contracts.test_tier1_provider_contracts import _contract_cases, _fake_fetch
from zhivex_ai import (
    HTTPTransport,
    ModelMessage,
    ParseError,
    ProviderHTTPError,
    UIMessage,
    ValidationError,
    collect_ui_message,
    create_text_message,
    deserialize_ui_message,
    deserialize_ui_message_chunk,
    from_ui_message,
    from_ui_messages,
    generate_text,
    parse_ui_message_request,
    serialize_ui_message,
    stream_sse,
    stream_text,
    to_ui_message,
    to_ui_message_stream,
    to_ui_message_stream_response,
    tool,
)
from zhivex_ai._http import BufferedResponse, StreamingResponse, _split_lines
from zhivex_ai.agent_evaluation import create_mock_language_model
from zhivex_ai.types import (
    CodeExecutionResultPart,
    FilePart,
    GeneratedCodePart,
    GenerateResult,
    ImagePart,
    ProviderDataPart,
    StreamErrorEvent,
    StreamFinishEvent,
    StreamToolCallEvent,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolExecutionError,
    ToolExecutionResult,
    ToolResultPart,
)


def _request(body: str, content_type: str = "application/x-ndjson"):
    async def text() -> str:
        return body

    return SimpleNamespace(headers={"content-type": content_type}, text=text)


def _message(**overrides) -> dict:
    return {"id": "m1", "role": "user", "parts": [{"type": "text", "text": "hi"}], **overrides}


def _both_encodings(payload: dict) -> list:
    return [json.dumps([payload]), _request(json.dumps(payload))]


@pytest.mark.parametrize("role", ["system", "developer", "", None, ["user"]])
async def test_inbound_ui_messages_reject_disallowed_roles(role) -> None:
    payload = _message(role=role)
    for request in _both_encodings(payload):
        with pytest.raises(ParseError):
            await parse_ui_message_request(request)
    with pytest.raises(ParseError):
        deserialize_ui_message(json.dumps(payload))
    with pytest.raises(ValidationError):
        from_ui_message(UIMessage(id="m1", role=role, parts=[]))
    with pytest.raises(ValidationError):
        from_ui_messages([UIMessage(id="m1", role=role, parts=[])])


async def test_allowed_roles_can_widen_or_narrow_the_default() -> None:
    trusted = ["system", "user"]
    for request in _both_encodings(_message(role="system")):
        parsed = await parse_ui_message_request(request, allowed_roles=iter(trusted))
        assert from_ui_messages(parsed, allowed_roles=iter(trusted))[0].role == "system"
    with pytest.raises(ParseError):
        await parse_ui_message_request(json.dumps([_message(role="assistant")]), allowed_roles=["user"])
    for invalid in ("user", ["admin"]):
        with pytest.raises(ValidationError):
            await parse_ui_message_request("[]", allowed_roles=invalid)


@pytest.mark.parametrize(
    "body",
    ["{", "null", "3", "{}", "[1]", b"\xff", "[" * 100_000, '["{}"]'],
)
async def test_malformed_request_bodies_raise_parse_error(body) -> None:
    with pytest.raises(ParseError):
        await parse_ui_message_request(body)


@pytest.mark.parametrize(
    "payload",
    [
        {"role": "user"},
        {"id": "m1"},
        _message(id=1),
        _message(parts=None),
        _message(parts=[None]),
        _message(parts=[{}]),
        _message(parts=[{"type": "unknown"}]),
        _message(parts=[{"type": "text", "text": 5}]),
        _message(parts=[{"type": "text", "provider_metadata": "x"}]),
        _message(parts=[{"type": "image", "media_type": 5}]),
        _message(parts=[{"type": "file", "document_content": "x"}]),
        _message(parts=[{"type": "file", "cache_control": "x"}]),
        _message(parts=[{"type": "tool-call"}]),
        _message(parts=[{"type": "tool-call", "tool_call": []}]),
        _message(parts=[{"type": "tool-result", "tool_result": {"tool_call_id": "1", "tool_name": "t", "error": "x"}}]),
        _message(parts=[{"type": "tool-result", "tool_result": {"tool_call_id": "1", "tool_name": "t", "is_error": "no"}}]),
    ],
)
async def test_malformed_messages_raise_parse_error(payload) -> None:
    for request in _both_encodings(payload):
        with pytest.raises(ParseError):
            await parse_ui_message_request(request)


@pytest.mark.parametrize(
    "body",
    [
        "nope",
        "[]",
        "{}",
        '{"type": "text-delta"}',
        '{"type": "text-delta", "message_id": "m", "role": "system"}',
        '{"type": "error", "message_id": "m", "error": "x"}',
        '{"type": "finish", "message_id": "m", "usage": 3}',
        '{"type": "other"}',
    ],
)
def test_malformed_chunks_raise_parse_error(body) -> None:
    with pytest.raises(ParseError):
        deserialize_ui_message_chunk(body)


async def test_every_part_type_round_trips() -> None:
    message = UIMessage(
        id="m1",
        role="assistant",
        parts=[
            TextPart(text="a", provider_metadata={"k": 1}),
            ImagePart(image="data:image/png;base64,AA==", media_type="image/png"),
            FilePart(url="https://example.com/a.pdf", citations_enabled=True, cache_control={"type": "ephemeral"}),
            ProviderDataPart(provider="openai", data={"response_id": "r"}),
            ToolCallPart(tool_call=ToolCall(id="c", name="t", input={"a": 1})),
            ToolResultPart(tool_result=ToolExecutionResult("c", "t", error=ToolExecutionError("bad"), is_error=True)),
            GeneratedCodePart(code="1"),
            CodeExecutionResultPart(output="1", outcome="ok"),
        ],
    )
    assert await parse_ui_message_request(f"[{serialize_ui_message(message)}]") == [message]


async def _error_chunk(error, **options):
    async def source():
        yield StreamErrorEvent(error=error)

    return [chunk async for chunk in to_ui_message_stream(source(), **options)][0]


async def test_stream_errors_are_hidden_unless_mapped() -> None:
    error = ProviderHTTPError("upstream failed", 401, response_body="internal detail")
    assert (await _error_chunk(error)).error.message == "An error occurred while generating the response."
    assert (await _error_chunk(error, error_mapper=lambda e: f"status {e.status}")).error.message == "status 401"

    async def mapped(_):
        return "try later"

    assert (await _error_chunk(error, error_mapper=mapped)).error.message == "try later"
    broken = await _error_chunk(error, error_mapper=lambda e: 1 / 0)
    assert broken.error.message == "An error occurred while generating the response."


@pytest.mark.parametrize("case", _contract_cases(), ids=lambda case: case.provider_name)
async def test_provider_error_bodies_do_not_reach_ui_clients(case) -> None:
    async def fetch(url, **kwargs):
        return BufferedResponse(401, b'{"error": {"message": "internal detail"}}')

    model = case.create_provider(fetch)(case.model_id)
    async with stream_text(model=model, prompt="hi", max_retries=0) as result:
        body = b"".join([chunk async for chunk in to_ui_message_stream_response(result).body])
    assert b"event: error" in body
    assert b"internal detail" not in body


@pytest.mark.parametrize("case", _contract_cases(), ids=lambda case: case.provider_name)
async def test_multi_turn_ui_history_reaches_each_provider(case) -> None:
    requests: list = []
    model = case.create_provider(_fake_fetch(case, requests))(case.model_id)
    history = [to_ui_message(create_text_message("user", "first-turn"))]
    for turn in range(2):
        parsed = await parse_ui_message_request(f"[{','.join(map(serialize_ui_message, history))}]")
        result = await generate_text(model=model, messages=from_ui_messages(parsed), system="server rules")
        history += [collect_ui_message(result), to_ui_message(create_text_message("user", f"next-{turn}"))]
    sent = json.dumps(requests[-1]["json"])
    assert "first-turn" in sent and "next-0" in sent and "contract ok" in sent


def _tool_turn() -> GenerateResult:
    call = ToolCallPart(tool_call=ToolCall(id="c1", name="lookup", input={}))
    return GenerateResult(messages=[ModelMessage(role="assistant", parts=[call])], finish_reason="tool-calls")


async def test_collect_ui_message_skips_trailing_tool_results() -> None:
    tools = {"lookup": tool(name="lookup", schema={"type": "object"}, execute=lambda _: {"ok": True})}
    result = await generate_text(model=create_mock_language_model(responses=[_tool_turn()]), prompt="hi", tools=tools)
    assert result.messages[-1].role == "tool"
    collected = collect_ui_message(result, "m1")
    assert (collected.id, collected.role, collected.parts[0].type) == ("m1", "assistant", "tool-call")

    events = [StreamToolCallEvent(tool_call=ToolCall(id="c1", name="lookup", input={})), StreamFinishEvent(finish_reason="tool-calls")]
    async with stream_text(model=create_mock_language_model(stream_events=[events]), prompt="hi", tools=tools) as stream:
        assert collect_ui_message(await stream.collect()).role == "assistant"

    empty = SimpleNamespace(messages=[create_text_message("assistant", "old"), create_text_message("user", "new")])
    assert collect_ui_message(empty).parts == []
    assert collect_ui_message(SimpleNamespace(messages=[])).parts == []


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", []), ("\n", [""]), ("a\nb", ["a", "b"]), ("a\r\n\r\nb\r", ["a", "", "b"]), ("a\rb\n\n", ["a", "b", ""])],
)
async def test_line_splitting_matches_across_chunk_boundaries(text, expected) -> None:
    assert _split_lines(text) == expected
    raw = text.encode()
    for size in (1, 2, 100):
        response = StreamingResponse(httpx.Response(200, stream=_Chunks([raw[i:i + size] for i in range(0, len(raw), size)])))
        assert [line async for line in response.iter_lines()] == expected


async def test_split_crlf_keeps_the_following_blank_line() -> None:
    chunks = [b"data: 1\r", b"\n", b"\n", b"data: 2\n\n"]
    response = StreamingResponse(httpx.Response(200, stream=_Chunks(chunks)))
    assert [event["data"] async for event in stream_sse(response)] == ["1", "2"]


SEPARATORS = "a\u2028b\u2029c\x85d"


async def test_unicode_separators_stay_inside_sse_and_ndjson() -> None:
    data = json.dumps({"text": SEPARATORS}, ensure_ascii=False)
    raw = f"data: {data}\n\n".encode()
    streamed = StreamingResponse(httpx.Response(200, stream=_Chunks([raw[i:i + 1] for i in range(len(raw))])))
    for response in (streamed, streamed, BufferedResponse(200, raw)):
        events = [event async for event in stream_sse(response)]
        assert json.loads(events[0]["data"]) == {"text": SEPARATORS}

    line = json.dumps(_message(parts=[{"type": "text", "text": SEPARATORS}]), ensure_ascii=False)
    parsed = await parse_ui_message_request(_request(f"{line}\r\n{line}\n"))
    assert [message.parts[0].text for message in parsed] == [SEPARATORS, SEPARATORS]


@pytest.mark.parametrize("case", _contract_cases(), ids=lambda case: case.provider_name)
async def test_provider_streams_keep_unicode_separators(case) -> None:
    fake = _fake_fetch(case, [])

    async def handler(request: httpx.Request) -> httpx.Response:
        fixture = await fake(str(request.url), headers={}, stream=True)
        body = fixture.body_text.replace("contract", "con\u2028tract")
        return httpx.Response(200, stream=_Chunks([body.encode()]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = case.create_provider(HTTPTransport(client=client))(case.model_id)
        async with stream_text(model=model, prompt="hi") as stream:
            assert (await stream.collect()).text == "con\u2028tract ok"
