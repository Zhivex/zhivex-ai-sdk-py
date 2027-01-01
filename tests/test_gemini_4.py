"""Offline protocol contracts for Gemini 4 Developer API and Vertex model routes."""

import json
from unittest.mock import AsyncMock

import pytest

from zhivex_ai import (
    AudioFrame,
    ConfigurationError,
    ModelGenerateInput,
    ReasoningConfig,
    RealtimeSessionConfig,
    ToolExecutionResult,
    UnsupportedFeatureError,
    create_gemini,
    create_text_message,
    create_vertex,
    generate_grounded_text,
    generate_object,
    generate_text,
    stream_object,
    stream_text,
)
from zhivex_ai._http import BufferedResponse
from zhivex_ai.errors import ProviderHTTPError
from tests.test_realtime import FakeRealtimeConnection

NEON = "gemini-4-neon"
ROUTES = [
    (host, model)
    for host in ("gemini", "vertex")
    for model in ("gemini-4-argon", "gemini-4-hydrogen", NEON)
]
ROUTES.extend((host, "gemini-4-carbon") for host in ("gemini", "vertex"))


def client(host, fetch, **options):
    if host == "gemini":
        return create_gemini(api_key="test", fetch=fetch, **options)
    options.setdefault("location", "global")
    return create_vertex(
        project_id="project", access_token="token", fetch=fetch, **options
    )


def json_response(payload):
    return BufferedResponse(200, json.dumps(payload).encode())


def sse(*payloads):
    return BufferedResponse(
        200, b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in payloads)
    )


def segment(text, reason, token=None, *, usage=2):
    candidate = {"content": {"parts": [{"text": text}]}, "finishReason": reason}
    if token is not None:
        candidate["continuationToken"] = token
    return {
        "candidates": [candidate],
        "usageMetadata": {
            "promptTokenCount": usage,
            "candidatesTokenCount": 1,
            "totalTokenCount": usage + 1,
        },
    }


@pytest.mark.parametrize(("host", "model"), ROUTES)
async def test_generation_objects_streaming_and_model_specific_options(host, model):
    fetch = AsyncMock(
        side_effect=[
            json_response(segment('{"value":"ok"}', "STOP")),
            sse(segment("answer", "STOP")),
        ]
    )
    provider = client(host, fetch)
    language_model = provider(model)
    assert not language_model.capabilities.embeddings
    assert language_model.capabilities.parallel_tool_calls == (model == NEON)
    effort = "xhigh" if model in {NEON, "gemini-4-hydrogen"} else "high"
    expected = effort.upper() if model == NEON else effort
    result = await generate_object(
        model=language_model,
        schema=dict,
        prompt="question",
        reasoning=ReasoningConfig(effort=effort),
    )
    assert result.object == {"value": "ok"}
    output = await stream_text(
        model=language_model,
        prompt="question",
        reasoning=ReasoningConfig(effort=effort),
    ).collect()
    assert (output.text, output.finish_reason, output.usage.total_tokens) == (
        "answer",
        "stop",
        3,
    )
    first, second = fetch.await_args_list
    assert (
        "generateContent" in first.args[0] and "streamGenerateContent" in second.args[0]
    )
    assert model in first.args[0]
    assert (
        first.kwargs["json_body"]["generationConfig"]["responseMimeType"]
        == "application/json"
    )
    assert second.kwargs["json_body"]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": expected
    }
    native = provider.native.language_model(model)
    messages = [create_text_message("user", "test")]
    invalid = [
        {"reasoning": ReasoningConfig(effort="minimal")},
        {"reasoning": ReasoningConfig(budget_tokens=4)},
        {"temperature": 0.5},
        {"provider_options": {"generationConfig": {"presencePenalty": 1}}},
        {"messages": [create_text_message("assistant", "partial")]},
    ]
    if model != "gemini-4-argon":
        invalid.append({"provider_options": {"cached_content": "cachedContents/demo"}})
    for operation in (native.generate, native.stream):
        for controls in invalid:
            with pytest.raises(UnsupportedFeatureError):
                await operation(
                    ModelGenerateInput(**{"messages": messages, **controls})
                )
    assert fetch.await_count == 2


@pytest.mark.parametrize("host", ["gemini", "vertex"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_neon_continuation_merges_content_and_usage(host, streaming):
    first = segment("hello", "CONTINUATION", "next")
    first["candidates"][0]["content"]["parts"].insert(
        0, {"thought": True, "text": "hidden"}
    )
    first["candidates"][0]["content"]["parts"][1]["thoughtSignature"] = "sig"
    second = segment(" world", "STOP", usage=6)
    fetch = AsyncMock(
        side_effect=[sse(first, {"usageMetadata": first["usageMetadata"]}), sse(second)]
        if streaming
        else [json_response(first), json_response(second)]
    )
    model = client(host, fetch)(NEON)
    options = dict(
        model=model,
        prompt="hello",
        max_tokens=130_000,
        reasoning=ReasoningConfig(effort="xhigh"),
    )
    if streaming:
        stream = stream_text(**options)
        events = [item async for item in stream.event_stream()]
        assert [event.type for event in events] == [
            "text-delta",
            "provider-data",
            "text-delta",
            "finish",
        ]
        assert events[1].data["continuationToken"] == "next"
        assert events[0].provider_metadata == {"thought_signature": "sig"}
        output = await stream.collect()
    else:
        output = await generate_text(**options)
        assert output.messages[-1].parts[0].provider_metadata == {
            "thought_signature": "sig"
        }
    assert (
        output.text,
        output.usage.input_tokens,
        output.usage.output_tokens,
        output.usage.total_tokens,
    ) == ("hello world", 8, 2, 10)
    first_call, second_call = fetch.await_args_list
    assert second_call.kwargs["json_body"] == {
        **first_call.kwargs["json_body"],
        "continuationToken": "next",
    }
    assert (
        "/v1beta1/" in first_call.args[0]
        if host == "vertex"
        else "/v1beta/" in first_call.args[0]
    )


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_neon_stream_preserves_distinct_call_ids_across_frames_and_continuations(host):
    def call(city, **metadata):
        return {"functionCall": {"name": "lookup", "args": {"city": city}, **metadata}}

    def frame(part):
        return {"candidates": [{"content": {"parts": [part]}}]}

    first = frame(call("A"))
    second = frame(call("B"))
    second["candidates"][0].update(finishReason="CONTINUATION", continuationToken="next")
    last = frame(call("C", id="native-id"))
    last["candidates"][0]["finishReason"] = "STOP"
    fetch = AsyncMock(side_effect=[sse(first, second), sse(frame(call("D")), last)])
    model = client(host, fetch)(NEON)
    events = await model.stream(ModelGenerateInput(messages=[create_text_message("user", "lookup")]))
    calls = [event.tool_call async for event in events if event.type == "tool-call"]
    assert [call.id for call in calls] == ["lookup-0", "lookup-1", "lookup-2", "native-id"]


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_neon_grounding_remaps_segments_to_visible_text_and_unique_sources(host):
    first = segment("Sí", "CONTINUATION", "next")
    second = segment("B", "STOP")
    source_a = {"web": {"uri": "https://a.test/"}}
    source_b = {"web": {"uri": "https://b.test/"}}
    entry_point = {"renderedContent": "search"}
    first["candidates"][0]["groundingMetadata"] = {
        "webSearchQueries": ["first"],
        "searchEntryPoint": entry_point,
        "groundingChunks": [source_a],
        "groundingSupports": [{"segment": {"text": "Sí", "startIndex": 0, "endIndex": 3},
                               "groundingChunkIndices": [0]}],
    }
    second["candidates"][0]["content"]["parts"][:0] = [{"thought": True, "text": "hidden"}, {"text": " "}]
    second["candidates"][0]["groundingMetadata"] = {
        "webSearchQueries": ["second"],
        "groundingChunks": [source_b, {}, source_a, source_b],
        "groundingSupports": [{"segment": {"text": "B", "partIndex": 2, "startIndex": 0, "endIndex": 1},
                               "groundingChunkIndices": [0, 1, 3, 2]}],
    }
    fetch = AsyncMock(side_effect=[json_response(first), json_response(second)])
    result = await generate_grounded_text(
        model=client(host, fetch).grounded_language_model(NEON), prompt="question"
    )
    assert result.text == "Sí B"
    assert result.queries == ["first", "second"]
    assert result.search_entry_point == entry_point
    assert [source.url for source in result.sources] == ["https://a.test/", "https://b.test/"]
    assert [support.source_indices for support in result.supports] == [[0], [1, 0]]
    for support in result.supports:
        assert result.text.encode()[support.start_index:support.end_index].decode() == support.segment_text
    assert result.supports[1].provider_metadata["segment"]["startIndex"] == 0


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_neon_invalid_continuation_and_grounding(host):
    broken = segment("part", "CONTINUATION", "same")
    evidence = {
        "groundingChunks": [{"web": {"uri": "https://example.org/", "title": "Source"}}]
    }
    first = segment("first", "CONTINUATION", "next")
    first["candidates"][0]["groundingMetadata"] = evidence
    fetch = AsyncMock(
        side_effect=[
            json_response(broken),
            json_response(broken),
            json_response(first),
            json_response(segment("end", "STOP")),
        ]
    )
    provider = client(host, fetch)
    with pytest.raises(ProviderHTTPError, match="repeated continuation"):
        await generate_text(model=provider(NEON), prompt="question")
    grounded = await generate_grounded_text(
        model=provider.grounded_language_model(NEON), prompt="question"
    )
    assert grounded.text == "firstend"
    assert [source.url for source in grounded.sources] == ["https://example.org/"]
    assert fetch.await_count == 4


@pytest.mark.parametrize("host", ["gemini", "vertex"])
@pytest.mark.parametrize("stored", [True, False])
async def test_neon_interactions_follow_foreground_continuations(host, stored):
    first = {
        "id": "one",
        "status": "requires_continuation",
        "continuation_token": "next",
        "outputs": [{"text": "a"}],
        "usage": {"total_tokens": 2},
    }
    second = {
        "id": "two",
        "status": "completed",
        "outputs": [{"text": "b"}],
        "usage": {"total_tokens": 4},
    }
    fetch = AsyncMock(side_effect=[json_response(first), json_response(second)])
    api = client(host, fetch).interactions()
    result = await api.create({"model": NEON, "input": "question", "store": stored})
    assert result["outputs"] == [{"text": "a"}, {"text": "b"}]
    assert result["usage"]["total_tokens"] == 6
    request = fetch.await_args_list[1].kwargs["json_body"]
    assert request == {
        "model": NEON,
        "store": stored,
        "continuation_token": "next",
        **({"previous_interaction_id": "one"} if stored else {"input": "question"}),
    }
    with pytest.raises(ConfigurationError):
        await api.create(
            {"model": NEON, "input": "q", "background": True, "store": False}
        )
    with pytest.raises(UnsupportedFeatureError):
        await api.create(
            {
                "model": NEON,
                "input": "q",
                "generation_config": {"thinking_level": "minimal"},
            }
        )
    with pytest.raises(UnsupportedFeatureError):
        await client(host, fetch).caches().create({"model": f"models/{NEON}"})
    assert fetch.await_count == 2


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_neon_interactions_stream_one_native_terminal(host):
    def event(status, **extra):
        return {
            "event_type": "interaction.completed",
            "interaction": {"status": status, **extra},
        }

    delta = {"event_type": "step.delta", "delta": {"text": "text"}}
    fetch = AsyncMock(
        side_effect=[
            sse(
                delta,
                event(
                    "requires_continuation",
                    id="one",
                    continuation_token="next",
                    usage={"total_tokens": 2},
                ),
            ),
            sse(delta, event("completed", id="two", usage={"total_tokens": 3})),
        ]
    )
    response = (
        await client(host, fetch)
        .interactions()
        .create({"model": NEON, "input": "question", "stream": True})
    )
    events = [
        json.loads(line[6:])
        async for line in response["stream"].iter_lines()
        if line.startswith("data: ")
    ]
    assert [e["event_type"] for e in events] == [
        "step.delta",
        "step.delta",
        "interaction.completed",
    ]
    assert events[-1]["interaction"]["usage"] == {"total_tokens": 5}
    assert (
        fetch.await_args_list[1].kwargs["json_body"]["previous_interaction_id"] == "one"
    )


async def test_vertex_location_and_version_limits_and_surface_validation():
    fetch = AsyncMock(return_value=json_response(segment("ok", "STOP")))
    regional = client("vertex", fetch, location="us-central1")
    for name in ("gemini-4-carbon", "gemini-4-argon", "gemini-4-hydrogen", NEON):
        with pytest.raises(ConfigurationError, match="location"):
            regional(name)
    for name in ("gemini-4-live", "gemini-4-live-translate"):
        with pytest.raises(UnsupportedFeatureError):
            regional(name)
        with pytest.raises(UnsupportedFeatureError if name == "gemini-4-live" else ConfigurationError):
            regional.realtime_model(name)
    provider = client("vertex", fetch, location="eu", api_version="v1")
    with pytest.raises(ConfigurationError, match="v1beta1"):
        await generate_text(model=provider(NEON), prompt="q", max_tokens=65537)
    assert (await generate_text(model=provider(NEON), prompt="q")).text == "ok"
    assert "/v1/projects/project/locations/eu/" in fetch.await_args.args[0]
    assert fetch.await_count == 1


async def test_live_background_reasoning_waits_for_idle_and_translation_rejects_tools():
    connection = FakeRealtimeConnection(
        [
            {
                "serverContent": {
                    "turnComplete": True,
                    "interactionStatus": "IN_PROGRESS",
                }
            },
            {"serverContent": {"interactionStatus": "IDLE"}},
        ]
    )
    factory = AsyncMock(return_value=connection)
    provider = client("gemini", AsyncMock(), realtime_connection_factory=factory)
    model = provider.realtime_model("gemini-4-live")
    config = RealtimeSessionConfig(
        provider_options={
            "generationConfig": {
                "thinkingConfig": {"thinkingLevel": "high", "includeThoughts": True}
            }
        }
    )
    session = await model.connect(config)
    assert connection.sent[0]["setup"]["generationConfig"] == {
        "responseModalities": ["AUDIO"],
        "thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": True},
    }
    assert [
        e.reason
        async for e in session.event_stream()
        if e.type == "realtime-response-complete"
    ] == ["interaction-idle"]
    await session.aclose()
    translate = provider.realtime_model("gemini-4-live-translate")
    assert not translate.capabilities.realtime_tools
    with pytest.raises(UnsupportedFeatureError):
        await translate.connect()
    other = FakeRealtimeConnection([])
    factory.return_value = other
    session = await translate.connect(
        RealtimeSessionConfig(
            voice="Kore",
            instructions="formal Spanish",
            translation_target_language_code="es",
            translation_echo_target_language=False,
        )
    )
    setup = other.sent[0]["setup"]
    assert setup["generationConfig"]["translationConfig"] == {
        "targetLanguageCode": "es",
        "echoTargetLanguage": False,
    }
    assert setup["systemInstruction"]["parts"] == [{"text": "formal Spanish"}]
    with pytest.raises(UnsupportedFeatureError):
        await session.send_text("hola")
    with pytest.raises(UnsupportedFeatureError):
        await session.send_tool_result(
            ToolExecutionResult(tool_call_id="a", tool_name="lookup", is_error=False)
        )
    await session.send_audio(
        AudioFrame(data=b"sound", media_type="audio/pcm;rate=16000")
    )
    await session.aclose()


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_neon_closing_partial_stream_closes_segment_and_prevents_next_request(
    host,
):
    class WatchedResponse(BufferedResponse):
        closed = False

        async def iter_lines(self):
            try:
                async for line in super().iter_lines():
                    yield line
            finally:
                self.closed = True

    response = WatchedResponse(
        200, sse(segment("partial", "CONTINUATION", "next")).body_bytes
    )
    fetch = AsyncMock(return_value=response)
    stream = (
        await client(host, fetch)
        .native.language_model(NEON)
        .stream(ModelGenerateInput(messages=[create_text_message("user", "question")]))
    )
    assert (await anext(stream)).text_delta == "partial"
    await stream.aclose()
    assert response.closed
    assert fetch.await_count == 1


@pytest.mark.parametrize(("host", "model"), ROUTES)
async def test_gemini_4_interactions_and_grounding_per_host(host, model):
    fetch = AsyncMock(
        side_effect=[
            json_response({"id": "test", "status": "in_progress"}),
            json_response(segment("grounded", "STOP")),
        ]
    )
    provider = client(host, fetch)
    effort = "xhigh" if model in {NEON, "gemini-4-hydrogen"} else "low"
    payload = {
        "model": model,
        "input": "test",
        "background": True,
        "generation_config": {"thinking_level": effort},
    }
    assert (await provider.interactions().create(payload))["status"] == "in_progress"
    assert fetch.await_args.kwargs["json_body"] == payload
    result = await generate_grounded_text(
        model=provider.grounded_language_model(model),
        prompt="test",
        reasoning=ReasoningConfig(effort=effort),
    )
    assert result.text == "grounded"
    assert fetch.await_args.kwargs["json_body"]["tools"] == [{"googleSearch": {}}]
    assert fetch.await_args.kwargs["json_body"]["generationConfig"][
        "thinkingConfig"
    ] == {"thinkingLevel": effort.upper() if model == NEON else effort}
    if model != "gemini-4-argon":
        with pytest.raises(UnsupportedFeatureError, match="implicit caching"):
            await provider.caches().create({"model": model})
    with pytest.raises(UnsupportedFeatureError):
        provider.embedding_model(model)
    assert fetch.await_count == 2


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_neon_inline_files_and_parallel_tool_history_roundtrip(host):
    from zhivex_ai import (
        FilePart,
        ModelMessage,
        TextPart,
        ToolCall,
        tool_call_part,
        tool_result_part,
    )

    fetch = AsyncMock(return_value=json_response(segment("answer", "STOP")))
    model = client(host, fetch).native.language_model(NEON)
    messages = [
        ModelMessage(
            role="user",
            parts=[
                FilePart(media_type="text/plain", data="data:text/plain;base64,YQ==")
            ],
        ),
        ModelMessage(
            role="assistant",
            parts=[
                TextPart(
                    text="Checking", provider_metadata={"thought_signature": "sig"}
                ),
                tool_call_part(
                    tool_call=ToolCall(
                        id="1",
                        name="lookup",
                        input={},
                        provider_metadata={"thought_signature": "tool"},
                    )
                ),
                tool_call_part(tool_call=ToolCall(id="2", name="lookup", input={})),
            ],
        ),
        *[
            ModelMessage(
                role="tool",
                parts=[
                    tool_result_part(
                        tool_result=ToolExecutionResult(
                            tool_call_id=key,
                            tool_name="lookup",
                            output="ok",
                            is_error=False,
                        )
                    )
                ],
            )
            for key in ("1", "2")
        ],
    ]
    assert (
        await model.generate(ModelGenerateInput(messages=messages))
    ).text == "answer"
    contents = fetch.await_args.kwargs["json_body"]["contents"]
    assert [turn["role"] for turn in contents] == ["user", "model", "user"]
    assert contents[0]["parts"][0]["inlineData"]["data"] == "YQ=="
    assert [part.get("thoughtSignature") for part in contents[1]["parts"]] == [
        "sig",
        "tool",
        None,
    ]
    assert [part["functionResponse"]["id"] for part in contents[2]["parts"]] == [
        "1",
        "2",
    ]


@pytest.mark.parametrize(("host", "model"), ROUTES)
async def test_stream_object_preserves_schema_and_joins_json_across_segments(
    host, model
):
    if model == NEON:
        responses = [
            sse(segment('{"value":', "CONTINUATION", "next")),
            sse(segment('"ok"}', "STOP")),
        ]
    else:
        responses = [sse(segment('{"value":"ok"}', "STOP"))]
    fetch = AsyncMock(side_effect=responses)
    result = await stream_object(
        model=client(host, fetch)(model), prompt="value", schema=dict, mode="native"
    ).collect()
    assert result.object == {"value": "ok"}
    for request in fetch.await_args_list:
        assert (
            request.kwargs["json_body"]["generationConfig"]["responseMimeType"]
            == "application/json"
        )
