"""Offline wire contracts for the 0.32 model refresh."""

from unittest.mock import AsyncMock

import pytest

from zhivex_ai import (
    ImagePart,
    ReasoningConfig,
    UnsupportedFeatureError,
    create_kimi,
    generate_text,
    user,
)
from zhivex_ai.catalog import default_model_catalog
from tests.test_gemini_4 import client, json_response, segment


@pytest.mark.parametrize("model_id", ["kimi-k3.1-pro", "kimi-k3.1-pro-highspeed"])
async def test_kimi_pro_uses_k3_wire_format(model_id):
    fetch = AsyncMock(
        return_value=json_response(
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        )
    )
    model = create_kimi(api_key="test", fetch=fetch)(model_id)
    assert (
        default_model_catalog.find("kimi", model_id).context_window_tokens == 1_048_576
    )
    result = await generate_text(
        model=model,
        messages=[user([ImagePart(image="data:image/png;base64,AAAA")])],
        reasoning=ReasoningConfig(effort="high"),
    )
    assert result.text == "ok"
    body = fetch.await_args.kwargs["json_body"]
    assert body["model"] == model_id
    assert body["reasoning_effort"] == "high" and "thinking" not in body
    assert body["messages"][0]["content"][0]["type"] == "image_url"
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(
            model=model, prompt="test", reasoning=ReasoningConfig(effort="none")
        )
    fetch.assert_awaited_once()


@pytest.mark.parametrize("host", ["vertex", "gemini"])
async def test_carbon_continuation(host):
    fetch = AsyncMock(
        side_effect=[
            json_response(segment("a", "CONTINUATION", "next")),
            json_response(segment("b", "STOP")),
        ]
    )
    model = client(host, fetch)("gemini-4-carbon")
    result = await generate_text(model=model, prompt="q", max_tokens=100_000)
    assert result.text == "ab"
    assert fetch.await_args.kwargs["json_body"]["continuationToken"] == "next"


@pytest.mark.parametrize("model_id", ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"])
async def test_azure_responses_deployments(model_id):
    from zhivex_ai import create_azure_openai

    fetch = AsyncMock(
        return_value=json_response(
            {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
            }
        )
    )
    provider = create_azure_openai(
        api_key="test", endpoint="https://unit.openai.azure.com", fetch=fetch
    )
    result = await generate_text(
        model=provider(model_id),
        prompt="test",
        reasoning=ReasoningConfig(effort="high"),
    )
    assert result.text == "ok"
    assert fetch.await_args.args[0].endswith("/openai/v1/responses")
    body = fetch.await_args.kwargs["json_body"]
    assert (body["model"], body["reasoning"]) == (model_id, {"effort": "high"})
    with pytest.raises(UnsupportedFeatureError):
        await provider.native.responses().create(
            {
                "model": model_id,
                "input": [{"role": "user", "content": [{"type": "input_audio"}]}],
            }
        )
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(model=provider(model_id), prompt="test", temperature=0.1)
    fetch.assert_awaited_once()
    assert default_model_catalog.find("azure-openai", model_id).pricing is None
    fetch.return_value = json_response(
        {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    )
    result = await generate_text(
        model=provider.native.language_model(model_id),
        prompt="a",
        provider_options={"api_mode": "chat"},
    )
    assert result.text == "ok"
    assert fetch.await_args.args[0].endswith("/openai/v1/chat/completions")
    assert fetch.await_args.kwargs["headers"]["api-key"] == "test"


@pytest.mark.parametrize("model_id", ["claude-fable-5-2", "claude-mythos-5-2"])
async def test_claude_52_adaptive_and_hosted_tools(model_id):
    from zhivex_ai import create_anthropic

    fetch = AsyncMock(
        return_value=json_response(
            {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
        )
    )
    provider = create_anthropic(api_key="test", fetch=fetch)
    assert (
        await generate_text(
            model=provider(model_id),
            prompt="test",
            reasoning=ReasoningConfig(effort="high"),
        )
    ).text == "ok"
    assert fetch.await_args.kwargs["json_body"]["thinking"] == {"type": "adaptive"}
    for params in (
        {"thinking": {"type": "disabled"}},
        {"tools": [{"type": "computer_20251124"}]},
        {"tools": [{"type": "advisor_20260301", "model": "claude-opus-5-5"}]},
        {"tool_choice": {"type": "any"}},
    ):
        with pytest.raises(UnsupportedFeatureError):
            await provider.native.messages().create({"model": model_id, **params})
    fetch.assert_awaited_once()


async def test_openai_terra_chat_and_live():
    from zhivex_ai import create_openai

    fetch = AsyncMock(
        side_effect=[
            json_response(
                {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
            ),
            json_response({"id": "session"}),
        ]
    )
    native = create_openai(api_key="test", fetch=fetch).native
    model = native.language_model("gpt-6.1-terra")
    result = await generate_text(
        model=model,
        prompt="a",
        temperature=0.2,
        reasoning=ReasoningConfig(effort="none"),
        provider_options={"api_mode": "chat"},
    )
    assert result.text == "ok"
    assert fetch.await_args.args[0].endswith("/chat/completions")
    assert fetch.await_args.kwargs["json_body"]["temperature"] == 0.2
    assert fetch.await_args.kwargs["json_body"]["reasoning_effort"] == "none"
    await native.live().create(
        session={"model": "gpt-live-1.1"}, transport={"type": "webrtc", "sdp": "offer"}
    )
    assert fetch.await_args.kwargs["json_body"]["session"]["model"] == "gpt-live-1.1"


@pytest.mark.parametrize("model_id", ["gpt-image-2.6-sunburst", "gpt-image-2.6-flare"])
async def test_image_26_formats(model_id):
    from zhivex_ai import create_openai

    fetch = AsyncMock(return_value=json_response({"data": [{"b64_json": "YQ=="}]}))
    images = create_openai(api_key="test", fetch=fetch).native.images()
    for fmt, mime in (("svg", "image/svg+xml"), ("gif", "image/gif")):
        result = await images.generate(
            model=model_id,
            prompt="test",
            output_format=fmt,
            extra_body={"complexity": "low"},
        )
        assert result.images[0].media_type == mime
        assert fetch.await_args.kwargs["json_body"]["complexity"] == "low"
    with pytest.raises(UnsupportedFeatureError):
        await images.generate(
            model=model_id, prompt="test", output_format="svg", extra_body={"n": 2}
        )


@pytest.mark.parametrize("host", ["gemini", "vertex"])
async def test_google_media(host):
    image = {"inlineData": {"mimeType": "image/png", "data": "YQ=="}}
    fetch = AsyncMock(
        side_effect=[
            json_response({"candidates": [{"content": {"parts": [image]}}]}),
            json_response({"id": "video"}),
            json_response({"id": "answer"}),
        ]
    )
    native = client(host, fetch).native
    result = await native.images().generate(
        prompt="test", model="gemini-nano-banana-3", size="4K", background="transparent"
    )
    assert result.images[0].media_type == "image/png"
    assert fetch.await_args.kwargs["json_body"]["generationConfig"]["imageConfig"] == {
        "background": "TRANSPARENT",
        "imageSize": "4K",
    }
    assert "gemini-nano-banana-3:generateContent" in fetch.await_args.args[0]
    for model in ("gemini-omni-1.2-flash", "gemini-4-carbon"):
        await native.interactions().create({"model": model, "input": "test"})
        assert fetch.await_args.kwargs["json_body"]["model"] == model
        assert "/interactions" in fetch.await_args.args[0]


async def test_transcription_and_music():
    from zhivex_ai import AudioInput, transcribe_audio

    fetch = AsyncMock(
        side_effect=[
            json_response(segment("texto", "STOP")),
            json_response(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/mpeg",
                                            "data": "YQ==",
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                }
            ),
        ]
    )
    provider = client("gemini", fetch)
    result = await transcribe_audio(
        model=provider.transcription_model("gemini-transcribe-1"),
        audio=AudioInput(data=b"a", media_type="audio/wav"),
        language="es-ES",
    )
    assert result.text == "texto"
    body = fetch.await_args.kwargs["json_body"]
    assert body["generationConfig"]["audioTranscriptionConfig"]["languageCodes"] == [
        "es-ES"
    ]
    assert body["contents"][0]["parts"] == [
        {"inlineData": {"mimeType": "audio/wav", "data": "YQ=="}}
    ]
    music = await provider.native.media().generate_music(
        model="lyria-4", prompt="Piano"
    )
    assert "lyria-4:generateContent" in fetch.await_args.args[0]
    assert music.media[0].media_type == "audio/mpeg"


async def test_decisions_native_only():
    from zhivex_ai.errors import ParseError, ValidationError

    fetch = AsyncMock(
        side_effect=[
            json_response({"answers": {"damaged": {"type": "noul", "noul": 0.98}}}),
            json_response({"answers": {}}),
        ]
    )
    provider = client("gemini", fetch)
    api = provider.native.decisions()
    assert not hasattr(provider.portable, "decisions")
    body = {
        "input": "Broken mug",
        "questions": {"damaged": {"type": "noul", "instructions": "Is it damaged?"}},
    }
    assert (await api.create(body))["answers"]["damaged"]["noul"] == 0.98
    assert fetch.await_args.args[0].endswith("/v1beta/decisions")
    assert "model" not in body
    assert fetch.await_args.kwargs["json_body"]["model"] == "gemini-decision-2"
    with pytest.raises(ParseError):
        await api.create(body)
    with pytest.raises(ValidationError):
        await api.create({"input": "no questions"})


@pytest.mark.parametrize("model_id", ["gemini-live-1", "gemini-transcribe-live-1"])
async def test_bidi_live_models(model_id):
    from tests.test_realtime import FakeRealtimeConnection

    connection = FakeRealtimeConnection(
        [{"serverContent": {"inputTranscription": {"text": "ok"}}}]
    )
    factory = AsyncMock(return_value=connection)
    native = client("gemini", AsyncMock(), realtime_connection_factory=factory).native
    session = await native.realtime_model(model_id).connect()
    try:
        assert "BidiGenerateContent" in factory.await_args.args[0]
        setup = connection.sent[0]["setup"]
        assert setup["model"] == "models/" + model_id
        live = model_id == "gemini-live-1"
        assert setup["generationConfig"]["responseModalities"] == (
            ["AUDIO"] if live else ["TEXT"]
        )
        events = [e async for e in session.event_stream()]
        if not live:
            assert setup["inputAudioTranscription"] == {}
            assert events[1].is_final and events[1].text == "ok"
            with pytest.raises(UnsupportedFeatureError):
                await session.send_text("q")
    finally:
        await session.aclose()


async def test_duplex_audio_clock_and_tools():
    import asyncio
    from tests.test_gpt_live import Connection
    from zhivex_ai.types import AudioFrame, ToolExecutionResult

    connection = Connection()
    connection.incoming.put_nowait(
        {"event_type": "interaction.created", "interaction_id": "i"}
    )
    factory = AsyncMock(return_value=connection)
    native = client("gemini", AsyncMock(), realtime_connection_factory=factory).native
    session = await native.realtime_model("gemini-live-duplex-1").connect()
    try:
        url, headers, _ = factory.await_args.args
        assert url == "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
        assert headers["x-goog-api-key"] == "test"
        assert connection.sent[0] == {
            "event_type": "interaction.create",
            "model": "gemini-live-duplex-1",
            "store": False,
        }
        await session.send_audio(
            AudioFrame(data=b"ab", media_type="audio/pcm", is_final=True)
        )
        assert connection.sent[1] == {
            "event_type": "input.audio.append",
            "data": "YWI=",
        }
        with pytest.raises(UnsupportedFeatureError):
            await session.send_text("q")
        async with asyncio.timeout(1):
            while len(connection.sent) < 3:
                await asyncio.sleep(0.02)
        assert connection.sent[2]["event_type"] == "input.audio.append"
        for item in [
            {"event_type": "output.audio.append", "data": "YWI="},
            {
                "event_type": "function_call",
                "call_id": "fn",
                "name": "lookup",
                "arguments": {},
            },
        ]:
            connection.incoming.put_nowait(item)
        async with asyncio.timeout(1):
            async for event in session.event_stream():
                if event.type == "realtime-audio-output":
                    assert event.audio == b"ab"
                if event.type == "realtime-tool-call":
                    assert event.tool_call.id == "fn"
                    break
        await session.send_tool_result(
            ToolExecutionResult(tool_call_id="fn", tool_name="lookup", output="ok")
        )
        assert connection.sent[-1]["event_type"] == "function_result"
    finally:
        await session.aclose()
    assert (
        connection.closed
        and connection.sent[-1]["event_type"] == "interaction.complete"
    )
    count = len(connection.sent)
    await asyncio.sleep(0.15)
    assert len(connection.sent) == count


async def test_deepseek_web_tools_are_server_side():
    from zhivex_ai import create_deepseek, hosted_tool

    message = {
        "content": "ok",
        "annotations": [{"type": "url_citation"}],
        "server_tool_calls": [{"step": 0}],
    }
    fetch = AsyncMock(
        return_value=json_response(
            {"choices": [{"message": message, "finish_reason": "stop"}]}
        )
    )
    native = create_deepseek(api_key="test", fetch=fetch).native
    tools = {
        name: hosted_tool(name=name, type=name, provider="deepseek")
        for name in ("deepseek_web_search", "deepseek_read_url")
    }
    result = await generate_text(
        model=native.language_model("deepseek-flash"), prompt="q", tools=tools
    )
    assert fetch.await_args.kwargs["json_body"]["tools"] == [
        {"type": key} for key in tools
    ]
    assert result.text == "ok"
    assert not result.tool_results
    parts = result.steps[0].response.messages[0].parts
    assert any(
        getattr(part, "data", None) == {"annotations": message["annotations"]}
        for part in parts
    )
    await generate_text(
        model=native.language_model("deepseek-flash"),
        messages=[*result.messages, user("continue")],
        tools=tools,
    )
    assert (
        fetch.await_args.kwargs["json_body"]["messages"][-2]["server_tool_calls"]
        == message["server_tool_calls"]
    )
    with pytest.raises(UnsupportedFeatureError):
        await generate_text(
            model=native.language_model("deepseek-v4-pro"), prompt="q", tools=tools
        )


async def test_duplex_rejects_invalid_sessions_and_closes_failed_handshake():
    from tests.test_gpt_live import Connection
    from zhivex_ai.live import RealtimeSessionConfig

    connection = Connection()
    factory = AsyncMock(return_value=connection)
    model = client(
        "gemini", AsyncMock(), realtime_connection_factory=factory
    ).realtime_model("gemini-live-duplex-1")
    with pytest.raises(UnsupportedFeatureError):
        await model.connect(
            RealtimeSessionConfig(
                provider_options={"generation_config": {"thinking_level": "minimal"}}
            )
        )
    with pytest.raises(UnsupportedFeatureError):
        await model.create_browser_token()
    factory.assert_not_awaited()
    connection.incoming.put_nowait({"event_type": "error"})
    with pytest.raises(ConnectionError):
        await model.connect()
    assert connection.closed


async def test_duplex_transcript_roles_and_remote_close():
    import asyncio
    from tests.test_realtime import FakeRealtimeConnection

    connection = FakeRealtimeConnection(
        [
            {"event_type": "interaction.created", "interaction_id": "session"},
            {
                "event_type": "output.transcript.start",
                "transcript_id": "t",
                "source": "user",
            },
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "t",
                "text": "hello",
            },
            {
                "event_type": "output.transcript.start",
                "transcript_id": "a",
                "source": "model",
            },
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "a",
                "text": "hi",
            },
            {
                "event_type": "output.transcript.delta",
                "transcript_id": "t",
                "text": " world",
            },
            {"event_type": "output.transcript.stop", "transcript_id": "t"},
            {
                "event_type": "output.transcript.stop",
                "transcript_id": "a",
                "text": "Hi!",
            },
            {"event_type": "interaction.completed"},
        ]
    )
    factory = AsyncMock(return_value=connection)
    model = client(
        "gemini", AsyncMock(), realtime_connection_factory=factory
    ).realtime_model("gemini-live-duplex-1")
    session = await model.connect()
    try:
        async with asyncio.timeout(1):
            events = [event async for event in session.event_stream()]
        assert [(e.role, e.text, e.is_final) for e in events[1:-1]] == [
            ("user", "hello", False),
            ("assistant", "hi", False),
            ("user", " world", False),
            ("user", "hello world", True),
            ("assistant", "Hi!", True),
        ]
        assert events[-1].reason == "interaction.completed"
    finally:
        await session.aclose()
    assert connection.closed and len(connection.sent) == 1


async def test_deepseek_stream_preserves_server_calls_without_local_dispatch():
    from tests.test_gemini_4 import sse
    from zhivex_ai import create_deepseek, hosted_tool, stream_text

    calls = [
        {"step": 0, "calls": [{"type": "deepseek_web_search", "signature": "test"}]}
    ]
    fetch = AsyncMock(
        return_value=sse(
            {"choices": [{"delta": {}, "server_tool_event": {"type": "call_started"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "content": "answer",
                            "server_tool_calls": calls,
                            "annotations": [{"type": "url_citation"}],
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )
    )
    api = create_deepseek(api_key="test", fetch=fetch)
    search = hosted_tool(name="search", provider="deepseek", type="deepseek_web_search")
    result = await stream_text(
        model=api.native.language_model("deepseek-flash"),
        prompt="q",
        tools={"search": search},
    ).collect()
    assert result.text == "answer" and not result.tool_results
    assert any(
        getattr(p, "data", {}).get("server_tool_calls") == calls
        for p in result.messages[-1].parts
    )


async def test_masked_nano_banana_edit_preserves_application_options():
    fetch = AsyncMock(return_value=json_response({"candidates": []}))
    options = {"generationConfig": {"imageConfig": {"aspectRatio": "1:1"}}}
    images = client("gemini", fetch).native.images()
    await images.edit(
        model="gemini-nano-banana-3",
        prompt="replace the background",
        image=b"a",
        mask=b"m",
        size="2K",
        extra_body=options,
    )
    parts = fetch.await_args.kwargs["json_body"]["contents"][0]["parts"]
    assert [part["imageMetadata"]["referenceType"] for part in parts[1:]] == [
        "BASE_IMAGE",
        "MASK",
    ]
    assert options == {"generationConfig": {"imageConfig": {"aspectRatio": "1:1"}}}
