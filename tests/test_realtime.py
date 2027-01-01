from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhivex_ai import (  # noqa: E402
    Agent,
    AgentCancellationToken,
    AgentRunCancelled,
    AgentTextDeltaEvent,
    ApprovalDecision,
    AudioFrame,
    GenerateResult,
    GuardrailTripwireTriggered,
    ModelCapabilities,
    ModelGenerateInput,
    RealtimeAudioOutputEvent,
    RealtimeConnectOptions,
    RealtimeErrorEvent,
    RealtimeResponseCompletedEvent,
    RealtimeSessionEndedEvent,
    RealtimeSessionConfig,
    RealtimeTextDeltaEvent,
    RealtimeToolCallEvent,
    RealtimeToolResultEvent,
    RealtimeTranscriptEvent,
    RunLimits,
    ToolExecutionResult,
    ToolDefinition,
    ToolExecutionOptions,
    ToolExecutionOutcomeUnknown,
    ToolApprovalRequest,
    ToolCall,
    TextPart,
    UnsupportedFeatureError,
    ValidationError,
    apply_safety_policy_to_agent,
    cancel_agent_run,
    create_budget_guard,
    create_safety_policy,
    create_sqlite_agent_memory_store,
    tool,
    create_agent_session,
    create_gemini,
    create_openai,
    create_in_memory_agent_memory_store,
    create_in_memory_agent_run_store,
    create_text_message,
    load_agent_session,
    resume_agent_run,
    stream_live_agent,
)


class FakeRealtimeConnection:
    def __init__(self, incoming: list[dict[str, Any]]) -> None:
        self._incoming = list(incoming)
        self.sent: list[dict[str, Any]] = []
        self.closed = False

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)
        if "setup" in payload:
            self._incoming.insert(0, {"setupComplete": {}})

    async def recv_json(self) -> Any:
        if self.closed:
            return None
        if not self._incoming:
            return None
        return self._incoming.pop(0)

    async def close(self) -> None:
        self.closed = True


class RealtimeProviderTests(IsolatedAsyncioTestCase):
    async def test_gemini_connect_waits_for_setup_ack_and_bounds_timeout(self) -> None:
        class HandshakeConnection(FakeRealtimeConnection):
            def __init__(self):
                super().__init__([])
                self.queue = asyncio.Queue()
                self.setup_sent = asyncio.Event()

            async def send_json(self, payload):
                self.sent.append(payload)
                self.setup_sent.set()

            async def recv_json(self):
                return await self.queue.get()

        connection = HandshakeConnection()

        async def factory(*_args):
            return connection

        model = create_gemini(api_key="test", realtime_connection_factory=factory).realtime_model("gemini-3.8-live")
        task = asyncio.create_task(model.connect(options=RealtimeConnectOptions(timeout_ms=1000)))
        await connection.setup_sent.wait()
        self.assertFalse(task.done())
        await connection.queue.put({"setupComplete": {}})
        session = await asyncio.wait_for(task, timeout=1)
        await session.aclose()
        connection = HandshakeConnection()
        with self.assertRaises(TimeoutError):
            await model.connect(options=RealtimeConnectOptions(timeout_ms=10))
        self.assertTrue(connection.closed)

    def test_openai_manual_turn_detection_preserves_explicit_null(self) -> None:
        from zhivex_ai.providers.openai_compat import _openai_realtime_session_config

        config = _openai_realtime_session_config(RealtimeSessionConfig(turn_detection={"type": "none"}))
        self.assertIn("turn_detection", config["audio"]["input"])
        self.assertIsNone(config["audio"]["input"]["turn_detection"])

    async def test_update_failure_keeps_last_sent_config(self) -> None:
        class FailingConnection(FakeRealtimeConnection):
            fail = False

            async def send_json(self, payload):
                if self.fail:
                    raise ConnectionError("send failed")
                await super().send_json(payload)

            async def recv_json(self):
                await asyncio.Event().wait()

        connection = FailingConnection([])

        async def factory(*_args):
            return connection

        session = await create_openai(api_key="test", realtime_connection_factory=factory).realtime_model(
            "gpt-realtime-2.1",
        ).connect(RealtimeSessionConfig(instructions="original"))
        try:
            connection.fail = True
            with self.assertRaisesRegex(ConnectionError, "send failed"):
                await session.update(instructions="unsent")
            self.assertEqual(session.config.instructions, "original")
            connection.fail = False
            await session.update(instructions="sent")
            self.assertEqual(session.config.instructions, "sent")
        finally:
            await session.aclose()

    async def test_gemini_update_rejects_without_sending_second_setup(self) -> None:
        connection = FakeRealtimeConnection([])

        async def factory(*_args):
            return connection

        session = await create_gemini(api_key="test", realtime_connection_factory=factory).realtime_model(
            "gemini-3.8-live",
        ).connect(RealtimeSessionConfig(instructions="original"))
        try:
            before = len(connection.sent)
            with self.assertRaisesRegex(UnsupportedFeatureError, "open connection"):
                await session.update(instructions="unsupported")
            self.assertEqual(session.config.instructions, "original")
            self.assertEqual(len(connection.sent), before)
        finally:
            await session.aclose()

    def test_realtime_tools_omit_responses_only_strict_field(self) -> None:
        from zhivex_ai.providers.openai_compat import _openai_realtime_tools

        payload = _openai_realtime_tools(RealtimeSessionConfig(tools={
            "lookup": ToolDefinition(name="lookup", description="Lookup", schema={"type": "object"}),
        }))
        self.assertEqual(len(payload), 1)
        self.assertNotIn("strict", payload[0])
        self.assertEqual(payload[0]["name"], "lookup")

    async def test_realtime_overrun_is_explicit_instead_of_losing_events(self) -> None:
        from zhivex_ai.realtime import CallbackRealtimeSession, RealtimeSessionCallbacks

        session = CallbackRealtimeSession(
            provider="test", model_id="test", capabilities=FakeLiveModel.capabilities,
            config=RealtimeSessionConfig(), connection=FakeRealtimeConnection([]),
            callbacks=RealtimeSessionCallbacks(
                parse_event=lambda _payload: [], build_audio_payloads=lambda *_args: [],
                build_text_payloads=lambda *_args: [], build_tool_result_payloads=lambda *_args: [],
                build_update_payloads=lambda *_args: [],
            ),
        )
        iterator = session.event_stream().__aiter__()
        for index in range(1000):
            await session._broadcast.publish(RealtimeTextDeltaEvent(text_delta=str(index)))
        self.assertEqual((await anext(iterator)).text_delta, "0")
        await session._broadcast.publish(RealtimeTextDeltaEvent(text_delta="1000"))
        self.assertEqual((await anext(iterator)).text_delta, "1")
        for index in range(1001, 2002):
            await session._broadcast.publish(RealtimeTextDeltaEvent(text_delta=str(index)))
        with self.assertRaisesRegex(ValidationError, "retained event history"):
            await anext(iterator)
        await session.aclose()

    async def test_close_cancels_blocked_receiver_and_rejects_late_sends(self) -> None:
        entered = asyncio.Event()
        exited = asyncio.Event()

        class BlockingConnection(FakeRealtimeConnection):
            async def recv_json(self) -> Any:
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    exited.set()

        connection = BlockingConnection([])

        async def factory(*_args: Any) -> Any:
            return connection

        session = await create_openai(api_key="test", realtime_connection_factory=factory).realtime_model(
            "gpt-realtime-2.1",
        ).connect()
        await entered.wait()
        await asyncio.wait_for(session.aclose(), timeout=1)
        self.assertTrue(exited.is_set())
        self.assertTrue(connection.closed)
        await session.aclose()
        with self.assertRaisesRegex(ValidationError, "closed"):
            await session.send_text("late")

    async def test_openai_wire_error_fails_live_run(self) -> None:
        async def factory(*_args: Any) -> Any:
            return FakeRealtimeConnection([{"type": "error", "error": {"message": "invalid request"}}])

        model = create_openai(api_key="test", realtime_connection_factory=factory).realtime_model("gpt-realtime-2.1")
        with self.assertRaisesRegex(RuntimeError, "provider reported an error"):
            await stream_live_agent(agent=Agent(name="live", model=model)).collect()

    async def test_openai_completion_normalizes_status_and_tool_boundary(self) -> None:
        from zhivex_ai.providers.openai_compat import _openai_realtime_parse_event

        for status in ("failed", "cancelled", "incomplete"):
            with self.subTest(status=status):
                events = _openai_realtime_parse_event({"type": "response.done", "response": {"status": status}})
                self.assertIsInstance(events[0], RealtimeErrorEvent)
        events = _openai_realtime_parse_event({"type": "response.done", "response": {
            "status": "completed", "output": [{"type": "function_call"}],
        }})
        self.assertEqual(events[0].reason, "tool-calls")

    async def test_realtime_session_rejects_oversized_provider_message(self) -> None:
        async def connection_factory(url: str, headers: dict[str, str], options: RealtimeConnectOptions | None):
            return FakeRealtimeConnection([{"server_content": {"model_turn": {"parts": [{"text": "x" * (1024 * 1024 + 1)}]}}}])

        provider = create_gemini(api_key="test", realtime_connection_factory=connection_factory)
        session = await provider.realtime_model("gemini-3.1-flash-live-preview").connect()
        events = []
        async for event in session.event_stream():
            events.append(event)
            if isinstance(event, RealtimeSessionEndedEvent):
                break
        await session.aclose()

        ended = [event for event in events if isinstance(event, RealtimeSessionEndedEvent)]
        self.assertTrue(ended)
        self.assertEqual(ended[0].reason, "error")

    async def test_openai_realtime_connects_sends_payloads_and_creates_browser_token(self) -> None:
        requests: list[dict[str, Any]] = []
        connections: list[FakeRealtimeConnection] = []
        connection_meta: list[dict[str, Any]] = []

        async def fetch(
            url: str,
            *,
            headers: dict[str, str],
            json_body: dict[str, Any] | None,
            timeout_ms: int | None,
            method: str = "POST",
            body: Any = None,
            stream: bool = False,
        ):
            requests.append({"url": url, "headers": headers, "json": json_body})

            class FakeResponse:
                status_code = 200
                headers = {"content-type": "application/json"}

                async def json(self) -> Any:
                    return {"client_secret": {"value": "token-123", "expires_at_ms": 999}}

                async def text(self) -> str:
                    return json.dumps(await self.json())

                async def read(self) -> bytes:
                    return json.dumps(await self.json()).encode()

                async def iter_lines(self):
                    if False:
                        yield ""

            return FakeResponse()

        async def connection_factory(url: str, headers: dict[str, str], options: RealtimeConnectOptions | None):
            connection_meta.append({"url": url, "headers": headers, "options": options})
            connection = FakeRealtimeConnection(
                [
                    {"type": "conversation.item.input_audio_transcription.completed", "transcript": "hola"},
                    {"type": "response.text.delta", "delta": "mundo"},
                    {"type": "response.output_audio.delta", "delta": "AQI="},
                    {"type": "response.output_item.done", "item": {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":\"status\"}"}},
                    {"type": "response.done"},
                ]
            )
            connections.append(connection)
            return connection

        provider = create_openai(
            api_key="test",
            fetch=fetch,
            realtime_connection_factory=connection_factory,
        )
        model = provider.realtime_model("gpt-realtime-2.1")
        session = await model.connect(
            RealtimeSessionConfig(voice="alloy", instructions="Speak briefly."),
            RealtimeConnectOptions(timeout_ms=500),
        )

        await session.send_audio(AudioFrame(data=b"\x00\x01", media_type="audio/pcm", is_final=True))
        await session.send_text("hi")
        events = []
        async for event in session.event_stream():
            events.append(event)
            if isinstance(event, RealtimeResponseCompletedEvent):
                break
        await session.aclose()

        self.assertIn("/realtime?model=gpt-realtime-2.1", connection_meta[0]["url"])
        self.assertNotIn("OpenAI-Beta", connection_meta[0]["headers"])
        self.assertEqual(connections[0].sent[0]["type"], "session.update")
        self.assertEqual(connections[0].sent[1]["type"], "input_audio_buffer.append")
        self.assertEqual(connections[0].sent[2]["type"], "input_audio_buffer.commit")
        self.assertEqual(connections[0].sent[3]["type"], "response.create")
        self.assertTrue(any(isinstance(event, RealtimeTranscriptEvent) and event.text == "hola" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeTextDeltaEvent) and event.text_delta == "mundo" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeAudioOutputEvent) and event.audio == b"\x01\x02" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeToolCallEvent) and event.tool_call.name == "lookup" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeResponseCompletedEvent) for event in events))

        token = await model.create_browser_token(RealtimeSessionConfig(voice="alloy"))
        self.assertEqual(token.value, "token-123")
        self.assertEqual(requests[0]["url"], "https://api.openai.com/v1/realtime/client_secrets")
        self.assertEqual(requests[0]["json"]["session"]["type"], "realtime")
        self.assertEqual(requests[0]["json"]["session"]["model"], "gpt-realtime-2.1")
        self.assertEqual(requests[0]["json"]["session"]["audio"]["output"]["voice"], "alloy")

    async def test_gemini_realtime_normalizes_server_content(self) -> None:
        async def connection_factory(url: str, headers: dict[str, str], options: RealtimeConnectOptions | None):
            return FakeRealtimeConnection(
                [
                    {
                        "server_content": {
                            "model_turn": {
                                "parts": [
                                    {"text": "respuesta"},
                                    {"functionCall": {"name": "weather", "args": {"city": "BA"}}},
                                ]
                            },
                            "output_transcription": {"text": "respuesta final"},
                            "turn_complete": True,
                        }
                    }
                ]
            )

        provider = create_gemini(api_key="test", realtime_connection_factory=connection_factory)
        session = await provider.realtime_model("gemini-3.1-flash-live-preview").connect(
            RealtimeSessionConfig(output_audio_media_type="audio/pcm")
        )
        events = []
        async for event in session.event_stream():
            events.append(event)
            if isinstance(event, RealtimeResponseCompletedEvent):
                break
        await session.aclose()

        self.assertTrue(any(isinstance(event, RealtimeTextDeltaEvent) and event.text_delta == "respuesta" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeToolCallEvent) and event.tool_call.name == "weather" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeTranscriptEvent) and event.text == "respuesta final" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeResponseCompletedEvent) for event in events))

    async def test_gemini_realtime_accepts_ephemeral_access_token(self) -> None:
        seen: list[dict[str, Any]] = []

        async def connection_factory(url: str, headers: dict[str, str], options: RealtimeConnectOptions | None):
            seen.append({"url": url, "headers": headers})
            return FakeRealtimeConnection([])

        provider = create_gemini(api_key="server-key", realtime_connection_factory=connection_factory)
        session = await provider.realtime_model("gemini-3.1-flash-live-preview").connect(
            RealtimeSessionConfig(provider_options={"access_token": "authTokens/ephemeral"})
        )
        await session.aclose()

        self.assertIn("access_token=authTokens%2Fephemeral", seen[0]["url"])
        self.assertNotIn("key=server-key", seen[0]["url"])
        self.assertNotIn("x-goog-api-key", seen[0]["headers"])

    async def test_gemini_live_translate_setup_and_events_are_supported(self) -> None:
        connections: list[FakeRealtimeConnection] = []

        async def connection_factory(url: str, headers: dict[str, str], options: RealtimeConnectOptions | None):
            connection = FakeRealtimeConnection(
                [
                    {
                        "serverContent": {
                            "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "AQI="}}]},
                            "inputTranscription": {"text": "hello", "languageCode": "en"},
                            "outputTranscription": {"text": "hola", "languageCode": "es"},
                            "turnComplete": True,
                        }
                    }
                ]
            )
            connections.append(connection)
            return connection

        provider = create_gemini(api_key="test", realtime_connection_factory=connection_factory)
        session = await provider.realtime_model("gemini-3.5-live-translate-preview").connect(
            RealtimeSessionConfig(
                input_audio_media_type="audio/pcm;rate=16000",
                output_audio_media_type="audio/pcm",
                translation_target_language_code="es",
                translation_echo_target_language=True,
            )
        )
        setup = connections[0].sent[0]["setup"]
        generation_config = setup["generationConfig"]
        self.assertEqual(generation_config["responseModalities"], ["AUDIO"])
        self.assertEqual(setup["inputAudioTranscription"], {})
        self.assertEqual(setup["outputAudioTranscription"], {})
        self.assertEqual(
            generation_config["translationConfig"],
            {"targetLanguageCode": "es", "echoTargetLanguage": True},
        )

        await session.send_audio(AudioFrame(data=b"\x00\x01", media_type="audio/pcm;rate=16000", is_final=True))
        self.assertEqual(connections[0].sent[1]["realtimeInput"]["audio"]["mimeType"], "audio/pcm;rate=16000")
        self.assertEqual(connections[0].sent[2], {"realtimeInput": {"audioStreamEnd": True}})

        events = []
        async for event in session.event_stream():
            events.append(event)
            if isinstance(event, RealtimeResponseCompletedEvent):
                break
        await session.aclose()

        self.assertTrue(any(isinstance(event, RealtimeAudioOutputEvent) and event.audio == b"\x01\x02" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeTranscriptEvent) and event.role == "user" and event.text == "hello" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeTranscriptEvent) and event.role == "assistant" and event.text == "hola" for event in events))

    async def test_gemini_live_translate_merges_provider_translation_config(self) -> None:
        connections: list[FakeRealtimeConnection] = []

        async def connection_factory(url: str, headers: dict[str, str], options: RealtimeConnectOptions | None):
            connection = FakeRealtimeConnection([])
            connections.append(connection)
            return connection

        provider = create_gemini(api_key="test", realtime_connection_factory=connection_factory)
        session = await provider.realtime_model("gemini-3.5-live-translate-preview").connect(
            RealtimeSessionConfig(
                translation_target_language_code="pl",
                translation_echo_target_language=True,
                provider_options={
                    "generationConfig": {
                        "translationConfig": {"targetLanguageCode": "pl"},
                        "temperature": 0,
                    }
                },
            )
        )
        await session.aclose()

        generation_config = connections[0].sent[0]["setup"]["generationConfig"]
        self.assertEqual(generation_config["temperature"], 0)
        self.assertEqual(
            generation_config["translationConfig"],
            {"targetLanguageCode": "pl", "echoTargetLanguage": True},
        )

    async def test_gemini_live_translate_rejects_conflicting_translation_config(self) -> None:
        async def connection_factory(url: str, headers: dict[str, str], options: RealtimeConnectOptions | None):
            raise AssertionError("connection should not be opened")

        provider = create_gemini(api_key="test", realtime_connection_factory=connection_factory)
        with self.assertRaises(ValidationError):
            await provider.realtime_model("gemini-3.5-live-translate-preview").connect(
                RealtimeSessionConfig(
                    translation_target_language_code="es",
                    provider_options={"generationConfig": {"translationConfig": {"targetLanguageCode": "pl"}}},
                )
            )

    async def test_gemini_live_translate_rejects_agent_features_and_text_input(self) -> None:
        connections: list[FakeRealtimeConnection] = []

        async def connection_factory(url: str, headers: dict[str, str], options: RealtimeConnectOptions | None):
            connection = FakeRealtimeConnection([])
            connections.append(connection)
            return connection

        provider = create_gemini(api_key="test", realtime_connection_factory=connection_factory)
        model = provider.realtime_model("gemini-3.5-live-translate-preview")
        with self.assertRaises(UnsupportedFeatureError):
            await model.connect(RealtimeSessionConfig(instructions="Translate politely."))
        with self.assertRaises(UnsupportedFeatureError):
            await model.connect(
                RealtimeSessionConfig(
                    tools={"lookup": ToolDefinition(name="lookup", description=None, schema={"type": "object"})}
                )
            )

        session = await model.connect(RealtimeSessionConfig(translation_target_language_code="es"))
        with self.assertRaises(UnsupportedFeatureError):
            await session.send_text("hello")
        await session.aclose()

    async def test_gemini_live_translate_browser_token_includes_constraints(self) -> None:
        requests: list[dict[str, Any]] = []

        async def fetch(
            url: str,
            *,
            headers: dict[str, str],
            json_body: dict[str, Any] | None,
            timeout_ms: int | None,
            method: str = "POST",
            body: Any = None,
            stream: bool = False,
        ):
            requests.append({"url": url, "headers": headers, "json": json_body})

            class FakeResponse:
                status_code = 200
                headers = {"content-type": "application/json"}

                async def json(self) -> Any:
                    return {"authToken": {"name": "authTokens/live-translate"}}

                async def text(self) -> str:
                    return json.dumps(await self.json())

                async def read(self) -> bytes:
                    return json.dumps(await self.json()).encode()

                async def iter_lines(self):
                    if False:
                        yield ""

            return FakeResponse()

        provider = create_gemini(api_key="test", fetch=fetch)
        token = await provider.realtime_model("gemini-3.5-live-translate-preview").create_browser_token(
            RealtimeSessionConfig(
                translation_target_language_code="pl",
                translation_echo_target_language=True,
                provider_options={"uses": 1},
            )
        )

        self.assertEqual(token.value, "authTokens/live-translate")
        auth_token = requests[0]["json"]["authToken"]
        self.assertEqual(auth_token["uses"], 1)
        constraints = auth_token["liveConnectConstraints"]
        self.assertEqual(constraints["model"], "gemini-3.5-live-translate-preview")
        self.assertEqual(constraints["config"]["responseModalities"], ["AUDIO"])
        self.assertEqual(constraints["config"]["inputAudioTranscription"], {})
        self.assertEqual(constraints["config"]["outputAudioTranscription"], {})
        self.assertEqual(
            constraints["config"]["translationConfig"],
            {"targetLanguageCode": "pl", "echoTargetLanguage": True},
        )


class FakeLiveSession:
    def __init__(self, events: list[Any] | None = None) -> None:
        self.sent_audio: list[AudioFrame] = []
        self.sent_text: list[str] = []
        self.sent_tool_results: list[ToolExecutionResult] = []
        self.updated: list[dict[str, Any]] = []
        self.closed = False
        self.events = events

    async def send_audio(self, frame: AudioFrame) -> None:
        self.sent_audio.append(frame)

    async def send_text(self, text: str) -> None:
        self.sent_text.append(text)

    async def send_tool_result(self, result: ToolExecutionResult) -> None:
        self.sent_tool_results.append(result)

    async def update(self, **kwargs: Any) -> None:
        self.updated.append(kwargs)

    def event_stream(self):
        async def generator():
            events = self.events if self.events is not None else [
                RealtimeTranscriptEvent(text="buscar clima", role="user", is_final=True),
                RealtimeToolCallEvent(tool_call=ToolCall(id="call_1", name="weather", input={"city": "BA"})),
                RealtimeTextDeltaEvent(text_delta="Hace sol"),
                RealtimeTranscriptEvent(text="Hace sol", role="assistant", is_final=True),
                RealtimeResponseCompletedEvent(reason="done"),
            ]
            for event in events:
                if isinstance(event, BaseException):
                    raise event
                yield event

        return generator()

    async def aclose(self) -> None:
        self.closed = True


class FakeLiveModel:
    provider = "openai"
    model_id = "gpt-realtime-2.1"
    capabilities = ModelCapabilities(
        streaming=False,
        tools=True,
        structured_output=False,
        json_mode=False,
        tool_choice=True,
        parallel_tool_calls=False,
        vision=False,
        files=False,
        audio_input=True,
        audio_output=True,
        embeddings=False,
        reasoning=False,
        web_search=False,
        realtime=True,
        realtime_audio_input=True,
        realtime_audio_output=True,
        realtime_tools=True,
    )

    def __init__(self, session: FakeLiveSession) -> None:
        self._session = session
        self.connect_calls = 0
        self.generate_calls = 0
        self.last_config: RealtimeSessionConfig | None = None

    async def connect(self, config: RealtimeSessionConfig | None = None, options: RealtimeConnectOptions | None = None):
        self.connect_calls += 1
        self.last_config = config
        return self._session

    async def generate(self, input: ModelGenerateInput) -> GenerateResult:
        self.generate_calls += 1
        return GenerateResult(
            messages=[create_text_message("assistant", "Aprobación resuelta")],
            text="Aprobación resuelta",
            finish_reason="stop",
        )

    async def create_browser_token(self, config: RealtimeSessionConfig | None = None, options: RealtimeConnectOptions | None = None):
        raise RuntimeError("not used")


class LiveAgentTests(IsolatedAsyncioTestCase):
    async def test_live_session_by_id_preserves_stored_state(self) -> None:
        memory = create_in_memory_agent_memory_store()
        model = FakeLiveModel(FakeLiveSession([
            RealtimeTextDeltaEvent(text_delta="ok"),
            RealtimeResponseCompletedEvent(reason="done"),
        ]))
        agent = Agent(name="live", model=model, memory=memory)
        session = create_agent_session(state={"ticket": 123})
        await stream_live_agent(agent=agent, session=session).collect()
        reopened = create_agent_session(id=session.id)
        await stream_live_agent(agent=agent, session=reopened).collect()
        self.assertEqual(reopened.state, {"ticket": 123})
        self.assertEqual((await load_agent_session(agent, session.id)).state, {"ticket": 123})

    async def test_live_prompted_output_validates_before_durable_completion(self) -> None:
        class Answer(BaseModel):
            count: int

        for text, valid in (("{\"count\": 7}", True), ("{\"count\": \"invalid\"}", False)):
            with self.subTest(valid=valid):
                session = FakeLiveSession([
                    RealtimeTextDeltaEvent(text_delta=text),
                    RealtimeResponseCompletedEvent(reason="done"),
                ])
                store = create_in_memory_agent_run_store()
                agent = Agent(name="typed", model=FakeLiveModel(session), run_store=store,
                              output_type=Answer, output_mode="prompted")
                stream = stream_live_agent(agent=agent, idempotency_key="typed")
                if valid:
                    result = await stream.collect()
                    self.assertIsInstance(result.output, Answer)
                    self.assertEqual(result.output.count, 7)
                else:
                    with self.assertRaises(ValidationError):
                        await stream.collect()
                state = await store.find_by_idempotency_key("typed")
                self.assertEqual(state.status, "completed" if valid else "failed")
                self.assertTrue(session.closed)

    async def test_stalled_live_transport_obeys_wall_limit_and_joins_iterator(self) -> None:
        exited = asyncio.Event()

        class StalledSession(FakeLiveSession):
            def event_stream(self):
                async def events():
                    try:
                        yield RealtimeTextDeltaEvent(text_delta="partial")
                        await asyncio.Event().wait()
                    finally:
                        exited.set()
                return events()

        session = StalledSession()
        store = create_in_memory_agent_run_store()
        stream = stream_live_agent(agent=Agent(name="stalled", model=FakeLiveModel(session),
                                               run_store=store, run_limits=RunLimits(max_wall_time_ms=30)),
                                   idempotency_key="stalled")
        with self.assertRaisesRegex(RuntimeError, "max wall time"):
            await asyncio.wait_for(stream.collect(), timeout=2)
        self.assertTrue(exited.is_set())
        self.assertTrue(session.closed)
        state = await store.find_by_idempotency_key("stalled")
        self.assertEqual(state.status, "failed")

    async def test_live_response_step_limit_stops_before_next_turn(self) -> None:
        for reason in ("tool-calls", "turn-complete"):
            for limit in (1, 2):
                with self.subTest(reason=reason, limit=limit):
                    session = FakeLiveSession([
                        RealtimeToolCallEvent(tool_call=ToolCall(id="call", name="lookup", input={})),
                        RealtimeResponseCompletedEvent(reason="generation-complete"),
                        RealtimeResponseCompletedEvent(reason=reason),
                        RealtimeTextDeltaEvent(text_delta="complete"),
                        RealtimeResponseCompletedEvent(reason="done"),
                    ])
                    store = create_in_memory_agent_run_store()
                    agent = Agent(name="live", model=FakeLiveModel(session), run_store=store,
                                  run_limits=RunLimits(max_steps=limit), tools={
                        "lookup": ToolDefinition(name="lookup", description="Lookup",
                                                 schema={"type": "object"}, execute=lambda _: "ok"),
                    })
                    stream = stream_live_agent(agent=agent, idempotency_key="limit")
                    if limit == 1:
                        with self.assertRaisesRegex(RuntimeError, "exceeded max steps"):
                            await stream.collect()
                    else:
                        result = await stream.collect()
                        self.assertEqual(result.text, "complete")
                    state = await store.find_by_idempotency_key("limit")
                    self.assertIsNotNone(state)
                    self.assertEqual(state.status, "failed" if limit == 1 else "completed")
                    self.assertTrue(session.closed)

    async def test_live_trace_preserves_agent_events_in_stream_order(self) -> None:
        session = FakeLiveSession([
            RealtimeTextDeltaEvent(text_delta="hello"),
            RealtimeResponseCompletedEvent(reason="done"),
        ])
        stream = stream_live_agent(agent=Agent(name="live", model=FakeLiveModel(session),
                                              run_limits=RunLimits(max_steps=1)))
        events = [event async for event in stream.event_stream()]
        result = await stream.collect()
        agent_events = [event for event in events if not event.type.startswith("realtime-")]
        self.assertEqual(result.trace.events, agent_events)
        self.assertEqual(len(agent_events), 3)
        self.assertEqual(result.text, "hello")

    async def test_live_tool_turn_boundary_waits_for_response_and_collects_transcript_deltas(self) -> None:
        session = FakeLiveSession([
            RealtimeToolCallEvent(tool_call=ToolCall(id="call", name="lookup", input={})),
            RealtimeResponseCompletedEvent(reason="generation-complete"),
            RealtimeResponseCompletedEvent(reason="turn-complete"),
            RealtimeTranscriptEvent(role="assistant", text="ORBIT", is_final=False),
            RealtimeTranscriptEvent(role="assistant", text=" SEVEN", is_final=False),
            RealtimeResponseCompletedEvent(reason="turn-complete"),
        ])
        agent = Agent(name="live", model=FakeLiveModel(session), tools={
            "lookup": ToolDefinition(name="lookup", description="Lookup", schema={"type": "object"},
                                     execute=lambda _input: {"marker": "ORBIT SEVEN"}),
        })
        result = await stream_live_agent(agent=agent).collect()
        self.assertEqual(result.text, "ORBIT SEVEN")
        self.assertEqual(len(session.sent_tool_results), 1)

    async def test_cancelled_sender_does_not_cancel_shared_connection(self) -> None:
        connected = asyncio.Event()
        session = FakeLiveSession([RealtimeResponseCompletedEvent(reason="done")])

        class DelayedModel(FakeLiveModel):
            async def connect(self, config=None, options=None):
                await connected.wait()
                return await super().connect(config, options)

        stream = stream_live_agent(agent=Agent(name="live", model=DelayedModel(session)))
        sender = asyncio.create_task(stream.send_text("discarded"))
        await asyncio.sleep(0)
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
        connected.set()
        result = await stream.collect()
        self.assertEqual(result.state.status, "completed")  # type: ignore[union-attr]
        self.assertTrue(session.closed)

    async def test_incomplete_or_failed_session_never_commits_success(self) -> None:
        cases = [
            [],
            [RealtimeTextDeltaEvent(text_delta="partial")],
            [RealtimeSessionEndedEvent(reason="client-close")],
            [RealtimeErrorEvent(message="provider failure")],
            [RealtimeResponseCompletedEvent(reason="failed")],
            [RealtimeResponseCompletedEvent(reason="cancelled")],
            [RealtimeResponseCompletedEvent(reason="generation-complete")],
        ]
        for index, events in enumerate(cases):
            with self.subTest(index=index):
                session = FakeLiveSession(events)
                store = create_in_memory_agent_run_store()
                stream = stream_live_agent(
                    agent=Agent(name="live", model=FakeLiveModel(session), run_store=store),
                    idempotency_key="failed",
                )
                with self.assertRaises(RuntimeError):
                    await stream.collect()
                state = await store.find_by_idempotency_key("failed")
                self.assertEqual(state.status, "failed")  # type: ignore[union-attr]
                self.assertTrue(session.closed)

    async def test_tool_duplicates_execute_once_and_wait_for_final_response(self) -> None:
        call = ToolCall(id="lookup", name="lookup", input={})
        executions: list[str] = []
        session = FakeLiveSession([
            RealtimeTranscriptEvent(text="checking", role="assistant", is_final=True),
            RealtimeToolCallEvent(tool_call=call),
            RealtimeToolCallEvent(tool_call=call),
            RealtimeResponseCompletedEvent(reason="tool-calls"),
            RealtimeTextDeltaEvent(text_delta="final"),
            RealtimeResponseCompletedEvent(reason="generation-complete"),
            RealtimeResponseCompletedEvent(reason="turn-complete"),
        ])
        agent = Agent(name="live", model=FakeLiveModel(session), tools={
            "lookup": ToolDefinition(name="lookup", description="Lookup", schema={"type": "object"},
                execute=lambda _input: executions.append("once")),
        })
        result = await stream_live_agent(agent=agent).collect()
        self.assertEqual(executions, ["once"])
        self.assertEqual(result.text, "final")
        self.assertEqual(len(session.sent_tool_results), 1)

    async def test_tool_id_reuse_with_different_arguments_fails(self) -> None:
        session = FakeLiveSession([
            RealtimeToolCallEvent(tool_call=ToolCall(id="call", name="lookup", input={})),
            RealtimeToolCallEvent(tool_call=ToolCall(id="call", name="lookup", input={"other": True})),
        ])
        with self.assertRaisesRegex(ValidationError, "reused"):
            await stream_live_agent(agent=Agent(name="live", model=FakeLiveModel(session))).collect()

    async def test_stream_live_agent_executes_tools_and_persists_transcript(self) -> None:
        live_session = FakeLiveSession()
        agent: Agent[Any, Any] = Agent(
            name="assistant",
            model=FakeLiveModel(live_session),
            instructions="Be helpful.",
            memory=create_in_memory_agent_memory_store(),
            tools={
                "weather": ToolDefinition(
                    name="weather",
                    description="Weather lookup",
                    schema={"type": "object"},
                    execute=lambda payload: {"forecast": f"sunny in {payload['city']}"},
                )
            },
        )

        stream = stream_live_agent(agent=agent)
        events = [event async for event in stream.event_stream()]
        result = await stream.collect()

        self.assertTrue(any(isinstance(event, AgentTextDeltaEvent) and event.text_delta == "Hace sol" for event in events))
        self.assertTrue(any(isinstance(event, RealtimeToolResultEvent) for event in events))
        self.assertEqual(live_session.sent_tool_results[0].output, {"forecast": "sunny in BA"})
        self.assertEqual(result.text, "Hace sol")
        final_part = result.session.messages[-1].parts[0]
        self.assertIsInstance(final_part, TextPart)
        self.assertEqual(final_part.text, "Hace sol")  # type: ignore[union-attr]

    async def test_stream_live_agent_merges_agent_tools_into_explicit_realtime_config(self) -> None:
        live_session = FakeLiveSession()
        model = FakeLiveModel(live_session)
        agent: Agent[Any, Any] = Agent(
            name="assistant",
            model=model,
            tools={
                "weather": ToolDefinition(
                    name="weather",
                    description="Weather lookup",
                    schema={"type": "object"},
                    execute=lambda payload: {"forecast": f"sunny in {payload['city']}"},
                )
            },
        )

        result = await stream_live_agent(
            agent=agent,
            realtime_config=RealtimeSessionConfig(voice="alloy"),
        ).collect()

        self.assertEqual(result.text, "Hace sol")
        self.assertIsNotNone(model.last_config)
        self.assertIn("weather", model.last_config.tools or {})
        self.assertEqual(model.last_config.voice, "alloy")

    async def test_stream_live_agent_persists_suspension_and_can_resume(self) -> None:
        live_session = FakeLiveSession(
            [
                RealtimeTranscriptEvent(text="buscar clima", role="user", is_final=True),
                RealtimeToolCallEvent(tool_call=ToolCall(id="call_approval", name="weather", input={"city": "BA"})),
            ]
        )
        model = FakeLiveModel(live_session)
        run_store = create_in_memory_agent_run_store()
        executions: list[dict[str, Any]] = []

        class SuspendPolicy:
            async def __call__(self, _request: ToolApprovalRequest) -> ApprovalDecision:
                return ApprovalDecision.require_human("Confirmar consulta externa.")

        def weather(payload: dict[str, Any]) -> dict[str, Any]:
            executions.append(payload)
            return {"forecast": "sunny"}

        agent: Agent[Any, Any] = Agent(
            name="assistant",
            model=model,
            run_store=run_store,
            approval_policy=SuspendPolicy(),  # type: ignore[arg-type]
            tools={
                "weather": ToolDefinition(
                    name="weather",
                    description="Weather lookup",
                    schema={"type": "object"},
                    execute=weather,
                    requires_approval=True,
                )
            },
        )

        history = [create_text_message("user", "hola"), create_text_message("assistant", "buenas")]
        session = create_agent_session(id="live-session", messages=list(history), state={"k": 1})
        suspended = await stream_live_agent(agent=agent, session=session, idempotency_key="live:approval").collect()

        self.assertEqual(suspended.state.status, "suspended")  # type: ignore[union-attr]
        self.assertEqual(len(suspended.state.pending_approvals), 1)  # type: ignore[union-attr]
        self.assertEqual(executions, [])
        stored = await run_store.load(suspended.run_id)
        self.assertEqual(stored.status, "suspended")  # type: ignore[union-attr]
        self.assertIn("resume_messages", stored.metadata)  # type: ignore[union-attr]

        generate = model.generate
        model.generate = None  # type: ignore[assignment]
        try:
            with self.assertRaisesRegex(ValidationError, "requires a language model"):
                await resume_agent_run(agent=agent, run_id=suspended.run_id)
            self.assertEqual(executions, [])
            unclaimed = await run_store.load(suspended.run_id)
            self.assertEqual(unclaimed.status, "suspended")  # type: ignore[union-attr]
        finally:
            model.generate = generate  # type: ignore[method-assign]

        resumed = await resume_agent_run(agent=agent, run_id=suspended.run_id)

        self.assertEqual(resumed.text, "Aprobación resuelta")
        self.assertEqual(resumed.session.messages[:2], history)
        self.assertEqual(resumed.session.messages.count(history[0]), 1)
        self.assertEqual(resumed.session.state, {"k": 1})
        self.assertEqual(executions, [{"city": "BA"}])
        final_state = await run_store.load(suspended.run_id)
        self.assertEqual(final_state.status, "completed")  # type: ignore[union-attr]

    async def test_stream_live_agent_reuses_completed_idempotent_run(self) -> None:
        live_session = FakeLiveSession(
            [
                RealtimeTranscriptEvent(text="listo", role="assistant", is_final=True),
                RealtimeResponseCompletedEvent(reason="done"),
            ]
        )
        model = FakeLiveModel(live_session)
        run_store = create_in_memory_agent_run_store()
        agent: Agent[Any, Any] = Agent(name="assistant", model=model, run_store=run_store)

        first = await stream_live_agent(agent=agent, idempotency_key="live:completed").collect()
        second = await stream_live_agent(agent=agent, idempotency_key="live:completed").collect()

        self.assertEqual(first.run_id, second.run_id)
        self.assertEqual(second.text, "listo")
        self.assertEqual(second.state.status, "completed")  # type: ignore[union-attr]
        self.assertEqual(model.connect_calls, 1)

    async def test_stream_live_agent_observes_durable_cancellation(self) -> None:
        release = asyncio.Event()

        class BlockingLiveSession(FakeLiveSession):
            def event_stream(self):
                async def generator():
                    await release.wait()
                    if False:
                        yield RealtimeResponseCompletedEvent(reason="done")

                return generator()

        live_session = BlockingLiveSession()
        run_store = create_in_memory_agent_run_store()
        agent: Agent[Any, Any] = Agent(name="assistant", model=FakeLiveModel(live_session), run_store=run_store)
        stream = stream_live_agent(agent=agent, idempotency_key="live:cancel")

        state = None
        for _ in range(20):
            state = await run_store.find_by_idempotency_key("live:cancel")
            if state is not None:
                break
            await asyncio.sleep(0)
        self.assertIsNotNone(state)
        await cancel_agent_run(run_store, state.run_id, reason="operator stop")  # type: ignore[union-attr]

        with self.assertRaises(AgentRunCancelled):
            await stream.collect()

        stored = await run_store.load(state.run_id)  # type: ignore[union-attr]
        self.assertEqual(stored.status, "cancelled")  # type: ignore[union-attr]
        self.assertEqual(stored.cancellation_reason, "operator stop")  # type: ignore[union-attr]
        self.assertTrue(live_session.closed)

    async def test_stream_live_agent_observes_in_process_cancellation_token(self) -> None:
        release = asyncio.Event()

        class BlockingLiveSession(FakeLiveSession):
            def event_stream(self):
                async def generator():
                    await release.wait()
                    if False:
                        yield RealtimeResponseCompletedEvent(reason="done")

                return generator()

        live_session = BlockingLiveSession()
        token = AgentCancellationToken()
        model = FakeLiveModel(live_session)
        agent: Agent[Any, Any] = Agent(name="assistant", model=model)
        stream = stream_live_agent(agent=agent, cancellation_token=token)
        for _ in range(20):
            if model.connect_calls:
                break
            await asyncio.sleep(0)
        self.assertEqual(model.connect_calls, 1)
        await stream.send_text("ready")
        token.cancel("request disconnected")

        with self.assertRaisesRegex(AgentRunCancelled, "request disconnected"):
            await stream.collect()

        self.assertTrue(live_session.closed)

    async def test_stream_live_agent_persists_failures(self) -> None:
        live_session = FakeLiveSession([RuntimeError("realtime transport failed")])
        run_store = create_in_memory_agent_run_store()
        agent: Agent[Any, Any] = Agent(name="assistant", model=FakeLiveModel(live_session), run_store=run_store)
        stream = stream_live_agent(agent=agent, idempotency_key="live:error")

        with self.assertRaisesRegex(RuntimeError, "transport failed"):
            await stream.collect()

        state = await run_store.find_by_idempotency_key("live:error")
        self.assertIsNotNone(state)
        self.assertEqual(state.status, "failed")  # type: ignore[union-attr]
        self.assertIn("transport failed", state.error or "")  # type: ignore[union-attr]
        self.assertTrue(live_session.closed)

    async def test_stream_live_agent_preserves_unknown_outcome_on_tool_timeout(self) -> None:
        live_session = FakeLiveSession(
            [RealtimeToolCallEvent(tool_call=ToolCall(id="call_slow", name="slow", input={}))]
        )
        run_store = create_in_memory_agent_run_store()

        async def slow_tool(_payload: dict[str, Any]) -> dict[str, Any]:
            await asyncio.sleep(1)
            return {"ok": True}

        agent: Agent[Any, Any] = Agent(
            name="assistant",
            model=FakeLiveModel(live_session),
            run_store=run_store,
            tools={
                "slow": ToolDefinition(
                    name="slow",
                    description="Slow tool",
                    schema={"type": "object"},
                    execute=slow_tool,
                )
            },
        )

        with self.assertRaises(ToolExecutionOutcomeUnknown):
            await stream_live_agent(
                agent=agent,
                idempotency_key="live:timeout",
                tool_execution=ToolExecutionOptions(timeout_ms=10),
            ).collect()

        state = await run_store.find_by_idempotency_key("live:timeout")
        self.assertIsNotNone(state)
        self.assertEqual(state.status, "failed")  # type: ignore[union-attr]
        self.assertIn("external outcome is unknown", state.error or "")  # type: ignore[union-attr]


@pytest.mark.parametrize("origin", ["history", "intermediate"])
async def test_live_persists_guarded_text(tmp_path, origin):
    path = str(tmp_path / "memory.db")
    memory = create_sqlite_agent_memory_store(path)
    marker = "token=synthetic12345"
    session = create_agent_session(
        messages=[
            create_text_message("user", marker if origin == "history" else "hello")
        ]
    )
    live = FakeLiveSession(
        [
            RealtimeTranscriptEvent(
                text=marker if origin == "intermediate" else "ok",
                role="assistant",
                is_final=True,
            ),
            RealtimeTextDeltaEvent(text_delta="token=final12345"),
            RealtimeResponseCompletedEvent(reason="done"),
        ]
    )
    agent = apply_safety_policy_to_agent(
        Agent(name="live", model=FakeLiveModel(live), memory=memory),
        create_safety_policy(approval=False, budget=False),
    )
    result = await stream_live_agent(
        agent=agent, session=session, prompt="token=prompt12345"
    ).collect()
    assert live.sent_text == ["[REDACTED]"]
    assert result.text == "[REDACTED]"
    saved = await create_sqlite_agent_memory_store(path).load(session.id)
    assert saved.messages
    assert marker not in repr(saved.messages)


async def _failed_lookup(payload):
    raise ValueError("synthetic error")


@pytest.mark.parametrize("registered", [True, False])
async def test_live_tool_error_budget(registered):
    stream = FakeLiveSession(
        [
            RealtimeToolCallEvent(tool_call=ToolCall(id="c1", name="lookup" if registered else "unknown", input={})),
            RealtimeTextDeltaEvent(text_delta="done"),
            RealtimeResponseCompletedEvent(reason="done"),
        ]
    )
    agent = apply_safety_policy_to_agent(
        Agent(
            name="live",
            model=FakeLiveModel(stream),
            tools={"lookup": tool(name="lookup", schema=dict, execute=_failed_lookup)},
        ),
        create_safety_policy(
            approval=False, budget=create_budget_guard(max_tool_errors=0)
        ),
    )
    with pytest.raises(GuardrailTripwireTriggered, match="tool errors"):
        await stream_live_agent(agent=agent).collect()
    assert not stream.sent_tool_results
    assert stream.closed


@pytest.mark.parametrize("terminal", ["failed", "suspended", "cancelled"])
async def test_live_run_store_redacts_transcripts_on_early_exit(terminal):
    marker = "token=temporary12345"
    events = [
        RealtimeTranscriptEvent(role="user", text=marker, is_final=True),
        RealtimeTranscriptEvent(role="assistant", text=marker, is_final=True),
    ]
    if terminal == "suspended":
        events.append(RealtimeToolCallEvent(tool_call=ToolCall(id="call", name="lookup", input={})))
    elif terminal == "cancelled":
        events.append(asyncio.CancelledError())
    else:
        events.append(RuntimeError(marker))
    store = create_in_memory_agent_run_store()
    live = FakeLiveSession(events)
    agent = apply_safety_policy_to_agent(
        Agent(
            name="live",
            model=FakeLiveModel(live),
            run_store=store,
            tools={"lookup": tool(name="lookup", schema=dict, execute=_failed_lookup)},
            approval_policy=lambda _: ApprovalDecision.require_human(),
        ),
        create_safety_policy(approval=False, budget=False),
    )
    result = stream_live_agent(agent=agent, idempotency_key="redacted")
    if terminal == "suspended":
        await result.collect()
    else:
        with pytest.raises(asyncio.CancelledError if terminal == "cancelled" else RuntimeError):
            await result.collect()
    state = await store.find_by_idempotency_key("redacted")
    assert state.status == terminal
    assert marker not in repr(state)
    if terminal != "cancelled":
        assert "[REDACTED]" in repr(state.metadata)
    assert live.closed


async def test_live_budget_accumulates_errors_before_dispatching_another_tool():
    live = FakeLiveSession([
        RealtimeToolCallEvent(tool_call=ToolCall(id=str(i), name="lookup", input={}))
        for i in range(3)
    ])
    calls = []

    async def lookup(payload):
        calls.append(payload)
        raise ValueError("temporary")

    agent = apply_safety_policy_to_agent(
        Agent(name="live", model=FakeLiveModel(live), tools={"lookup": tool(name="lookup", schema=dict, execute=lookup)}),
        create_safety_policy(approval=False, budget=create_budget_guard(max_tool_errors=1)),
    )
    with pytest.raises(GuardrailTripwireTriggered, match="tool errors"):
        await stream_live_agent(agent=agent).collect()
    assert len(calls) == 2
    assert len(live.sent_tool_results) == 1
