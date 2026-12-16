from __future__ import annotations

import asyncio
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from zhivex_ai import RunLimits

from scripts import certify_live_runtime


class LiveCertificationTests(IsolatedAsyncioTestCase):
    def test_recovery_preserves_parent_import_mode_for_tool_fingerprints(self) -> None:
        self.assertEqual(
            certify_live_runtime._resume_command()[1:], ["-m", "scripts.resume_live_certification"],
        )
        with patch.object(certify_live_runtime, "__package__", None):
            command = certify_live_runtime._resume_command()
            self.assertEqual(len(command), 2)
            self.assertTrue(command[1].endswith("resume_live_certification.py"))

    async def test_recovery_requires_explicit_text_model(self) -> None:
        result = await certify_live_runtime.probe("gemini", "test", "approval-allow-restart")
        self.assertEqual(result, {"status": "blocked", "reason": "missing_resume_model"})

    async def test_audio_roundtrip_requires_spoken_marker_without_text_prompt(self) -> None:
        class Connection:
            def __init__(self):
                self.queue = asyncio.Queue()
                self.sent = []

            async def send_json(self, payload):
                self.sent.append(payload)
                if payload.get("type") == "response.create":
                    await self.queue.put({"type": "response.output_audio.delta", "delta": "AQI="})
                    await self.queue.put({"type": "response.output_audio_transcript.done", "transcript": "Orbit seven"})
                    await self.queue.put({"type": "response.done", "response": {"status": "completed"}})

            async def recv_json(self):
                return await self.queue.get()

            async def close(self):
                pass

        connection = Connection()

        async def connect(*args, **kwargs):
            return connection

        with patch.dict("os.environ", {"OPENAI_API_KEY": "synthetic-test-key"}), patch.object(
            certify_live_runtime, "open_websocket_connection", connect,
        ):
            result = await certify_live_runtime.probe("openai", "test-model", "audio-roundtrip")
        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["marker_matched"])
        self.assertGreater(result["input_audio_bytes"], 4800)
        self.assertNotIn("conversation.item.create", [p["type"] for p in connection.sent])
        self.assertNotIn("orbit", json.dumps(connection.sent).lower())

    async def test_audio_evidence_counts_normalized_audio_and_closes_connection(self) -> None:
        class Connection:
            def __init__(self):
                self.queue = asyncio.Queue()
                self.closed = False

            async def send_json(self, payload):
                if payload.get("type") == "response.create":
                    await self.queue.put({"type": "response.output_audio.delta", "delta": "AQI="})
                    await self.queue.put({"type": "response.done", "response": {"status": "completed"}})

            async def recv_json(self):
                return await self.queue.get()

            async def close(self):
                self.closed = True

        connection = Connection()

        async def connect(*args, **kwargs):
            return connection

        with patch.dict("os.environ", {"OPENAI_API_KEY": "synthetic-test-key"}), patch.object(
            certify_live_runtime, "open_websocket_connection", connect,
        ):
            result = await certify_live_runtime.probe("openai", "test-model", "audio-output")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["audio_bytes"], 2)
        self.assertTrue(connection.closed)
        self.assertNotIn("synthetic-test-key", json.dumps(result))

    async def test_gemini_active_cancel_distinguishes_silence_from_cancellation(self) -> None:
        class Connection:
            def __init__(self):
                self.queue = asyncio.Queue()
                self.closed = False

            async def send_json(self, payload):
                if "setup" in payload:
                    await self.queue.put({"setupComplete": {}})
                if "clientContent" in payload:
                    await self.queue.put({"sessionResumptionUpdate": {"newHandle": "private-handle"}})
                    if with_audio:
                        await self.queue.put({"serverContent": {"modelTurn": {"parts": [
                            {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": "AQI="}}
                        ]}}})

            async def recv_json(self):
                return await self.queue.get()

            async def close(self):
                self.closed = True

        for with_audio in (False, True):
            connection = Connection()
            with (
                self.subTest(with_audio=with_audio),
                patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=True),
                patch.object(certify_live_runtime, "open_websocket_connection", new=AsyncMock(return_value=connection)),
                patch.object(certify_live_runtime, "RunLimits", return_value=RunLimits(max_wall_time_ms=500)),
            ):
                result = await asyncio.wait_for(
                    certify_live_runtime.probe("gemini", "gemini-3.8-live", "cancel-active"), timeout=3,
                )
                self.assertTrue(connection.closed)
                self.assertTrue(result["connections_closed"])
                self.assertNotIn("private-handle", json.dumps(result))
                self.assertEqual(result["status"], "passed" if with_audio else "failed")
                self.assertEqual(result["durable_status"], "cancelled" if with_audio else "failed")
                self.assertEqual(result["sent_events"]["clientContent"], 1)
                self.assertEqual(result["cancel_requested"], with_audio)
                if with_audio:
                    self.assertIsNotNone(result["first_audio_ms"])
                else:
                    self.assertIsNone(result["first_audio_ms"])
                    self.assertEqual(result["failure_stage"], "awaiting-first-audio")
                    self.assertEqual(result["diagnostic_code"], "AGENT_WALL_TIME_EXCEEDED")
                    self.assertEqual(result["error_type"], "RuntimeError")
                    self.assertEqual(result["events"]["error"], 1)

    async def test_missing_credentials_are_blocked_without_connecting(self) -> None:
        with patch.dict("os.environ", {}, clear=True), patch.object(
            certify_live_runtime, "open_websocket_connection",
        ) as connection:
            result = await certify_live_runtime.probe("openai", "test-model", "response")
        self.assertEqual(result, {"status": "blocked", "reason": "missing_credentials"})
        connection.assert_not_called()
