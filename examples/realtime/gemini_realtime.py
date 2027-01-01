from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import wave
from pathlib import Path

EXAMPLES_ROOT = Path(__file__).resolve().parents[1]
if str(EXAMPLES_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_ROOT))

from _bootstrap import load_dotenv_if_available

load_dotenv_if_available()

from zhivex_ai import create_gemini
from zhivex_ai.experimental.media import GeminiLiveSession
from zhivex_ai.live import (
    RealtimeAudioOutputEvent,
    RealtimeResponseCompletedEvent,
    RealtimeSessionConfig,
    RealtimeSessionEndedEvent,
    RealtimeTextDeltaEvent,
    RealtimeTranscriptEvent,
)

GEMINI_LIVE_OUTPUT_SAMPLE_RATE_HZ = 24_000
PCM_SAMPLE_WIDTH_BYTES = 2


def _write_pcm_wav(chunks: list[bytes]) -> Path:
    with tempfile.NamedTemporaryFile(prefix="gemini-live-", suffix=".wav", delete=False) as handle:
        path = Path(handle.name)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(PCM_SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(GEMINI_LIVE_OUTPUT_SAMPLE_RATE_HZ)
        wav_file.writeframes(b"".join(chunks))
    return path


async def main() -> None:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit('Missing GOOGLE_API_KEY. Export it or put it in a local ".env" file.')

    provider = create_gemini(api_key=api_key)
    model = os.getenv("GEMINI_LIVE_MODEL", "gemini-live-1")
    duplex = model == "gemini-live-duplex-1"
    try:
        session = await provider.realtime_model(model).connect(
            RealtimeSessionConfig(
                instructions="Greet me first in one short sentence." if duplex else "Keep responses short.",
                output_audio_media_type="audio/pcm",
                output_sample_rate_hz=GEMINI_LIVE_OUTPUT_SAMPLE_RATE_HZ,
            )
        )
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    try:
        frame = os.getenv("GEMINI_LIVE_FRAME")
        if frame and isinstance(session, GeminiLiveSession):
            await session.send_image(Path(frame).read_bytes())  # Beta: one JPEG frame per second at most.
        if not duplex:
            await session.send_text(
                "Describe what you see." if frame else "Explain what low latency means for voice assistants."
            )
        async with asyncio.timeout(15):
            await save_first_turn(session, duplex)
    except TimeoutError:
        print("Stopped after 15 seconds.")
    finally:
        await session.aclose()


async def save_first_turn(session, duplex: bool) -> None:
    audio_bytes = 0
    audio_chunks: list[bytes] = []
    printed_text = False
    async for event in session.event_stream():
        if isinstance(event, RealtimeTextDeltaEvent):
            print(event.text_delta, end="", flush=True)
            printed_text = True
            continue
        if isinstance(event, RealtimeTranscriptEvent) and event.role == "assistant" and event.is_final and event.text:
            if printed_text:
                print()
                printed_text = False
            print(f"Assistant transcript: {event.text}")
            continue
        if isinstance(event, RealtimeAudioOutputEvent):
            audio_bytes += len(event.audio)
            audio_chunks.append(event.audio)
            if duplex and audio_bytes >= GEMINI_LIVE_OUTPUT_SAMPLE_RATE_HZ * PCM_SAMPLE_WIDTH_BYTES * 5:
                print(_write_pcm_wav(audio_chunks))
                break
            continue
        if isinstance(event, RealtimeResponseCompletedEvent):
            if printed_text:
                print()
            if audio_bytes:
                print(f"[audio chunks received: {audio_bytes} bytes pcm]")
                print(f"[wav saved: {_write_pcm_wav(audio_chunks)}]")
            print(f"[turn complete: {event.reason}]")
            break
        if isinstance(event, RealtimeSessionEndedEvent):
            if printed_text:
                print()
            print(f"[session ended: {event.reason}]")
            break


if __name__ == "__main__":
    asyncio.run(main())
