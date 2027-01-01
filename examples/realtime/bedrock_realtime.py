"""Experimental Nova Sonic session. Install aws-sdk-bedrock-runtime[awscrt] and set AWS credentials."""

import asyncio
import os

from zhivex_ai.experimental import (
    RealtimeAudioOutputEvent,
    RealtimeResponseCompletedEvent,
    RealtimeSessionConfig,
    RealtimeSessionEndedEvent,
    RealtimeTextDeltaEvent,
    RealtimeTranscriptEvent,
    create_bedrock,
)


async def main() -> None:
    provider = create_bedrock(region=os.getenv("AWS_REGION", "us-east-1"))
    session = await provider.realtime_model("amazon.nova-2-5-sonic").connect(
        RealtimeSessionConfig(
            instructions="Act as a voice assistant.",
            input_audio_media_type="audio/pcm",
            output_audio_media_type="audio/pcm",
            input_sample_rate_hz=16000,
            output_sample_rate_hz=24000,
        )
    )
    try:
        # The session streams silence until you call send_audio with PCM frames.
        await session.send_text("Hello there.")
        audio_bytes = 0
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
                continue
            if isinstance(event, RealtimeResponseCompletedEvent):
                if printed_text:
                    print()
                if audio_bytes:
                    print(f"[audio chunks received: {audio_bytes} bytes pcm]")
                print(f"[turn complete: {event.reason}]")
                break
            if isinstance(event, RealtimeSessionEndedEvent):
                if printed_text:
                    print()
                print(f"[session ended: {event.reason}]")
                break
    finally:
        await session.aclose()


asyncio.run(main())
