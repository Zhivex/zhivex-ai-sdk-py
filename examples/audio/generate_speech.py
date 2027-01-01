from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
import wave

EXAMPLES_ROOT = Path(__file__).resolve().parents[1]
if str(EXAMPLES_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_ROOT))

from _bootstrap import load_dotenv_if_available

from zhivex_ai import create_gemini, create_openai, generate_speech

load_dotenv_if_available()


def save_wave(path: Path, pcm: bytes, *, channels: int = 1, rate: int = 24_000, sample_width: int = 2) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(rate)
        wav_file.writeframes(pcm)


async def main() -> None:
    output_path = Path(__file__).with_name("speech.wav")
    if os.getenv("SPEECH_PROVIDER") == "openai":
        # Requires zhivex-ai-sdk[realtime]. Realtime speech already returns WAV.
        result = await generate_speech(
            model=create_openai().speech_model("gpt-realtime-2.1-mini"),
            input="Zhivex AI SDK makes provider switching easier.",
            voice="marin",
        )
        output_path.write_bytes(result.audio)
        print(f"saved {output_path}", result.media_type)
        return

    provider = create_gemini(api_key=os.getenv("GOOGLE_API_KEY"))
    result = await generate_speech(
        model=provider.speech_model("gemini-3.8-flash-tts"),
        input="Zhivex AI SDK makes provider switching easier.",
        voice="Kore",
    )

    save_wave(output_path, result.audio)
    print(f"saved {output_path}", result.media_type)


if __name__ == "__main__":
    asyncio.run(main())
