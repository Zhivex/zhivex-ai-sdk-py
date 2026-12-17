import asyncio
import os
from pathlib import Path

from zhivex_ai import AudioInput, create_gemini, create_openai, transcribe_audio


async def main() -> None:
    use_gemini = os.getenv("TRANSCRIBE_PROVIDER", "openai") == "gemini"
    provider = create_gemini() if use_gemini else create_openai()
    model_id = "gemini-transcribe-1" if use_gemini else "gpt-4o-transcribe"
    audio_path = Path(__file__).with_name("speech.wav")
    if not audio_path.exists():
        raise SystemExit(f"Add a WAV file at {audio_path} before running this example.")
    audio = AudioInput(
        data=audio_path.read_bytes(),
        media_type="audio/wav",
        filename=audio_path.name,
    )

    result = await transcribe_audio(
        model=provider.transcription_model(model_id),
        audio=audio,
    )
    print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
