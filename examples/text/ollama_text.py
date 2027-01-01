import asyncio
import os

from zhivex_ai import AudioInput, generate_speech, generate_text, transcribe_audio
from zhivex_ai.experimental import create_ollama


async def main() -> None:
    provider = create_ollama(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    )
    result = await generate_text(
        model=provider.native.language_model(os.getenv("OLLAMA_MODEL", "llama3.2")),
        prompt="Explain Zhivex AI SDK in one sentence.",
    )
    print(result.text)

    # Optional Experimental audio round trip, for example OLLAMA_SPEECH_MODEL=phonon.
    if speech_model := os.getenv("OLLAMA_SPEECH_MODEL"):
        speech = await generate_speech(model=provider.native.speech_model(speech_model), input=result.text)
        transcript = await transcribe_audio(
            model=provider.native.transcription_model(os.getenv("OLLAMA_TRANSCRIBE_MODEL", "gemma4:e2b")),
            audio=AudioInput(data=speech.audio, media_type=speech.media_type),
        )
        print("transcript:", transcript.text)


if __name__ == "__main__":
    asyncio.run(main())
