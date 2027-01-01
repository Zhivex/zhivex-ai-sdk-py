import asyncio

from zhivex_ai import (
    create_circuit_breaker_middleware,
    create_openai,
    create_telemetry_middleware,
    generate_text,
    stream_text,
    wrap_language_model,
)


async def main() -> None:
    provider = create_openai()
    model = wrap_language_model(
        provider("gpt-5.6-terra"),
        [
            create_telemetry_middleware(
                on_event=lambda event: print("telemetry:", event["type"])
            ),
            create_circuit_breaker_middleware(failure_threshold=3),
        ],
    )

    result = await generate_text(
        model=model,
        prompt="Explain middleware in one sentence.",
    )
    print(result.text)

    # The same middleware chain also covers streams.
    async with stream_text(model=model, prompt="Explain a circuit breaker in one sentence.") as stream:
        async for chunk in stream.text_stream():
            print(chunk, end="")
        print()
        await stream.collect()


if __name__ == "__main__":
    asyncio.run(main())
