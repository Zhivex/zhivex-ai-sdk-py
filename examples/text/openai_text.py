import asyncio
import os

from zhivex_ai import ReasoningConfig, create_openai, generate_text


async def main() -> None:
    provider = create_openai()
    model_id = os.getenv("OPENAI_MODEL", "gpt-6.3-astra")
    result = await generate_text(
        model=provider(model_id),
        prompt="Explain Zhivex AI SDK in one sentence.",
        reasoning=ReasoningConfig(effort="low") if model_id == "gpt-6.3-astra" else None,
        max_tokens=256,
    )
    print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
