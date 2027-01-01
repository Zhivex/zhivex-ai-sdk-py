import asyncio

from pydantic import BaseModel

from zhivex_ai import ParseError, ValidationError, create_openai, generate_object


class Summary(BaseModel):
    title: str
    sentiment: str


async def main() -> None:
    provider = create_openai()
    try:
        # mode="auto" uses native structured output when available. Otherwise,
        # or with mode="prompted", the JSON Schema is sent in the prompt.
        result = await generate_object(
            model=provider("gpt-5.6-terra"),
            prompt="Return a JSON summary for: Zhivex AI SDK helps unify multiple LLM providers.",
            schema=Summary,
            mode="auto",
        )
    except (ParseError, ValidationError) as error:
        print(f"No valid summary: {error}")
        return
    print(result.object.model_dump())


if __name__ == "__main__":
    asyncio.run(main())
