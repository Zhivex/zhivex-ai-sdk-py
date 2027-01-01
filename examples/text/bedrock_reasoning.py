"""Experimental Bedrock reasoning. Set AWS_REGION and AWS_BEARER_TOKEN_BEDROCK before running."""

import asyncio
import os

from zhivex_ai import ReasoningConfig, generate_object, generate_text
from zhivex_ai.experimental import create_bedrock

SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}


async def main() -> None:
    # "auto" picks Responses for GPT and Ergo and Chat Completions for Kimi.
    bedrock = create_bedrock(api_mode="auto")
    model = bedrock.native.language_model(os.getenv("BEDROCK_MODEL", "global.moonshotai.kimi-k3.2-flash"))
    reasoning = ReasoningConfig(effort="low")

    result = await generate_text(model=model, prompt="Why is the sky blue?", reasoning=reasoning, max_tokens=8192)
    print(result.text)

    summary = await generate_object(
        model=model, prompt=f"Summarize in five words: {result.text}", schema=SCHEMA, reasoning=reasoning,
        max_tokens=8192,
    )
    print(summary.object["summary"])


if __name__ == "__main__":
    asyncio.run(main())
