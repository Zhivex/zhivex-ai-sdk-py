from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path

from zhivex_ai import ReasoningConfig, create_meta, generate_text, tool, user


async def main() -> None:
    # Set ZHIVEX_EXAMPLE_META_MODEL=muse-spark-1.3 for the Beta September model.
    model_id = os.getenv("ZHIVEX_EXAMPLE_META_MODEL", "muse-spark-1.2")
    meta = create_meta()  # Reads MODEL_API_KEY; defaults to https://api.meta.ai/v1.
    result = await generate_text(
        model=meta(model_id),
        prompt="Explain in one sentence what makes a provider API portable.",
        max_tokens=120,
    )
    print(result.text)

    # Optional Beta media call, for example ZHIVEX_EXAMPLE_META_IMAGE=map.png.
    if image_path := os.getenv("ZHIVEX_EXAMPLE_META_IMAGE"):
        generated = await meta.images().generate(prompt="A paper map of a small island", output_format="png")
        Path(image_path).write_bytes(base64.b64decode(generated.images[0].b64_json or ""))
        print("image:", image_path)

    # Tool loops use stateless Responses and carry reasoning across turns.
    weather = tool(
        name="weather",
        description="Current weather for a city.",
        schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
                "additionalProperties": False},
        execute=lambda args: {"summary": "sunny"},
    )
    first = await generate_text(
        model=meta(model_id),
        prompt="What is the weather in Buenos Aires?",
        tools={"weather": weather},
        reasoning=ReasoningConfig(effort="low"),
        max_steps=3,
    )
    print(first.text)
    follow_up = await generate_text(
        model=meta(model_id),
        messages=[*first.messages, user("Do I need an umbrella?")],
        reasoning=ReasoningConfig(effort="low"),
    )
    print(follow_up.text)


if __name__ == "__main__":
    asyncio.run(main())
