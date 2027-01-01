from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

EXAMPLES_ROOT = Path(__file__).resolve().parents[1]
if str(EXAMPLES_ROOT) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_ROOT))

from _bootstrap import load_dotenv_if_available

load_dotenv_if_available()

from zhivex_ai import FilePart, ModelMessage, ReasoningConfig, TextPart, create_deepseek, generate_object, generate_text, hosted_tool  # noqa: E402
from zhivex_ai.experimental.media import deepseek_tools  # noqa: E402


class ProviderSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    supports_reasoning: bool
    supports_tools: bool


async def main() -> None:
    # The Beta Responses route sends a native JSON Schema for structured output.
    deepseek = create_deepseek(api_mode="responses" if os.getenv("DEEPSEEK_API_MODE") == "responses" else "chat")
    model_id = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
    model = deepseek.native.language_model(model_id)

    reasoned = await generate_text(
        model=model,
        prompt="Explain DeepSeek support in Zhivex AI SDK in one sentence.",
        reasoning=ReasoningConfig(effort="high"),
    )
    print("reasoning:", reasoned.text)

    if os.getenv("DEEPSEEK_WEB") == "1":
        search = hosted_tool(name="search", provider="deepseek", type="deepseek_web_search")
        answer = await generate_text(
            model=model, tools={"search": search},
            prompt="Find the latest DeepSeek release notes and cite the sources.",
        )
        print(answer.text)

    if document := os.getenv("DEEPSEEK_DOCUMENT"):
        path = Path(document)
        uploaded = await deepseek.files().upload(data=path.read_bytes(), filename=path.name)
        try:
            answer = await generate_text(model=model, messages=[ModelMessage(role="user", parts=[
                FilePart(file_id=uploaded.id), TextPart(text="Summarize this document."),
            ])])
            print(answer.text)
        finally:
            await deepseek.files().delete(uploaded.id)

    structured = await generate_object(
        model=model,
        schema=ProviderSummary,
        prompt="Return a JSON summary of DeepSeek support: provider DeepSeek, reasoning true, tools true.",
        reasoning=ReasoningConfig(effort="none"),
    )
    print("structured:", structured.object.model_dump())

    if os.getenv("DEEPSEEK_SEARCH") == "1":
        found = await deepseek_tools(deepseek).search("DeepSeek release notes", count=3)
        for hit in found.results:
            print("search:", hit.get("title"), hit.get("url"))


if __name__ == "__main__":
    asyncio.run(main())
