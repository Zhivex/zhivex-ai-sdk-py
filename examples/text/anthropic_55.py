"""Claude 5.5 and 5.6 reasoning controls on the direct Anthropic API (requires a key)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap  # noqa: E402,F401

from zhivex_ai import ReasoningConfig, aclose_default_clients, create_anthropic, generate_text  # noqa: E402


async def main() -> None:
    # API version 2026-10-21 removes temperature, top_p and top_k.
    # "error" fails loudly if earlier history changes; use "drop_block" to recover.
    provider = create_anthropic(anthropic_version="2026-10-21", prefix_mismatch_behavior="error")
    try:
        opus = await generate_text(
            model=provider("claude-opus-5-5"),
            prompt="Explain why idempotent operations simplify retries, in two sentences.",
            reasoning=ReasoningConfig(effort="medium"),
            max_tokens=1024,
        )
        print(opus.text)
        sonnet = await generate_text(
            model=provider("claude-sonnet-5-5"),
            prompt="Rewrite this concisely: We will try again if the operation fails.",
            reasoning=ReasoningConfig(effort="none"),
            max_tokens=1024,
        )
        print(sonnet.text)
        haiku = await generate_text(
            model=provider("claude-haiku-5-5"),
            prompt="Classify this support ticket in one word: refund request.",
            reasoning=ReasoningConfig(effort="low"),
            max_tokens=256,
        )
        print(haiku.text)
        # Claude 5.6 keeps thinking on; use "low" where Sonnet 5.5 took "none".
        sonnet56 = await generate_text(
            model=provider("claude-sonnet-5-6"),
            prompt="Rewrite this concisely: We will try again if the operation fails.",
            reasoning=ReasoningConfig(effort="low"),  # max_tokens defaults to 16000
        )
        print(sonnet56.text)
    finally:
        await aclose_default_clients()


if __name__ == "__main__":
    asyncio.run(main())
