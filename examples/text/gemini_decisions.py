"""Beta Gemini Decisions. Set GEMINI_API_KEY before running."""

import asyncio

from zhivex_ai import create_gemini


async def main() -> None:
    decisions = create_gemini().native.decisions()
    result = await decisions.create(
        {
            "model": "gemini-decision-2",
            "input": "The parcel arrived on time but the glass was cracked.",
            "questions": {
                "damage": {
                    "type": "noul",
                    "instructions": "Does the customer report damage?",
                },
                "late": {"type": "noul", "instructions": "Was the delivery late?"},
            },
        }
    )
    for key, answer in result["answers"].items():
        print(key, answer["noul"])


if __name__ == "__main__":
    asyncio.run(main())
