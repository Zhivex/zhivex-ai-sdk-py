"""Beta shared decisions. Set DECISION_PROVIDER (openai, gemini, vertex, qwen, ollama, vllm) and its credentials."""

import asyncio
import os

from zhivex_ai import create_gemini, create_openai, create_qwen, create_vertex, create_vllm
from zhivex_ai.experimental.decisions import ChoiceQuestion, PredicateQuestion, ScoreQuestion, create_decision_model, decide
from zhivex_ai.experimental.providers import create_ollama

PROVIDERS = {
    "openai": create_openai,
    "gemini": create_gemini,
    "vertex": lambda: create_vertex(location="global"),
    "qwen": create_qwen,  # Needs DASHSCOPE_WORKSPACE_ID.
    "ollama": create_ollama,
    "vllm": create_vllm,
}


async def main() -> None:
    provider = PROVIDERS[os.getenv("DECISION_PROVIDER", "openai")]()
    # Ollama and vLLM need DECISION_MODEL, for example "clef-2".
    model = create_decision_model(provider, os.getenv("DECISION_MODEL"))
    result = await decide(
        model=model,
        input={"ticket": "My card was charged twice and I need the money back today."},
        questions={
            "refund": PredicateQuestion("Does the customer ask for money back?"),
            "team": ChoiceQuestion(
                "Which team should handle this?",
                {"billing": "Charges and refunds", "technical": "Product errors", "other": "Anything else"},
            ),
            "urgency": ScoreQuestion("How urgent is this?", ["Can wait", "This week", "Today"]),
        },
    )
    for name, answer in result.answers.items():
        if answer.type == "predicate":
            print(name, f"{answer.probability:.2f}")
        elif answer.type == "choice":
            print(name, answer.choice, answer.confidence)
        elif answer.type == "score":
            print(name, f"{answer.score:.2f}", answer.levels[round(answer.score)])
        else:
            print(name, "refused", answer.reason or "")


if __name__ == "__main__":
    asyncio.run(main())
