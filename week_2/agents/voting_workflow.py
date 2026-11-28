
import asyncio
from collections import Counter
from typing import Awaitable, Callable


AsyncLLM = Callable[[str], Awaitable[str]]

CATEGORIES = {
    "technical",
    "payment",
    "order",
    "general",
}


async def classify(
    message: str,
    llm: AsyncLLM,
) -> str:

    prompt = f"""
Classify this customer message.

Return only one category:
technical, payment, order, general

Message:
{message}
"""

    result = (await llm(prompt)).strip().lower()

    if result not in CATEGORIES:
        raise ValueError(
            f"Invalid category: {result}"
        )

    return result


async def run_voting(
    message: str,
    llm: AsyncLLM,
    num_votes: int = 3,
) -> dict:

    if not message.strip():
        raise ValueError("Message cannot be empty")

    if num_votes < 1:
        raise ValueError("num_votes must be positive")

    results = await asyncio.gather(
        *[
            classify(message, llm)
            for _ in range(num_votes)
        ]
    )

    counter = Counter(results)

    category, votes = counter.most_common(1)[0]

    majority = votes > num_votes / 2

    return {
        "category": category if majority else None,
        "votes": dict(counter),
        "majority": majority,
    }
