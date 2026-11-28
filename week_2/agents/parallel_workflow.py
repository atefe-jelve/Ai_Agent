
import asyncio
from typing import Awaitable, Callable

AsyncLLM = Callable[[str], Awaitable[str]]

async def analyze_sentiment(
    message: str,
    llm: AsyncLLM,
) -> str:
    prompt = f"""
    Classify customer sentiment.
    Return only: positive, negative, neutral.

    Message: {message}
    """

    return (await llm(prompt)).strip().lower()

async def detect_category(
    message: str,
    llm: AsyncLLM,
) -> str:
    prompt = f"""
    Classify the customer request.
    Return only: technical, payment, order, general.

    Message: {message}
    """

    return (await llm(prompt)).strip().lower()

async def detect_priority(
    message: str,
    llm: AsyncLLM,
) -> str:
    prompt = f"""
    Classify support priority.
    Return only: low, medium, high.

    Message: {message}
    """

    return (await llm(prompt)).strip().lower()

async def run_parallel(
    message: str,
    llm: AsyncLLM,
) -> dict:

    if not message.strip():
        raise ValueError("Message cannot be empty")

    sentiment, category, priority = await asyncio.gather(
        analyze_sentiment(message, llm),
        detect_category(message, llm),
        detect_priority(message, llm),
    )

    return {
        "sentiment": sentiment,
        "category": category,
        "priority": priority,
    }
