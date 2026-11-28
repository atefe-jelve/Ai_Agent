
from typing import Callable

def analyze_sentiment(
    message: str,
    llm: Callable[[str], str]
) -> str:
    prompt = f"""
    Classify the sentiment of this customer message.

    Return ONLY one of:
    positive, negative, neutral

    Message:
    {message}
    """

    sentiment = llm(prompt).strip().lower()

    allowed = {"positive", "negative", "neutral"}

    if sentiment not in allowed:
        raise ValueError(
            f"Invalid sentiment: {sentiment}"
        )

    return sentiment

def summarize_ticket(
    message: str,
    sentiment: str,
    llm: Callable[[str], str]
) -> str:
    prompt = f"""
    Summarize this customer support ticket
    in one short sentence.

    Customer sentiment: {sentiment}
    Customer message: {message}
    """

    summary = llm(prompt).strip()

    if not summary:
        raise ValueError("Empty summary")

    return summary

def generate_response(
    summary: str,
    sentiment: str,
    llm: Callable[[str], str]
) -> str:
    prompt = f"""
    Write a polite support response.

    Ticket summary: {summary}
    Customer sentiment: {sentiment}

    Do not claim the issue has been resolved.
    Do not invent order status or delivery details.
    """

    response = llm(prompt).strip()

    if not response:
        raise ValueError("Empty response")

    return response

def run_chain(
    message: str,
    llm: Callable[[str], str]
) -> dict:

    if not message.strip():
        raise ValueError("Message cannot be empty")

    sentiment = analyze_sentiment(message, llm)

    summary = summarize_ticket(
        message, sentiment, llm
    )

    response = generate_response(
        summary, sentiment, llm
    )

    return {
        "sentiment": sentiment,
        "summary": summary,
        "response": response,
    }