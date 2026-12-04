
from typing import Callable

from feedback_retry import retry_with_feedback

CATEGORIES = {
    "technical",
    "payment",
    "order",
    "general",
}

def classify_request(
    message: str,
    llm: Callable[[str], str],
    allowed_values=sorted(CATEGORIES),
) -> str:

    prompt = f"""
Classify the following customer request.

Available categories:
- technical: software errors, bugs, API problems
- payment: payment failures, refunds
- order: order status, delivery
- general: other questions

Return ONLY the category name.

Customer message:
{message}
"""

    category = retry_with_feedback(
        llm=llm,
        prompt=prompt,
        validator=lambda value: value.lower() in CATEGORIES,
        max_retries=2,
    )

    return category.lower()

def handle_technical(message: str) -> str:
    return "Forwarded to technical support"

def handle_payment(message: str) -> str:
    return "Forwarded to payment support"

def handle_order(message: str) -> str:
    return "Forwarded to order support"

def handle_general(message: str) -> str:
    return "Forwarded to general support"

def run_routing(
    message: str,
    llm: Callable[[str], str],
) -> dict:

    if not message.strip():
        raise ValueError("Message cannot be empty")

    category = classify_request(message, llm)

    handlers = {
        "technical": handle_technical,
        "payment": handle_payment,
        "order": handle_order,
        "general": handle_general,
    }

    response = handlers[category](message)

    return {
        "category": category,
        "response": response,
    }