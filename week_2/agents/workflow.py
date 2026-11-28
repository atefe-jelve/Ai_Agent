
from enum import Enum

class TicketCategory(str, Enum):
    ORDER = "order"
    PAYMENT = "payment"
    GENERAL = "general"

def classify_ticket(message: str) -> TicketCategory:
    message = message.lower()

    if "order" in message or "delivery" in message:
        return TicketCategory.ORDER

    if "payment" in message or "refund" in message:
        return TicketCategory.PAYMENT

    return TicketCategory.GENERAL

def handle_order(message: str) -> str:
    return "Your request has been routed to order support."

def handle_payment(message: str) -> str:
    return "Your request has been routed to payment support."

def handle_general(message: str) -> str:
    return "Your request has been routed to general support."

def run_workflow(message: str) -> dict:
    category = classify_ticket(message)

    handlers = {
        TicketCategory.ORDER: handle_order,
        TicketCategory.PAYMENT: handle_payment,
        TicketCategory.GENERAL: handle_general,
    }

    response = handlers[category](message)

    return {
        "category": category.value,
        "response": response,
    }

if __name__ == "__main__":
    result = run_workflow(
        "My order has not been delivered."
    )

    print(result)
    