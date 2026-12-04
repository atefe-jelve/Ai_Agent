
from openrouter_client import call_llm
from routing import run_routing

messages = [
    "My API returns 500 Internal Server Error",
    "I paid twice for my order",
    "Where is my package?",
    "What are your working hours?",
    "I paid for my order but it has not arrived.",
]

for message in messages:

    result = run_routing(
        message=message,
        llm=call_llm,
    )

    print(result)
