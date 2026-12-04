from agent_loop import run_agent
from openrouter_client import client, MODEL

result = run_agent(
    message=(
        "My order 123 has not arrived. "
        "Can you check its shipping status?"
    ),
    client=client,
    model=MODEL,
    max_steps=5,
)

print("Status:", result["status"])
print("Answer:", result["answer"])
print("History:", result["history"])