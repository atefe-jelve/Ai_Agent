import asyncio

from openrouter_client import async_call_llm
from voting_workflow import run_voting

async def main():

    message = (
        "I paid for my order, "
        "but it hasn't arrived."
    )

    result = await run_voting(
        message=message,
        llm=async_call_llm,
        num_votes=3,
    )

    print(result)

if __name__ == "__main__":
    asyncio.run(main())