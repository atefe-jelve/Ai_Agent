import asyncio

from parallel_workflow import run_parallel
from openrouter_client import async_call_llm

async def main():

    message = """
    I paid for my order three days ago,
    but it hasn't arrived and nobody answers me.
    """

    result = await run_parallel(
        message=message,
        llm=async_call_llm,
    )

    print(result)

if __name__ == "__main__":
    asyncio.run(main())
    