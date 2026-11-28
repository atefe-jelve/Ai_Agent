
import asyncio
import time

from parallel_workflow import run_parallel

async def fake_llm(prompt: str) -> str:

    await asyncio.sleep(1)

    if "Classify customer sentiment" in prompt:
        return "negative"

    if "Classify the customer request" in prompt:
        return "order"

    if "Classify support priority" in prompt:
        return "high"

    raise ValueError("Unexpected prompt")

def test_parallel_workflow():

    start = time.perf_counter()

    result = asyncio.run(
        run_parallel(
            "My order is three days late!",
            fake_llm,
        )
    )

    elapsed = time.perf_counter() - start

    assert result == {
        "sentiment": "negative",
        "category": "order",
        "priority": "high",
    }

    print(f"\nExecution time: {elapsed:.2f}s")
