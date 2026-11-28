
import asyncio

from voting_workflow import run_voting

def test_majority_voting():

    responses = iter([
        "order",
        "payment",
        "order",
    ])

    async def fake_llm(prompt: str) -> str:
        await asyncio.sleep(0)
        return next(responses)

    result = asyncio.run(
        run_voting(
            message="My order is late",
            llm=fake_llm,
        )
    )

    assert result["category"] == "order"

    assert result["votes"] == {
        "order": 2,
        "payment": 1,
    }

    assert result["majority"] is True
    