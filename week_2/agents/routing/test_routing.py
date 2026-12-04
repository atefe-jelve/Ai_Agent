
import pytest

from routing import run_routing

@pytest.mark.parametrize(
    "message, category",
    [
        ("My API returns 500", "technical"),
        ("I need a refund", "payment"),
        ("Where is my order?", "order"),
        ("What are your working hours?", "general"),
    ],
)
def test_routing(message, category):

    def fake_llm(prompt):
        return category

    result = run_routing(message, fake_llm)

    assert result["category"] == category
    assert result["response"]