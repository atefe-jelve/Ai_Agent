
import pytest

from workflow import run_workflow

@pytest.mark.parametrize(
    "message, expected_category",
    [
        ("Where is my order?", "order"),
        ("I need a refund.", "payment"),
        ("How can I contact support?", "general"),
        ("My delivery is late.", "order"),
    ],
)
def test_routing(message, expected_category):
    result = run_workflow(message)

    assert result["category"] == expected_category
    assert result["response"]