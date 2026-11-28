
import pytest

from routing import run_routing


@pytest.mark.parametrize(
    "message, expected_category",
    [
        (
            "My API returns 500",
            "technical",
        ),
        (
            "I need a refund",
            "payment",
        ),
        (
            "My order has not arrived",
            "order",
        ),
        (
            "I paid but my order has not arrived",
            "order",
        ),
    ],
)
def test_routing_evaluation(message, expected_category):

    def fake_llm(prompt):
        return "payment"

    result = run_routing(message, fake_llm)

    assert result["category"] == expected_category