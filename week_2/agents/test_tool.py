
import pytest

from tools import get_order_status


def test_existing_order():

    result = get_order_status(123)

    assert result["order_id"] == 123
    assert result["status"] == "shipped"


def test_missing_order():

    result = get_order_status(999)

    assert result == {
        "error": "Order not found"
    }


@pytest.mark.parametrize(
    "order_id, expected_status",
    [
        (123, "shipped"),
        (456, "processing"),
    ],
)
def test_order_status(order_id, expected_status):

    result = get_order_status(order_id)

    assert result["status"] == expected_status
    