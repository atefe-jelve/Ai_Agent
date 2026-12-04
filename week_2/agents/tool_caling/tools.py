
# tools.py

ORDERS = {
    123: {
        "order_id": 123,
        "status": "shipped",
        "total": 250000,
    },
    456: {
        "order_id": 456,
        "status": "processing",
        "total": 180000,
    },
}


def get_order_status(order_id: int) -> dict:
    order = ORDERS.get(order_id)

    if order is None:
        return {
            "error": "Order not found"
        }

    return order
