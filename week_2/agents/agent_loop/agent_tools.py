
ORDERS = {
    123: {
        "order_id": 123,
        "status": "shipped",
        "tracking_code": "TRK-123",
    },
    456: {
        "order_id": 456,
        "status": "processing",
        "tracking_code": None,
    },
}

SHIPMENTS = {
    "TRK-123": {
        "status": "in_transit",
        "last_location": "Tehran warehouse",
    }
}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": (
                "Retrieve an order's current status "
                "and tracking code using its order ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "integer",
                        "description": "Numeric order ID",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_shipping_status",
            "description": (
                "Retrieve shipping information using "
                "a tracking code obtained from an order."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tracking_code": {
                        "type": "string",
                        "description": "Shipment tracking code",
                    }
                },
                "required": ["tracking_code"],
                "additionalProperties": False,
            },
        },
    },
]


def get_order_status(order_id: int) -> dict:
    return ORDERS.get(
        order_id,
        {"error": "Order not found"},
    )


def get_shipping_status(tracking_code: str) -> dict:
    return SHIPMENTS.get(
        tracking_code,
        {"error": "Shipment not found"},
    )