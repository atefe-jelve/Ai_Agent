
ORDER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": (
            "Get the current status of a customer's order "
            "using its numeric order ID."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "integer",
                    "description": "The numeric order ID",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
}