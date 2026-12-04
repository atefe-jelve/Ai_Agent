
import json

from agent_tools import (
    TOOLS,
    get_order_status,
    get_shipping_status,
)


def execute_tool(tool_call) -> dict:
    name = tool_call.function.name

    # Parse tool arguments
    try:
        arguments = json.loads(
            tool_call.function.arguments
        )
    except (json.JSONDecodeError, TypeError):
        return {"error": "Invalid JSON arguments"}

    if not isinstance(arguments, dict):
        return {"error": "Arguments must be an object"}

    # Validate tool name and parameters
    if name == "get_order_status":
        if (
            set(arguments) != {"order_id"}
            or type(arguments["order_id"]) is not int
        ):
            return {"error": "Invalid order_id"}

        return get_order_status(
            arguments["order_id"]
        )

    if name == "get_shipping_status":
        if (
            set(arguments) != {"tracking_code"}
            or not isinstance(
                arguments["tracking_code"], str
            )
            or not arguments["tracking_code"].strip()
        ):
            return {"error": "Invalid tracking_code"}

        return get_shipping_status(
            arguments["tracking_code"]
        )

    return {"error": "Unknown tool"}


def run_agent(
    message: str,
    client,
    model: str,
    max_steps: int = 5,
) -> dict:

    if not message.strip():
        raise ValueError("Message cannot be empty")

    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    messages = [
        {
            "role": "system",
            "content": (
                "You are an order support assistant. "
                "Use tools to verify order and shipping status. "
                "Never invent order information. "
                "Do not expose other customers' data."
            ),
        },
        {
            "role": "user",
            "content": message,
        },
    ]

    history = []

    for step in range(max_steps):

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        assistant_message = response.choices[0].message

        # If no tool call is needed, finish
        if not assistant_message.tool_calls:
            return {
                "answer": assistant_message.content or "",
                "steps": step + 1,
                "history": history,
                "status": "completed",
            }

        messages.append(
            assistant_message.model_dump(
                exclude_none=True
            )
        )

        # Execute every requested tool
        for tool_call in assistant_message.tool_calls:

            result = execute_tool(tool_call)

            history.append({
                "tool": tool_call.function.name,
                "result": result,
            })

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result),
            })

    return {
        "answer": None,
        "steps": max_steps,
        "history": history,
        "status": "max_steps_reached",
    }