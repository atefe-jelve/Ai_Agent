
import json

from openrouter_client import client, MODEL
from tool_definitions import ORDER_TOOL
from tools import get_order_status


def execute_tool(tool_call) -> dict:

    name = tool_call.function.name

    if name != "get_order_status":
        raise ValueError(f"Unknown tool: {name}")

    arguments = json.loads(
        tool_call.function.arguments
    )

    if (
        not isinstance(arguments, dict)
        or type(arguments.get("order_id")) is not int
        or set(arguments) != {"order_id"}
    ):
        raise ValueError("Invalid tool arguments")

    return get_order_status(
        order_id=arguments["order_id"]
    )


def run_tool_calling(message: str) -> str:

    messages = [
        {
            "role": "user",
            "content": message,
        }
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=[ORDER_TOOL],
        tool_choice="auto",
    )

    assistant_message = response.choices[0].message

    if not assistant_message.tool_calls:
        return assistant_message.content or ""

    messages.append(
        assistant_message.model_dump(
            exclude_none=True
        )
    )

    for tool_call in assistant_message.tool_calls:

        result = execute_tool(tool_call)

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result),
        })

    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=[ORDER_TOOL],
        tool_choice="none",
    )

    return (
        final_response.choices[0].message.content
        or ""
    )