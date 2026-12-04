
from types import SimpleNamespace
from unittest.mock import Mock

from agent_loop import run_agent


def test_agent_calls_tool_and_finishes():

    # First response: request a tool
    tool_call = SimpleNamespace(
        id="call_123",
        function=SimpleNamespace(
            name="get_order_status",
            arguments='{"order_id": 123}',
        ),
    )

    first_message = Mock()
    first_message.tool_calls = [tool_call]
    first_message.model_dump.return_value = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_123",
                "type": "function",
                "function": {
                    "name": "get_order_status",
                    "arguments": '{"order_id": 123}',
                },
            }
        ],
    }

    # Second response: final answer
    second_message = Mock()
    second_message.tool_calls = None
    second_message.content = "Your order has been shipped."

    client = Mock()

    client.chat.completions.create.side_effect = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(message=first_message)
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(message=second_message)
            ]
        ),
    ]

    result = run_agent(
        message="Where is order 123?",
        client=client,
        model="test-model",
    )

    assert result["status"] == "completed"

    assert result["steps"] == 2

    assert result["answer"] == (
        "Your order has been shipped."
    )

    assert result["history"][0]["tool"] == (
        "get_order_status"
    )

    assert (
        client.chat.completions.create.call_count == 2
    )


def test_agent_max_steps():

    tool_call = SimpleNamespace(
        id="call_123",
        function=SimpleNamespace(
            name="get_order_status",
            arguments='{"order_id": 123}',
        ),
    )

    message = Mock()
    message.tool_calls = [tool_call]
    message.model_dump.return_value = {
        "role": "assistant",
        "tool_calls": [],
    }

    client = Mock()
    client.chat.completions.create.return_value = (
        SimpleNamespace(
            choices=[
                SimpleNamespace(message=message)
            ]
        )
    )

    result = run_agent(
        message="Check order 123",
        client=client,
        model="test-model",
        max_steps=3,
    )

    assert result["status"] == "max_steps_reached"
    assert result["steps"] == 3

    assert (
        client.chat.completions.create.call_count == 3
    )