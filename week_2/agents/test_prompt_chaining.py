from prompt_chaining import run_chain
import pytest


def fake_llm(prompt: str) -> str:

    if "Classify the sentiment" in prompt:
        return "negative"

    if "Summarize this customer" in prompt:
        return "Customer reports a delayed order."

    if "Write a polite support response" in prompt:
        return "We are sorry for the delay."

    raise ValueError("Unexpected prompt")

def test_prompt_chaining():

    result = run_chain(
        "My order is three days late!",
        fake_llm
    )

    assert result["sentiment"] == "negative"

    assert result["summary"] == (
        "Customer reports a delayed order."
    )

    assert result["response"] == (
        "We are sorry for the delay."
    )
    