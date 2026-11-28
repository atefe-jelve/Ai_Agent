
from feedback_retry import retry_with_feedback

def test_retry_with_feedback():

    prompts = []

    def fake_llm(prompt: str) -> str:

        prompts.append(prompt)

        if len(prompts) == 1:
            return "angry"

        return "negative"

    result = retry_with_feedback(
        llm=fake_llm,
        prompt="Classify customer sentiment",
        validator=lambda value: value in {
            "positive",
            "negative",
            "neutral",
        },
        max_retries=2,
    )

    assert result == "negative"

    assert len(prompts) == 2

    assert "angry" in prompts[1]

    assert "previous response was invalid" in (
        prompts[1].lower()
    )




import pytest

def test_retry_exhausted():

    calls = 0

    def fake_llm(prompt: str) -> str:
        nonlocal calls

        calls += 1
        return "invalid"

    with pytest.raises(
        ValueError,
        match="LLM returned invalid output"
    ):
        retry_with_feedback(
            llm=fake_llm,
            prompt="Classify sentiment",
            validator=lambda value: value == "negative",
            max_retries=2,
        )

    assert calls == 3