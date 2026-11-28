from typing import Callable

def retry_with_feedback(
    llm,
    prompt,
    validator,
    max_retries=2,
    allowed_values=None,
):

    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    current_prompt = prompt

    for attempt in range(max_retries + 1):

        response = llm(current_prompt).strip()

        if validator(response):
            return response

        if attempt == max_retries:
            break

        current_prompt = f"""
{prompt}

Your previous response was invalid:
{response}

Please correct your answer.
Return ONLY one of:
{", ".join(allowed_values) if allowed_values else "the valid values"}
"""

    raise ValueError(
        "LLM returned invalid output after retries"
    )