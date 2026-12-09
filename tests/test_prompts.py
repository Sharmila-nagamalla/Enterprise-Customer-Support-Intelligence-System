
from src.prompts.templates import build_prompt


def test_prompt_contains_question():

    prompt = build_prompt(
        "Where is my refund?",
        "Refund policy context"
    )

    assert "Where is my refund?" in prompt

    assert "Refund policy context" in prompt

    assert "Do not provide private chain-of-thought" in prompt
