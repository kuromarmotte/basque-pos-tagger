import json
import random

import ollama


def build_generation_prompt(example: dict) -> str:
    """Build a simple prompt from one UD example."""

    example_text = " ".join(example["tokens"])

    return f"""
Generate one new Basque sentence inspired by this example:

{example_text}

Return only a JSON object:
{{
    "tokens": ["token1", "token2", "..."]
}}
"""


def generate_basque_sentence(
    train_dataset: list[dict],
    model: str = "qwen3:8b",
    temperature: float = 0.7,
    seed: int | None = None,
) -> dict:
    """Generate one unannotated Basque sentence using a UD example."""

    if not train_dataset:
        raise ValueError("The original training dataset is empty.")

    rng = random.Random(seed)
    example = rng.choice(train_dataset)

    prompt = build_generation_prompt(example)

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        format="json",
        options={"temperature": temperature},
    )

    raw_response = response.message.content or ""

    try:
        generated = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError("Qwen returned invalid JSON.") from error

    if not isinstance(generated, dict):
        raise ValueError("The generated response must be a JSON object.")

    tokens = generated.get("tokens")

    if not isinstance(tokens, list) or not tokens:
        raise ValueError("The generated sentence must contain a non-empty token list.")

    if any(not isinstance(token, str) or not token.strip() for token in tokens):
        raise ValueError("The generated sentence contains an invalid token.")

    sentence = {"tokens": tokens}

    trace = {
        "agent": "generation",
        "model": model,
        "example": example["tokens"],
        "raw_response": raw_response,
    }

    return {
        "sentence": sentence,
        "trace": trace,
    }
