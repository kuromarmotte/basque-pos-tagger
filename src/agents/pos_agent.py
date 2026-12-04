import json

import ollama


def build_annotation_prompt(sentence: dict) -> str:
    """Build a prompt for UPOS annotation."""

    tokens = sentence["tokens"]

    return f"""
Assign one Universal POS (UPOS) tag to each token.

Tokens:
{json.dumps(tokens, ensure_ascii=False)}

Use only these labels:
ADJ, ADP, ADV, AUX, CCONJ, DET, INTJ, NOUN, NUM, PART, PRON, PROPN, PUNCT, SCONJ, SYM, VERB, X.

Return only a JSON object in this format:
{{
    "upos_tags": ["tag1", "tag2", "..."]
}}
"""


def annotate_basque_sentence(
    sentence: dict,
    model: str = "qwen3:8b",
    temperature: float = 0.0,
) -> dict:
    """Annotate a Basque sentence with UPOS tags."""

    tokens = sentence.get("tokens")

    if not isinstance(tokens, list) or not tokens:
        raise ValueError("The sentence must contain a non-empty token list.")

    prompt = build_annotation_prompt(sentence)

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        format="json",
        options={"temperature": temperature},
    )

    raw_response = response.message.content or ""

    try:
        annotation = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError("Qwen returned invalid JSON.") from error

    if not isinstance(annotation, dict):
        raise ValueError("The annotation must be a JSON object.")

    upos_tags = annotation.get("upos_tags")

    if not isinstance(upos_tags, list):
        raise ValueError("The annotation must contain a UPOS tag list.")

    if len(upos_tags) != len(tokens):
        raise ValueError("The number of UPOS tags does not match the number of tokens.")

    valid_labels = {
        "ADJ",
        "ADP",
        "ADV",
        "AUX",
        "CCONJ",
        "DET",
        "INTJ",
        "NOUN",
        "NUM",
        "PART",
        "PRON",
        "PROPN",
        "PUNCT",
        "SCONJ",
        "SYM",
        "VERB",
        "X",
    }

    if any(tag not in valid_labels for tag in upos_tags):
        raise ValueError("The annotation contains an invalid UPOS label.")

    annotated_sentence = {
        "tokens": tokens,
        "upos_tags": upos_tags,
    }

    trace = {
        "agent": "pos_annotation",
        "model": model,
        "raw_response": raw_response,
    }

    return {
        "sentence": annotated_sentence,
        "trace": trace,
    }
