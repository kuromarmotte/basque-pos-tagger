import json
import random
from pathlib import Path

import ollama


UPOS_LABELS = {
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


def validate_synthetic_sentence(sentence: dict) -> bool:
    """Validate the structure and UPOS labels of one sentence."""

    if not isinstance(sentence, dict):
        raise ValueError("The sentence must be a dictionary.")

    if "tokens" not in sentence or "upos_tags" not in sentence:
        raise ValueError("Missing 'tokens' or 'upos_tags'.")

    tokens = sentence["tokens"]
    tags = sentence["upos_tags"]

    if not isinstance(tokens, list) or not isinstance(tags, list):
        raise ValueError("'tokens' and 'upos_tags' must be lists.")

    if not tokens:
        raise ValueError("The sentence is empty.")

    if len(tokens) != len(tags):
        raise ValueError("The number of tokens and UPOS tags differs.")

    if any(not isinstance(token, str) or not token.strip() for token in tokens):
        raise ValueError("Invalid or empty token.")

    if any(not isinstance(tag, str) for tag in tags):
        raise ValueError("Every UPOS tag must be a string.")

    invalid_labels = set(tags) - UPOS_LABELS

    if invalid_labels:
        raise ValueError(f"Unknown UPOS labels: {sorted(invalid_labels)}")

    return True


def validate_synthetic_dataset(dataset: list[dict]) -> bool:
    """Validate all sentences in a synthetic dataset."""

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("The dataset must be a non-empty list.")

    for index, sentence in enumerate(dataset):
        try:
            validate_synthetic_sentence(sentence)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid sentence at index {index}: {error}") from error

    return True


def build_generation_prompt(
    examples: list[dict],
    n_sentences: int = 10,
) -> str:
    """Build a prompt for direct synthetic Basque sentence generation."""

    examples_text = ""

    for index, example in enumerate(examples, start=1):
        examples_text += (
            f"\nExample {index}:\n"
            f"Tokens: {example['tokens']}\n"
            f"UPOS: {example['upos_tags']}\n"
        )

    return f"""
You are generating synthetic linguistic data for Basque POS tagging.

Generate exactly {n_sentences} NEW and distinct Basque sentences.

Use the following annotated corpus examples to understand Basque,
tokenization conventions and Universal Dependencies UPOS annotation.

{examples_text}

Requirements:
- Write natural and grammatically plausible Basque.
- Generate sentences that differ in vocabulary and structure.
- Do not copy or slightly modify the examples.
- Do not repeat sentences within your response.
- Tokenize each sentence into individual orthographic tokens.
- Assign exactly one UPOS tag to each token.
- Punctuation must be a separate token.
- Use only these UPOS labels:
ADJ, ADP, ADV, AUX, CCONJ, DET, INTJ, NOUN,
NUM, PART, PRON, PROPN, PUNCT, SCONJ, SYM, VERB, X.

Return only a JSON object in this format:

{{
    "sentences": [
        {{
            "tokens": ["..."],
            "upos_tags": ["..."]
        }}
    ]
}}
"""


def generate_synthetic_batch(
    prompt: str,
    model: str = "qwen3:8b",
) -> str:
    """Generate a synthetic batch using Ollama."""

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        format="json",
        options={"temperature": 0.7},
    )

    return response.message.content or ""


def save_synthetic_data(
    dataset: list[dict],
    output_dir: str | Path,
) -> None:
    """Save synthetic sentences as JSON and CoNLL-U."""

    validate_synthetic_dataset(dataset)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "synthetic_train.json"
    conllu_path = output_dir / "synthetic_train.conllu"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(dataset, file, ensure_ascii=False, indent=2)

    with conllu_path.open("w", encoding="utf-8") as file:
        for sentence_id, sentence in enumerate(dataset, start=1):
            file.write(f"# sent_id = synthetic-{sentence_id}\n")

            for token_id, (token, upos) in enumerate(
                zip(sentence["tokens"], sentence["upos_tags"]),
                start=1,
            ):
                file.write(f"{token_id}\t{token}\t_\t{upos}\t_\t_\t_\t_\t_\t_\n")

            file.write("\n")


def generate_synthetic_corpus(
    train_dataset: list[dict],
    target_size: int = 200,
    batch_size: int = 10,
    model: str = "qwen3:8b",
    output_dir: str | Path = "data/synthetic/B_llm_direct",
    seed: int = 42,
) -> list[dict]:
    """Generate and save a direct LLM-annotated synthetic corpus."""

    rng = random.Random(seed)
    output_dir = Path(output_dir)

    json_path = output_dir / "synthetic_train.json"

    if json_path.exists():
        with json_path.open("r", encoding="utf-8") as file:
            accepted = json.load(file)
    else:
        accepted = []

    if accepted:
        validate_synthetic_dataset(accepted)

    seen = {tuple(sentence["tokens"]) for sentence in accepted}

    attempts = 0

    while len(accepted) < target_size:
        attempts += 1

        examples = rng.sample(
            train_dataset,
            min(5, len(train_dataset)),
        )

        prompt = build_generation_prompt(
            examples,
            n_sentences=min(batch_size, target_size - len(accepted)),
        )

        try:
            raw_response = generate_synthetic_batch(prompt, model)
            generated = json.loads(raw_response)

            for sentence in generated.get("sentences", []):
                validate_synthetic_sentence(sentence)

                signature = tuple(sentence["tokens"])

                if signature not in seen:
                    seen.add(signature)
                    accepted.append(sentence)

                    if len(accepted) >= target_size:
                        break

        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            print(f"Batch {attempts} rejected: {error}")

        save_synthetic_data(accepted, output_dir)

        print(f"Batch {attempts} | Accepted: {len(accepted)}/{target_size}")

    return accepted[:target_size]
