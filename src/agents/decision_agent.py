
import json

import ollama

from src.tools.corpus_tools import (
    check_examples,
    get_token_contexts,
    lookup_token,
)


UPOS_LABELS = {
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ",
    "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
    "SCONJ", "SYM", "VERB", "X",
}


def collect_linguistic_evidence(
    token: str,
    qwen_tag: str,
    xlmr_tag: str,
    train_dataset: list[dict],
) -> dict:
    """Collect corpus evidence for a token with conflicting predictions."""

    return {
        "token": token,
        "observed_uses": lookup_token(token, train_dataset),
        "contexts": get_token_contexts(token, train_dataset),
        "qwen_tag_examples": check_examples([qwen_tag], train_dataset),
        "xlmr_tag_examples": check_examples([xlmr_tag], train_dataset),
    }


def build_decision_prompt(
    tokens: list[str],
    qwen_tags: list[str],
    xlmr_tags: list[str],
    disagreements: list[dict],
    evidence: list[dict],
) -> str:
    """Build a contextual prompt with a restricted decision scope."""

    sentence_context = [
        {
            "index": index,
            "token": token,
            "qwen": qwen_tag,
            "xlmr": xlmr_tag,
            "needs_decision": qwen_tag != xlmr_tag,
        }
        for index, (token, qwen_tag, xlmr_tag)
        in enumerate(zip(tokens, qwen_tags, xlmr_tags))
    ]

    cases = [
        {
            "disagreement": disagreement,
            "evidence": item,
        }
        for disagreement, item in zip(disagreements, evidence)
    ]

    return f"""
FULL SENTENCE AND ANNOTATIONS:
{json.dumps(sentence_context, ensure_ascii=False, indent=2)}

TOKENS REQUIRING A DECISION:
{json.dumps(cases, ensure_ascii=False, indent=2)}

For each disputed token, choose:
- "keep": retain Qwen's original label.
- "revise": replace Qwen's original label.
- "uncertain": evidence is insufficient.

Valid UPOS labels:
{", ".join(sorted(UPOS_LABELS))}

For keep and uncertain, final_upos must equal Qwen's original label.
For revise, final_upos must be a valid UPOS label.

Provide a short justification based on the available evidence.

Return only JSON in this format:
{{
    "decisions": [
        {{
            "index": 0,
            "token": "example",
            "decision": "keep",
            "final_upos": "NOUN",
            "justification": "Short explanation."
        }}
    ]
}}
"""


def parse_decisions(
    raw_response: str,
    disagreements: list[dict],
) -> list[dict]:
    """Parse decisions and mark missing or invalid decisions as uncertain."""

    try:
        result = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError("Qwen returned invalid JSON.") from error

    if not isinstance(result, dict):
        raise ValueError("The response must be a JSON object.")

    raw_decisions = result.get("decisions", [])

    if not isinstance(raw_decisions, list):
        raw_decisions = []

    expected_indices = {item["index"] for item in disagreements}
    decisions_by_index = {}

    for decision in raw_decisions:
        if not isinstance(decision, dict):
            continue

        index = decision.get("index")

        if index not in expected_indices:
            continue

        decisions_by_index[index] = decision

    validated_decisions = []

    for disagreement in disagreements:
        index = disagreement["index"]
        token = disagreement["token"]
        original_tag = disagreement["qwen"]

        decision = decisions_by_index.get(index, {})

        action = decision.get("decision")
        final_upos = decision.get("final_upos")
        justification = decision.get("justification", "")

        if decision.get("token") != token:
            action = "uncertain"

        if action == "keep":
            final_upos = original_tag

        elif action == "revise" and final_upos in UPOS_LABELS:
            pass

        else:
            action = "uncertain"
            final_upos = original_tag

            if not justification:
                justification = "No reliable decision was returned."

        validated_decisions.append({
            "index": index,
            "token": token,
            "decision": action,
            "final_upos": final_upos,
            "justification": justification,
        })

    return validated_decisions


def decide_annotations(
    sentence: dict,
    xlmr_tags: list[str],
    train_dataset: list[dict],
    model: str = "qwen3:8b",
    temperature: float = 0.1,
) -> dict:
    """Examine annotation disagreements and produce final UPOS tags."""

    tokens = sentence.get("tokens")
    qwen_tags = sentence.get("upos_tags")

    if not isinstance(tokens, list) or not tokens:
        raise ValueError("The sentence must contain a non-empty token list.")

    if not isinstance(qwen_tags, list) or len(qwen_tags) != len(tokens):
        raise ValueError("Qwen tags must match the number of tokens.")

    if not isinstance(xlmr_tags, list) or len(xlmr_tags) != len(tokens):
        raise ValueError("XLM-R tags must match the number of tokens.")

    if any(tag not in UPOS_LABELS for tag in qwen_tags + xlmr_tags):
        raise ValueError("An annotation contains an invalid UPOS label.")

    disagreements = [
        {
            "index": index,
            "token": token,
            "qwen": qwen_tag,
            "xlmr": xlmr_tag,
        }
        for index, (token, qwen_tag, xlmr_tag)
        in enumerate(zip(tokens, qwen_tags, xlmr_tags))
        if qwen_tag != xlmr_tag
    ]

    final_tags = qwen_tags.copy()

    if not disagreements:
        return {
            "sentence": {
                "tokens": tokens,
                "upos_tags": final_tags,
            },
            "trace": {
                "agent": "decision",
                "model": model,
                "disagreements": [],
                "decisions": [],
                "evidence": [],
                "raw_response": None,
            },
        }

    evidence = [
        collect_linguistic_evidence(
            item["token"],
            item["qwen"],
            item["xlmr"],
            train_dataset,
        )
        for item in disagreements
    ]

    prompt = build_decision_prompt(
        tokens,
        qwen_tags,
        xlmr_tags,
        disagreements,
        evidence,
    )

    raw_response = ""
    validated_decisions = None

    for attempt in range(2):
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            think=False,
            format="json",
            options={"temperature": temperature},
        )

        raw_response = response.message.content or ""

        try:
            validated_decisions = parse_decisions(
                raw_response,
                disagreements,
            )
            break
        except ValueError:
            if attempt == 1:
                raise

    for decision in validated_decisions:
        final_tags[decision["index"]] = decision["final_upos"]

    return {
        "sentence": {
            "tokens": tokens,
            "upos_tags": final_tags,
        },
        "trace": {
            "agent": "decision",
            "model": model,
            "disagreements": disagreements,
            "decisions": validated_decisions,
            "evidence": evidence,
            "raw_response": raw_response,
        },
    }
