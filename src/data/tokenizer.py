from collections.abc import Mapping, Sequence
from typing import Any


def tokenize_and_align_labels(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    label2id: dict[str, int],
    max_length: int = 256,
) -> dict[str, list]:
    """
    Args:
        Example:
            {
                "tokens": ["Gaur", "etxera", "joan"],
                "upos_tags": ["ADV", "NOUN", "VERB"]
            }

        tokenizer : Hugging Face tokenizer associated with the XLM-RoBERTa model.

        label2id = UPOS -> id

        max_length : maximum sequence length after tokenization,
            including special tokens.

    Process:
        - Validate the data and the tokenizer.
        - Convert UPOS categories into numerical IDs.
        - Tokenize sentences while preserving word boundaries.
        - Assign the label to the first subtoken of each word.
        - Assign -100 to subsequent subtokens and special tokens.

    Returns:
        dict : dictionary containing, among other things:
            - input_ids : subtoken IDs
            - attention_mask : mask indicating relevant positions.
            - labels : UPOS IDs aligned with the subtokens.

    Note:
        The value -100 tells the loss function to ignore
        the corresponding position.
    """

    if not examples:
        raise ValueError("The dataset is empty.")

    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A Fast tokenizer is required to retrieve word_ids.")

    if max_length <= 0:
        raise ValueError("max_length must be strictly positive.")

    if not label2id:
        raise ValueError("The label2id dictionary is empty.")

    all_tokens = []
    all_labels = []

    for example in examples:
        if "tokens" not in example or "upos_tags" not in example:
            raise ValueError("Each example must contain 'tokens' and 'upos_tags'.")

        tokens = example["tokens"]
        upos_tags = example["upos_tags"]

        if len(tokens) != len(upos_tags):
            raise ValueError("The number of tokens and UPOS labels must be identical.")

        if not tokens:
            raise ValueError("A sentence cannot be empty.")

        unknown_labels = set(upos_tags) - set(label2id)
        if unknown_labels:
            raise ValueError(f"Unknown UPOS labels: {sorted(unknown_labels)}")

        all_tokens.append(list(tokens))
        all_labels.append([label2id[label] for label in upos_tags])

    encoded = tokenizer(
        all_tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )

    aligned_labels = []

    for sentence_index, sentence_labels in enumerate(all_labels):
        word_ids = encoded.word_ids(batch_index=sentence_index)

        previous_word_id = None
        sentence_aligned_labels = []

        for word_id in word_ids:
            if word_id is None:
                sentence_aligned_labels.append(-100)

            elif word_id != previous_word_id:
                sentence_aligned_labels.append(sentence_labels[word_id])

            else:
                sentence_aligned_labels.append(-100)

            previous_word_id = word_id

        aligned_labels.append(sentence_aligned_labels)

    encoded["labels"] = aligned_labels

    return dict(encoded)
