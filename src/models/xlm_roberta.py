from transformers import AutoModelForTokenClassification


MODEL_NAME = "FacebookAI/xlm-roberta-base"


def load_pos_tagger(
    label2id: dict[str, int],
    id2label: dict[int, str],
):
    """
    Args:
        label2id = UPOS -> id
        id2label = id -> UPOS

    Process:
        - Check the consistency of the mappings.
        - Load the pre-trained XLM-RoBERTa model.
        - Add a classification head with one output per UPOS category.

    Returns:
        XLM-RoBERTa model configured for POS tagging.
    """

    if not label2id or not id2label:
        raise ValueError("UPOS mappings cannot be empty.")

    if len(label2id) != len(id2label):
        raise ValueError("UPOS mappings have different sizes.")

    for label, idx in label2id.items():
        if id2label.get(idx) != label:
            raise ValueError("UPOS mappings are inconsistent.")

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
    )

    return model


import torch


import torch


def predict_upos(
    tokens: list[str],
    model,
    tokenizer,
    id2label: dict,
) -> list[str]:
    """Predict UPOS tags for a pre-tokenized sentence."""

    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
    )

    word_ids = encoding.word_ids()

    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in encoding.items()}

    model.eval()

    with torch.no_grad():
        outputs = model(**inputs)

    predictions = outputs.logits.argmax(dim=-1)[0].tolist()

    predicted_tags = []
    previous_word_id = None

    for prediction, word_id in zip(predictions, word_ids):
        if word_id is not None and word_id != previous_word_id:
            predicted_tags.append(id2label[prediction])
        previous_word_id = word_id

    return predicted_tags
