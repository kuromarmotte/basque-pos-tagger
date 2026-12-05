from collections.abc import Sequence


def build_label_mapping(
    labels: Sequence[str],
) -> tuple[dict[str, int], dict[int, str]]:
    """
    Args:
        labels = list of UPOS categories (e.g. ["ADJ", "ADP", "ADV"])

    Process:
        - Sort the categories and remove duplicates.
        - Assign a numerical ID to each category.
        - Build the inverse mapping.

    Returns:
        label2id = UPOS -> id
        id2label = id -> UPOS
    """
    if not labels:
        raise ValueError("The list of UPOS categories is empty.")

    unique_labels = sorted(set(labels))

    label2id = {label: index for index, label in enumerate(unique_labels)}

    id2label = {index: label for label, index in label2id.items()}

    return label2id, id2label
