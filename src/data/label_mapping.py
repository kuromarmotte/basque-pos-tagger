from collections.abc import Sequence


def build_label_mapping(
    labels: Sequence[str],
) -> tuple[dict[str, int], dict[int, str]]:
    """
    Args :
        labels = liste des catégories UPOS (ex : ["ADJ", "ADP", "ADV"])

    Process:
        - Trie les catégories et supprime les doublons.
        - Attribue un identifiant numérique à chaque catégorie.
        - Construit le dictionnaire inverse.

    Returns:
        label2id = UPOS -> id
        id2label = id -> UPOS
    """
    if not labels:
        raise ValueError("La liste des catégories UPOS est vide.")

    unique_labels = sorted(set(labels))

    label2id = {label: index for index, label in enumerate(unique_labels)}

    id2label = {index: label for label, index in label2id.items()}

    return label2id, id2label
