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
        Exemple :
                {
                    "tokens": ["Gaur", "etxera", "joan"],
                    "upos_tags": ["ADV", "NOUN", "VERB"]
                }

        tokenizer : tokenizer Hugging Face associé au modèle XLM-RoBERTa.

        label2id = UPOS -> id

        max_length : longueur maximale de la séquence après tokenisation,
            tokens spéciaux compris.

    Process:
        - Vérification des données et du tokenizer.
        - Conversion des catégories UPOS en identifiants numériques.
        - Tokenisation des phrases en conservant la séparation des mots.
        - Attribution du label au premier sous-token de chaque mot.
        - Attribution de -100 aux sous-tokens suivants et aux tokens spéciaux.

    Returns:
        dict : dictionnaire contenant notamment :
            - input_ids : ids des sous tokens
            - attention_mask : masque indiquant les positions utiles.
            - labels : ids des UPOS alignés sur les sous-tokens.

    Note:
        La valeur -100 indique à la fonction de perte de ne pas
        prendre en compte la position correspondante.
    """

    if not examples:
        raise ValueError("Le jeu d'exemples est vide.")

    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "Un tokenizer Fast est nécessaire pour récupérer les word_ids."
        )

    if max_length <= 0:
        raise ValueError("max_length doit être strictement positif.")

    if not label2id:
        raise ValueError("Le dictionnaire label2id est vide.")

    all_tokens = []
    all_labels = []

    for example in examples:
        if "tokens" not in example or "upos_tags" not in example:
            raise ValueError("Chaque exemple doit contenir 'tokens' et 'upos_tags'.")

        tokens = example["tokens"]
        upos_tags = example["upos_tags"]

        if len(tokens) != len(upos_tags):
            raise ValueError(
                "Le nombre de tokens et de labels UPOS doit être identique."
            )

        if not tokens:
            raise ValueError("Une phrase ne peut pas être vide.")

        unknown_labels = set(upos_tags) - set(label2id)
        if unknown_labels:
            raise ValueError(f"Labels UPOS inconnus : {sorted(unknown_labels)}")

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
