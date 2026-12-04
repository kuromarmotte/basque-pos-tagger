import pandas as pd


def build_pos_dataset(df: pd.DataFrame) -> list[dict]:
    """
    Construit un dataset destiné à l'entraînement et à l'évaluation
    d'un modèle de POS-tagging.

    Args:
    pd.DataFrame [token, sentence_id, token_id, form et upos].

    Process:
        DataFrame (1 ligne = 1 token)
        -> vérification des colonnes nécessaires
        -> regroupement des tokens par sentence_id
        -> tri des tokens selon leur token_id
        -> extraction des formes et de leurs étiquettes UPOS
        -> création d'un exemple par phrase

    Chaque exemple contient :
        tokens    = liste des formes de la phrase
        upos_tags = liste des catégories grammaticales correspondantes
        feats     : traits morphologiques

    Returns:
        list[dict] : liste d'exemples annotés,
        avec 1 élément = 1 phrase.

        Exemple :
        {
            "tokens": ["Gaur", "etxera", "joan"],
            "upos_tags": ["ADV", "NOUN", "VERB"]
            "feats": {} or None
        }
    """
    required_columns = {"sentence_id", "token_id", "form", "upos"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Colonnes manquantes : {sorted(missing_columns)}")

    dataset = []

    # Regroupement des tokens par phrase
    for _, sentence in df.groupby("sentence_id", sort=True):
        sentence = sentence.sort_values("token_id")

        # Compatibilité avec les anciens DataFrames sans colonne feats
        if "feats" in sentence.columns:
            feats = sentence["feats"].tolist()
        else:
            feats = [None] * len(sentence)

        dataset.append(
            {
                "tokens": sentence["form"].tolist(),
                "upos_tags": sentence["upos"].tolist(),
                "feats": feats,
            }
        )

    return dataset

