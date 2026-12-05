import pandas as pd


def build_pos_dataset(df: pd.DataFrame) -> list[dict]:
    """
    Build a dataset for training and evaluating
    a POS-tagging model.

    Args:
    pd.DataFrame [token, sentence_id, token_id, form and upos].

    Process:
        DataFrame (1 row = 1 token)
        -> check required columns
        -> group tokens by sentence_id
        -> sort tokens by token_id
        -> extract forms and their UPOS tags
        -> create one example per sentence

    Each example contains:
        tokens    = list of sentence forms
        upos_tags = list of corresponding part-of-speech categories
        feats     : morphological features

    Returns:
        list[dict] : list of annotated examples,
        with 1 element = 1 sentence.

        Example:
        {
            "tokens": ["Gaur", "etxera", "joan"],
            "upos_tags": ["ADV", "NOUN", "VERB"]
            "feats": {} or None
        }
    """
    required_columns = {"sentence_id", "token_id", "form", "upos"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    dataset = []

    # Group tokens by sentence
    for _, sentence in df.groupby("sentence_id", sort=True):
        sentence = sentence.sort_values("token_id")

        # Compatibility with older DataFrames without a feats column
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
