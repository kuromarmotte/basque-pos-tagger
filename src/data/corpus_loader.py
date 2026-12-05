from pathlib import Path

import pandas as pd
from conllu import parse_incr

COLUMNS = ["sentence_id", "token_id", "form", "upos", "feats"]


def load_conllu(file_path: str | Path) -> pd.DataFrame:
    """
    Load a CoNLL-U file and extract token information.

    Each token contains:
        sentence_id : sentence identifier
        token_id    : token position within the sentence
        form        : written form of the token
        upos        : part-of-speech category
        feats       : morphological features (dictionary or None)
    """

    tokens = []

    with Path(file_path).open(encoding="utf-8") as file:
        for sentence_id, sentence in enumerate(parse_incr(file), start=1):
            for token in sentence:
                # Ignore lines that do not represent
                # ordinary tokens.
                if not isinstance(token["id"], int):
                    continue

                tokens.append(
                    {
                        "sentence_id": sentence_id,
                        "token_id": token["id"],
                        "form": token["form"],
                        "upos": token["upos"],
                        "feats": dict(token["feats"]) if token["feats"] else None,
                    }
                )

    df = pd.DataFrame(tokens, columns=COLUMNS)

    return clean_conllu(df)


def clean_conllu(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the data extracted from the CoNLL-U file.

    The sentence_id, token_id, form and upos columns are
    required. The feats column is optional.
    """

    required_columns = {"sentence_id", "token_id", "form", "upos"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    df = df.copy()

    # Remove missing forms
    df = df.dropna(subset=["form"])

    # Remove leading and trailing whitespace
    df["form"] = df["form"].str.strip()

    # Remove empty forms
    df = df[df["form"].ne("")]

    # UPOS tags are required for training.
    if df["upos"].isna().any() or df["upos"].eq("").any():
        raise ValueError("Some UPOS annotations are missing.")

    return df.reset_index(drop=True)
