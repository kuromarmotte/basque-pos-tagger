from pathlib import Path

import pandas as pd
from conllu import parse_incr

COLUMNS = ["sentence_id", "token_id", "form", "upos", "feats"]


def load_conllu(file_path: str | Path) -> pd.DataFrame:
    """
    Charge un fichier CoNLL-U et extrait les informations des tokens.

    Chaque token contient :
        sentence_id : identifiant de la phrase
        token_id    : position du token dans la phrase
        form        : forme écrite du token
        upos        : catégorie grammaticale
        feats       : traits morphologiques (dictionnaire ou None)
    """

    tokens = []

    with Path(file_path).open(encoding="utf-8") as file:
        for sentence_id, sentence in enumerate(parse_incr(file), start=1):
            for token in sentence:
                # On ignore les lignes qui ne représentent
                # pas des tokens ordinaires.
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
    Nettoie les données extraites du fichier CoNLL-U.

    Les colonnes sentence_id, token_id, form et upos sont
    obligatoires. La colonne feats est facultative.
    """

    required_columns = {"sentence_id", "token_id", "form", "upos"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Colonnes manquantes : {sorted(missing_columns)}")

    df = df.copy()

    # Suppression des formes manquantes
    df = df.dropna(subset=["form"])

    # Suppression des espaces superflus
    df["form"] = df["form"].str.strip()

    # Suppression des formes vides
    df = df[df["form"].ne("")]

    # Les étiquettes UPOS sont indispensables à l'entraînement.
    if df["upos"].isna().any() or df["upos"].eq("").any():
        raise ValueError("Certaines annotations UPOS sont manquantes.")

    return df.reset_index(drop=True)
