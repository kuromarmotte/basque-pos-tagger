from difflib import SequenceMatcher


def lookup_token(
    token: str,
    train_dataset: list[dict],
    max_results: int = 10,
) -> dict:
    """Retrieve observed UPOS annotations for a token."""

    matches = []

    for sentence in train_dataset:
        for i, (word, tag) in enumerate(zip(sentence["tokens"], sentence["upos_tags"])):
            if word.casefold() == token.casefold():
                feats = sentence.get("feats", [None] * len(sentence["tokens"]))

                matches.append(
                    {
                        "token": word,
                        "upos": tag,
                        "feats": feats[i],
                        "sentence": " ".join(sentence["tokens"]),
                    }
                )

                if len(matches) >= max_results:
                    break

        if len(matches) >= max_results:
            break

    return {
        "token": token,
        "found_in_corpus": bool(matches),
        "status": "observed" if matches else "unseen",
        "observed_upos": list(set(match["upos"] for match in matches)),
        "message": (
            "Observed annotations are available."
            if matches
            else "Token not found in the training corpus. "
            "No conclusion can be drawn about its validity or UPOS annotation."
        ),
        "examples": matches,
    }


def get_token_contexts(
    token: str,
    train_dataset: list[dict],
    window: int = 3,
    max_results: int = 10,
) -> dict:
    """Retrieve contextual examples with UPOS and morphological features."""

    matches = []

    for sentence in train_dataset:
        tokens = sentence["tokens"]
        tags = sentence["upos_tags"]
        feats = sentence.get("feats", [None] * len(tokens))

        for i, word in enumerate(tokens):
            if word.casefold() != token.casefold():
                continue

            start = max(0, i - window)
            end = min(len(tokens), i + window + 1)

            context = []

            for j in range(start, end):
                context.append(
                    {
                        "token": tokens[j],
                        "upos": tags[j],
                        "feats": feats[j],
                    }
                )

            matches.append(
                {
                    "token": word,
                    "position": i,
                    "upos": tags[i],
                    "feats": feats[i],
                    "context": context,
                    "sentence": " ".join(tokens),
                }
            )

            if len(matches) >= max_results:
                break

        if len(matches) >= max_results:
            break

    return {
        "token": token,
        "number_of_examples": len(matches),
        "examples": matches,
    }


def check_examples(
    upos_tags: list[str],
    train_dataset: list[dict],
    max_results: int = 5,
) -> dict:
    """
    Retrieve training sentences with similar UPOS sequences.
    Similarity is based on the sequence of UPOS tags.
    """

    matches = []

    for sentence in train_dataset:
        reference_tags = sentence["upos_tags"]

        similarity = SequenceMatcher(
            None,
            upos_tags,
            reference_tags,
        ).ratio()

        matches.append(
            {
                "tokens": sentence["tokens"],
                "upos_tags": reference_tags,
                "feats": sentence.get("feats"),
                "similarity": round(similarity, 3),
            }
        )

    matches.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return {
        "number_of_examples": min(max_results, len(matches)),
        "examples": matches[:max_results],
    }
