from collections import Counter
import re
import statistics
import string


def get_tokens(dataset):
    """Return all normalized tokens from a sentence-level dataset."""

    return [token.lower() for sentence in dataset for token in sentence["tokens"]]


def get_corpus_stats(dataset):
    """Return general statistics for a sentence-level POS dataset."""

    tokens = get_tokens(dataset)
    sentence_lengths = [len(sentence["tokens"]) for sentence in dataset]

    return {
        "sentences": len(dataset),
        "tokens": len(tokens),
        "unique_forms": len(set(tokens)),
        "mean_sentence_length": (
            statistics.mean(sentence_lengths) if sentence_lengths else 0
        ),
        "median_sentence_length": (
            statistics.median(sentence_lengths) if sentence_lengths else 0
        ),
        "min_sentence_length": min(sentence_lengths, default=0),
        "max_sentence_length": max(sentence_lengths, default=0),
    }


def get_lexical_stats(dataset):
    """Return lexical diversity statistics."""

    frequencies = Counter(get_tokens(dataset))
    total_tokens = sum(frequencies.values())

    hapax = sum(count == 1 for count in frequencies.values())

    return {
        "unique_forms": len(frequencies),
        "type_token_ratio": (len(frequencies) / total_tokens if total_tokens else 0),
        "hapax": hapax,
        "hapax_form_ratio": (hapax / len(frequencies) if frequencies else 0),
    }


def get_upos_distribution(dataset):
    """Return UPOS counts and proportions."""

    counts = Counter(tag for sentence in dataset for tag in sentence["upos_tags"])

    total = sum(counts.values())

    return {
        tag: {
            "count": count,
            "proportion": count / total if total else 0,
        }
        for tag, count in sorted(counts.items())
    }


def compare_upos_distributions(reference_dataset, synthetic_dataset):
    """Compare UPOS distributions against the original reference."""

    reference = get_upos_distribution(reference_dataset)
    synthetic = get_upos_distribution(synthetic_dataset)

    all_tags = sorted(set(reference) | set(synthetic))
    rows = []

    for tag in all_tags:
        ref_prop = reference.get(tag, {}).get("proportion", 0)
        syn_prop = synthetic.get(tag, {}).get("proportion", 0)

        rows.append(
            {
                "upos": tag,
                "reference_count": reference.get(tag, {}).get("count", 0),
                "synthetic_count": synthetic.get(tag, {}).get("count", 0),
                "reference_proportion": ref_prop,
                "synthetic_proportion": syn_prop,
                "difference_pp": (syn_prop - ref_prop) * 100,
            }
        )

    return rows


def compare_vocabularies(reference_dataset, synthetic_dataset):
    """Compare synthetic vocabulary with the reference vocabulary."""

    reference_vocab = set(get_tokens(reference_dataset))
    synthetic_vocab = set(get_tokens(synthetic_dataset))

    new_forms = synthetic_vocab - reference_vocab
    shared_forms = synthetic_vocab & reference_vocab

    return {
        "synthetic_unique_forms": len(synthetic_vocab),
        "new_forms": len(new_forms),
        "shared_forms": len(shared_forms),
        "new_forms_ratio": (
            len(new_forms) / len(synthetic_vocab) if synthetic_vocab else 0
        ),
        "new_forms_list": sorted(new_forms),
    }


def get_form_frequencies(dataset):
    """Return token and sentence frequencies for each form."""

    token_counts = Counter()
    sentence_counts = Counter()

    for sentence in dataset:
        forms = [token.lower() for token in sentence["tokens"]]
        token_counts.update(forms)
        sentence_counts.update(set(forms))

    return {
        form: {
            "token_count": count,
            "sentence_count": sentence_counts[form],
        }
        for form, count in token_counts.items()
    }


def get_form_contexts(dataset, target_forms):
    """Return sentence contexts for selected word forms."""

    target_forms = {form.lower() for form in target_forms}
    contexts = []

    for sentence in dataset:
        tokens = sentence["tokens"]
        tags = sentence["upos_tags"]

        for token, tag in zip(tokens, tags):
            if token.lower() in target_forms:
                contexts.append(
                    {
                        "form": token,
                        "upos": tag,
                        "sentence": " ".join(tokens),
                    }
                )

    return contexts


def get_potential_noise_stats(dataset):
    """Return descriptive indicators of potentially noisy forms."""

    tokens = get_tokens(dataset)
    frequencies = Counter(tokens)
    total = len(tokens)

    punctuation_tokens = {
        token
        for token in tokens
        if token and all(char in string.punctuation + "“”„…" for char in token)
    }

    numeric_tokens = {token for token in tokens if re.fullmatch(r"[\d.,:/%-]+", token)}

    singleton_forms = {form for form, count in frequencies.items() if count == 1}

    punctuation_count = sum(frequencies[form] for form in punctuation_tokens)

    numeric_count = sum(frequencies[form] for form in numeric_tokens)

    return {
        "punctuation_unique_forms": len(punctuation_tokens),
        "punctuation_tokens": punctuation_count,
        "punctuation_token_ratio": punctuation_count / total if total else 0,
        "numeric_unique_forms": len(numeric_tokens),
        "numeric_tokens": numeric_count,
        "numeric_token_ratio": numeric_count / total if total else 0,
        "hapax_forms": len(singleton_forms),
        "hapax_form_ratio": len(singleton_forms) / len(frequencies)
        if frequencies
        else 0,
        "punctuation_only_list": sorted(punctuation_tokens),
        "numeric_forms_list": sorted(numeric_tokens),
        "singleton_forms_list": sorted(singleton_forms),
    }


def get_sample_sentences(dataset, n=5, seed=42):
    """Return a reproducible sample of sentences with their UPOS annotations."""

    import random

    if not dataset:
        return []

    rng = random.Random(seed)
    sample_size = min(n, len(dataset))
    sampled_indices = rng.sample(range(len(dataset)), sample_size)

    samples = []

    for index in sampled_indices:
        sentence = dataset[index]
        tokens = sentence["tokens"]
        tags = sentence["upos_tags"]

        samples.append(
            {
                "sentence": " ".join(tokens),
                "annotated_tokens": [
                    {"form": token, "upos": tag} for token, tag in zip(tokens, tags)
                ],
            }
        )

    return samples
