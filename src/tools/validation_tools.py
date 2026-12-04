from src.data.synthetic_data import validate_synthetic_sentence


def validate_sentence_structure(sentence: dict) -> dict:
    """
    Check the structural validity of a synthetic POS-tagged sentence.
    """
    try:
        validate_synthetic_sentence(sentence)
        return {
            "valid": True,
            "errors": [],
        }
    except (ValueError, TypeError, KeyError) as error:
        return {
            "valid": False,
            "errors": [str(error)],
        }
