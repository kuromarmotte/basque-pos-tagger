from pathlib import Path
from mcp.server.fastmcp import FastMCP

from src.data.corpus_loader import load_conllu
from src.data.corpus_maker import build_pos_dataset
from src.tools.corpus_tools import (
    lookup_token,
    get_token_contexts,
    check_examples,
)
from src.tools.validation_tools import validate_sentence_structure


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "UD_Basque-BDT" / "eu_bdt-ud-train.conllu"

mcp = FastMCP("Basque POS Tagger Tools")


# --------------------------------------------------
# Load the UD training corpus once at startup
# --------------------------------------------------


def load_training_corpus():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training corpus not found: {TRAIN_PATH}")

    dataframe = load_conllu(TRAIN_PATH)
    dataset = build_pos_dataset(dataframe)

    return dataset


train_dataset = load_training_corpus()


# --------------------------------------------------
# MCP tools
# --------------------------------------------------


@mcp.tool()
def lookup_token_tool(
    token: str,
    max_results: int = 10,
) -> dict:
    """
    Look up a Basque token in the UD training corpus.

    Returns observed UPOS annotations, morphological features,
    and example sentences.
    """
    return lookup_token(
        token=token,
        train_dataset=train_dataset,
        max_results=max_results,
    )


@mcp.tool()
def get_token_contexts_tool(
    token: str,
    window: int = 3,
    max_results: int = 10,
) -> dict:
    """
    Retrieve contextual occurrences of a Basque token.

    Returns surrounding tokens, UPOS tags, and morphological features.
    """
    return get_token_contexts(
        token=token,
        train_dataset=train_dataset,
        window=window,
        max_results=max_results,
    )


@mcp.tool()
def check_examples_tool(
    upos_tags: list[str],
    max_results: int = 5,
) -> dict:
    """
    Find training sentences with similar UPOS tag sequences.
    """
    return check_examples(
        upos_tags=upos_tags,
        train_dataset=train_dataset,
        max_results=max_results,
    )


@mcp.tool()
def validate_sentence_tool(
    tokens: list[str],
    upos_tags: list[str],
) -> dict:
    """
    Validate the structural consistency of a synthetic
    Basque sentence and its UPOS annotations.
    """
    sentence = {
        "tokens": tokens,
        "upos_tags": upos_tags,
    }

    return validate_sentence_structure(sentence)


# --------------------------------------------------
# Run the MCP server
# --------------------------------------------------

if __name__ == "__main__":
    mcp.run(transport="stdio")
