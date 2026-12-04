import re
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from src.models.xlm_roberta import predict_upos

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATHS = {
    "A — Baseline": PROJECT_ROOT / "pos_tagger_configs" / "A_baseline",
    "B — Direct LLM": PROJECT_ROOT / "pos_tagger_configs" / "B_llm_direct",
    "C — Agentic": PROJECT_ROOT / "pos_tagger_configs" / "C_agentic",
}

st.set_page_config(
    page_title="Basque POS-Tagger",
    page_icon="🔤",
    layout="wide",
)


# --------------------------------------------------
# Model loading
# --------------------------------------------------


@st.cache_resource
def load_model(model_path):
    """Load a saved POS tagger and its tokenizer."""

    model_path = Path(model_path)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path)

    # Use Apple Silicon GPU when available, otherwise CPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model.to(device)
    model.eval()

    id2label = {int(key): value for key, value in model.config.id2label.items()}

    return model, tokenizer, id2label


# --------------------------------------------------
# Tokenization
# --------------------------------------------------


def tokenize_sentence(sentence):
    """Split a sentence into words and punctuation."""

    return re.findall(
        r"\w+(?:['’\-]\w+)*|[^\w\s]",
        sentence,
        flags=re.UNICODE,
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------


def predict_sentence(tokens, model_name):
    """Predict UPOS tags using a selected model."""

    model, tokenizer, id2label = load_model(str(MODEL_PATHS[model_name]))

    predictions = predict_upos(
        tokens=tokens,
        model=model,
        tokenizer=tokenizer,
        id2label=id2label,
    )

    if len(predictions) != len(tokens):
        raise ValueError(f"{model_name}: prediction count does not match token count.")

    return predictions


# --------------------------------------------------
# User interface
# --------------------------------------------------

st.title("Basque POS Tagger")

st.markdown(
    """
    Compare three XLM-RoBERTa models for **Basque Part-of-Speech tagging**.

    Enter a Basque sentence and select the model(s) you want to test.
    """
)

st.divider()

st.subheader("1. Select models")

selected_models = st.multiselect(
    "Models",
    options=list(MODEL_PATHS.keys()),
    default=list(MODEL_PATHS.keys()),
)

st.subheader("2. Enter a Basque sentence")

sentence = st.text_area(
    "Sentence",
    placeholder="Adibidez: Gizona etxera joan da.",
    height=100,
)

analyze = st.button(
    "Analyze sentence",
    type="primary",
    disabled=not sentence.strip() or not selected_models,
)

# --------------------------------------------------
# Results
# --------------------------------------------------

if analyze:
    tokens = tokenize_sentence(sentence)

    if not tokens:
        st.warning("Please enter a valid sentence.")

    else:
        results = {"Token": tokens}

        with st.spinner("Running POS tagging..."):
            try:
                for model_name in selected_models:
                    results[model_name] = predict_sentence(
                        tokens,
                        model_name,
                    )

            except Exception as error:
                st.error(f"Prediction failed: {error}")
                st.stop()

        st.divider()
        st.subheader("3. POS tagging results")

        df_results = pd.DataFrame(results)

        st.dataframe(
            df_results,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            f"{len(tokens)} tokens analyzed with {len(selected_models)} model(s)."
        )

        with st.expander("View individual predictions"):
            for model_name in selected_models:
                st.markdown(f"**{model_name}**")
                for token, tag in zip(tokens, results[model_name]):
                    st.write(f"`{token}` → **{tag}**")
