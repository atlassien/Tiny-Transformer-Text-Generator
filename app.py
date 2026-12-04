"""Streamlit interface for the educational NumPy transformer."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.checkpoint import load_checkpoint, save_checkpoint
from src.data import encode_text, split_ids
from src.generate import generate_text
from src.model import TransformerConfig, TransformerLM
from src.optim import Adam
from src.tokenizer import CharTokenizer
from src.train import train_model


BASE_DIR = Path(__file__).resolve().parent


def _resolve_checkpoint_path(value: str) -> Path:
    candidate = Path(value.strip())
    return candidate if candidate.is_absolute() else BASE_DIR / candidate


def _plot_history(history: list[dict]) -> None:
    if not history:
        return
    figure, axis = plt.subplots(figsize=(8, 3.5))
    steps = [record["step"] for record in history]
    axis.plot(steps, [record["train_loss"] for record in history], label="train")
    axis.plot(steps, [record["val_loss"] for record in history], label="validation")
    axis.set_xlabel("Training step")
    axis.set_ylabel("Cross-entropy loss")
    axis.set_title("Training progress")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


st.set_page_config(page_title="Tiny Transformer", page_icon="✦", layout="wide")
st.title("Tiny Transformer Text Generator")
st.caption(
    "A character-level transformer built with NumPy. It learns statistical "
    "patterns from the selected text; it does not understand language."
)

if "model" not in st.session_state:
    st.session_state.model = None
    st.session_state.tokenizer = None
    st.session_state.history = []
    st.session_state.generated = ""

sample_path = BASE_DIR / "data" / "sample.txt"
sample_text = sample_path.read_text(encoding="utf-8")

with st.sidebar:
    st.header("Training settings")
    uploaded_file = st.file_uploader("Optional UTF-8 text file", type=["txt"])
    context_length = st.selectbox("Context length", [32, 64, 96], index=1)
    d_model = st.selectbox("Embedding size", [32, 64, 96], index=1)
    n_heads = st.selectbox("Attention heads", [1, 2, 4, 8], index=2)
    n_layers = st.slider("Transformer blocks", 1, 3, 2)
    d_ff = st.selectbox("Feed-forward size", [64, 128, 256], index=1)
    steps = st.number_input("Training steps", min_value=1, max_value=10000, value=1000, step=100)
    batch_size = st.number_input("Batch size", min_value=1, max_value=128, value=16, step=1)
    learning_rate = st.number_input(
        "Learning rate", min_value=0.000001, max_value=0.1, value=0.001, format="%.6f"
    )
    seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42, step=1)
    eval_interval = st.number_input(
        "Evaluate every N steps", min_value=1, max_value=10000, value=100, step=10
    )

training_text = sample_text
source_label = "included synthetic sample"
if uploaded_file is not None:
    try:
        training_text = uploaded_file.getvalue().decode("utf-8")
        source_label = uploaded_file.name
    except UnicodeDecodeError as error:
        st.error(f"Could not decode the uploaded file as UTF-8: {error}")
        st.stop()

st.write(f"Training source: **{source_label}** · {len(training_text):,} characters")
st.caption(
    "Training restores the model snapshot with the lowest validation loss when it finishes."
)

if d_model % n_heads:
    st.warning("Embedding size must be divisible by the number of attention heads.")
else:
    if st.button("Train model", type="primary"):
        try:
            tokenizer = CharTokenizer.from_text(training_text)
            encoded = encode_text(training_text, tokenizer)
            train_ids, val_ids = split_ids(encoded)
            config = TransformerConfig(
                vocab_size=tokenizer.vocab_size,
                context_length=int(context_length),
                d_model=int(d_model),
                n_heads=int(n_heads),
                n_layers=int(n_layers),
                d_ff=int(d_ff),
                seed=int(seed),
            )
            model = TransformerLM(config)
            optimizer = Adam(learning_rate=float(learning_rate), clip_norm=1.0)
            progress = st.progress(0.0)
            status = st.empty()
            chart = st.empty()
            rng = np.random.default_rng(int(seed))

            def on_progress(step: int, train_loss: float, val_loss: float, history: list[dict]) -> None:
                progress.progress(min(step / int(steps), 1.0))
                status.info(
                    f"Step {step}/{int(steps)} · train loss {train_loss:.4f} · "
                    f"validation loss {val_loss:.4f}"
                )
                with chart.container():
                    _plot_history(history)

            history = train_model(
                model=model,
                train_ids=train_ids,
                val_ids=val_ids,
                optimizer=optimizer,
                steps=int(steps),
                batch_size=int(batch_size),
                context_length=int(context_length),
                rng=rng,
                eval_interval=int(eval_interval),
                progress_callback=on_progress,
            )
            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            st.session_state.history = history
            st.success(
                f"Training complete: {model.parameter_count:,} parameters, "
                f"vocabulary size {tokenizer.vocab_size}."
            )
        except (ValueError, FileNotFoundError) as error:
            st.error(str(error))

model = st.session_state.model
tokenizer = st.session_state.tokenizer
if model is not None and tokenizer is not None:
    st.subheader("Generate text")
    prompt = st.text_area("Starting prompt", value="The ", height=90)
    generation_col1, generation_col2, generation_col3 = st.columns(3)
    with generation_col1:
        temperature = st.slider("Temperature", 0.1, 2.0, 0.5, 0.05)
    with generation_col2:
        top_k = st.number_input(
            "Top-k", min_value=1, max_value=tokenizer.vocab_size, value=min(5, tokenizer.vocab_size), step=1
        )
    with generation_col3:
        max_new_tokens = st.number_input("New characters", 1, 1000, 120, step=10)
    if st.button("Generate"):
        try:
            st.session_state.generated = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_k=int(top_k),
                seed=int(seed),
            )
        except ValueError as error:
            st.error(str(error))
    if st.session_state.generated:
        st.code(st.session_state.generated, language="text")
        st.caption("The code block includes a copy control in supported Streamlit versions.")
        st.download_button(
            "Download generated text",
            data=st.session_state.generated,
            file_name="generated.txt",
            mime="text/plain",
        )
    if st.session_state.history:
        st.subheader("Training history")
        _plot_history(st.session_state.history)
else:
    st.info("Train a model or load a checkpoint to enable generation.")

st.subheader("Checkpoint")
checkpoint_name = st.text_input(
    "Checkpoint base path",
    value="checkpoints/model",
    help="The app writes .npz weights and a .json configuration beside this path.",
)
checkpoint_col1, checkpoint_col2 = st.columns(2)
with checkpoint_col1:
    if st.button("Save checkpoint", disabled=model is None or tokenizer is None):
        try:
            saved = save_checkpoint(
                model,
                _resolve_checkpoint_path(checkpoint_name),
                tokenizer=tokenizer,
                overwrite=False,
            )
            st.success(f"Saved {saved[0].name} and {saved[1].name}.")
        except (FileExistsError, OSError, ValueError) as error:
            st.error(str(error))
with checkpoint_col2:
    if st.button("Load checkpoint"):
        try:
            loaded_model, loaded_tokenizer = load_checkpoint(
                _resolve_checkpoint_path(checkpoint_name)
            )
            if loaded_tokenizer is None:
                raise ValueError("This checkpoint does not contain a tokenizer.")
            st.session_state.model = loaded_model
            st.session_state.tokenizer = loaded_tokenizer
            st.session_state.generated = ""
            st.rerun()
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(str(error))

with st.expander("How this demo works"):
    st.write(
        "Each character becomes an integer token. The transformer predicts the "
        "next character using only the current and previous positions. Cross-entropy "
        "measures the prediction error, and the NumPy backward pass updates the "
        "parameters. Temperature and top-k control sampling during generation."
    )
