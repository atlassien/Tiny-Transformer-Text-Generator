# Tiny Transformer Text Generator

An educational, character-level transformer language model implemented with
NumPy. The repository includes a local Streamlit interface for training and
text generation.

This is a small teaching model. It learns statistical character patterns from
the selected text; it does not understand language, reason, or behave like a
general-purpose chatbot.

## What it demonstrates

- Character tokenization and next-character prediction
- Token and positional embeddings
- Causal multi-head self-attention
- Feed-forward layers, residual connections, and layer normalization
- Cross-entropy loss and manual backpropagation with NumPy
- A manually implemented Adam optimizer
- Temperature and top-k sampling
- Portable checkpoints using NumPy NPZ weights plus JSON configuration
- A Streamlit training and generation UI

## Quick start on Windows

From this repository directory:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m pytest
    streamlit run app.py

If PowerShell blocks activation, run the commands from a terminal where the
virtual environment is active, or invoke .venv\Scripts\python.exe directly.

The default settings are intentionally small so the example can run on a CPU.
Training speed depends on the selected corpus and machine.

## First UI experiment

Run streamlit run app.py, keep the included sample selected, and click
Train model. The app reports the training and validation loss as it runs and
restores the parameter snapshot with the lowest validation loss when training
finishes. The default learning rate is 0.001 for this small CPU model.

After training, use a short prompt that appears in the corpus, such as The or
A careful. Start with temperature 0.5, top-k 5, and 100 new characters. Lower
temperature makes the output more predictable; higher temperature makes it
more varied.

You can upload another UTF-8 text file from the sidebar. Use several thousand
characters for a useful experiment, and keep a record of its source and license.
Save a model from the Checkpoint section to a base path such as
checkpoints/my-first-model; this creates an NPZ weights file and a JSON
configuration file.

## Architecture

    UTF-8 text
        |
        v
    CharacterTokenizer -> input and target batches
        |
        v
    token + positional embeddings
        |
        v
    transformer blocks
      causal self-attention
      feed-forward layers
      residual connections
      layer normalization
        |
        v
    vocabulary logits -> cross-entropy loss
        |
        v
    manual NumPy backpropagation -> Adam updates
        |
        +--> checkpoint files
        +--> temperature/top-k generation -> Streamlit output

## Repository layout

    tiny-transformer-text-generator/
      app.py
      data/
        sample.txt
        DATA_LICENSE.md
      src/
        data.py
        tokenizer.py
        attention.py
        layers.py
        loss.py
        model.py
        optim.py
        train.py
        generate.py
        checkpoint.py
      tests/
      checkpoints/

## Data and copyright

The included sample corpus is original synthetic text; see
data/DATA_LICENSE.md. For another corpus, keep a record of its source and
license and follow any attribution or redistribution requirements. Copyright
usually protects a work's particular code, text, and artwork rather than a
general project idea.

This repository intentionally does not include a LICENSE file yet. Choose a
standard software license before publishing if you want others to reuse,
modify, and redistribute the code. Without a license, default copyright rules
apply to the code.

## Limitations and next steps

The model is deliberately tiny and character based. It may produce repetitive,
fragmented, or nonsensical output, especially on a short corpus. Manual
backpropagation is included for learning and is slower and more error prone
than using a production deep-learning framework.

Possible extensions include a larger corpus with a documented license,
validation-loss early stopping, learning-rate schedules, a byte-pair tokenizer,
and a faster implementation after the NumPy version is understood.
