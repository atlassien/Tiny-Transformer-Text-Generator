"""Autoregressive character generation with temperature and top-k sampling."""

from __future__ import annotations

import numpy as np

from .model import TransformerLM
from .tokenizer import CharTokenizer


def generate_text(
    model: TransformerLM,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.8,
    top_k: int | None = 5,
    seed: int | None = None,
) -> str:
    if not prompt:
        raise ValueError("prompt must contain at least one character.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite number greater than zero.")
    if top_k is not None and (top_k < 1 or top_k > tokenizer.vocab_size):
        raise ValueError("top_k must be between 1 and the vocabulary size, or None.")

    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("prompt must contain at least one known character.")
    rng = np.random.default_rng(seed)
    generated = list(token_ids)
    for _ in range(max_new_tokens):
        context = generated[-model.config.context_length :]
        input_ids = np.asarray([context], dtype=np.int64)
        logits = model.forward(input_ids)[0, -1].astype(np.float64)
        logits /= temperature
        if top_k is not None and top_k < len(logits):
            candidate_ids = np.argpartition(logits, -top_k)[-top_k:]
            filtered = np.full_like(logits, -np.inf)
            filtered[candidate_ids] = logits[candidate_ids]
            logits = filtered
        shifted = logits - np.max(logits)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum()
        next_id = int(rng.choice(len(probabilities), p=probabilities))
        generated.append(next_id)
    return tokenizer.decode(generated)
