"""Text loading, train/validation splitting, and random mini-batches."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .tokenizer import CharTokenizer


def load_text(path: str | Path) -> str:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Training text file does not exist: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Training text must contain at least one non-whitespace character.")
    return text


def encode_text(text: str, tokenizer: CharTokenizer) -> np.ndarray:
    ids = tokenizer.encode(text)
    return np.asarray(ids, dtype=np.int64)


def split_ids(
    ids: np.ndarray,
    val_fraction: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a one-dimensional encoded corpus without shuffling its order."""

    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError("Encoded text must be a one-dimensional array.")
    if len(ids) < 4:
        raise ValueError("The corpus must contain at least four characters.")
    if not 0.0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be greater than 0 and less than 0.5.")
    split_at = int(len(ids) * (1.0 - val_fraction))
    split_at = min(max(split_at, 2), len(ids) - 2)
    return ids[:split_at], ids[split_at:]


def make_batch(
    ids: np.ndarray,
    batch_size: int,
    context_length: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample next-character input/target windows from encoded text."""

    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError("Encoded text must be a one-dimensional array.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if context_length < 1:
        raise ValueError("context_length must be positive.")
    max_start = len(ids) - context_length - 1
    if max_start < 0:
        raise ValueError(
            "The corpus must contain at least context_length + 1 characters."
        )
    starts = rng.integers(0, max_start + 1, size=batch_size)
    x = np.stack([ids[start : start + context_length] for start in starts])
    y = np.stack([ids[start + 1 : start + context_length + 1] for start in starts])
    return x, y
