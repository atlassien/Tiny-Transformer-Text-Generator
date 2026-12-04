"""Numerically stable next-token cross-entropy loss."""

from __future__ import annotations

import numpy as np


def cross_entropy_with_logits(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return mean loss and its gradient with respect to logits."""

    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if logits.ndim != 3:
        raise ValueError("logits must have shape (batch, sequence, vocabulary).")
    if targets.shape != logits.shape[:2]:
        raise ValueError("targets must have shape (batch, sequence).")
    vocabulary_size = logits.shape[-1]
    if np.any(targets < 0) or np.any(targets >= vocabulary_size):
        raise ValueError("targets contain an ID outside the vocabulary.")

    flat_logits = logits.reshape(-1, vocabulary_size)
    flat_targets = targets.reshape(-1)
    shifted = flat_logits - flat_logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
    loss = -np.log(probabilities[np.arange(len(flat_targets)), flat_targets]).mean()

    grad = probabilities
    grad[np.arange(len(flat_targets)), flat_targets] -= 1.0
    grad /= len(flat_targets)
    return float(loss), grad.reshape(logits.shape)
