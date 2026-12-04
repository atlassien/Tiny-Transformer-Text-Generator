"""Mini-batch training helpers for the NumPy transformer."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .data import make_batch
from .loss import cross_entropy_with_logits
from .model import TransformerLM
from .optim import Adam


def evaluate_loss(
    model: TransformerLM,
    ids: np.ndarray,
    batch_size: int,
    context_length: int,
    rng: np.random.Generator,
    batches: int = 2,
) -> float:
    if batches < 1:
        raise ValueError("batches must be positive.")
    losses: list[float] = []
    for _ in range(batches):
        inputs, targets = make_batch(ids, batch_size, context_length, rng)
        logits = model.forward(inputs)
        loss, _ = cross_entropy_with_logits(logits, targets)
        losses.append(loss)
    return float(np.mean(losses))


def train_model(
    model: TransformerLM,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    optimizer: Adam,
    steps: int,
    batch_size: int,
    context_length: int,
    rng: np.random.Generator,
    eval_interval: int = 100,
    eval_batches: int = 2,
    restore_best: bool = True,
    progress_callback: Callable[[int, float, float, list[dict]], None] | None = None,
) -> list[dict]:
    """Train and return records containing step, train loss, and validation loss."""

    if steps < 1:
        raise ValueError("steps must be positive.")
    if eval_interval < 1:
        raise ValueError("eval_interval must be positive.")
    if not isinstance(restore_best, bool):
        raise ValueError("restore_best must be a boolean.")
    history: list[dict] = []
    best_validation_loss = float("inf")
    best_parameters = {
        name: parameter.copy() for name, parameter in model.params.items()
    }
    for step in range(1, steps + 1):
        inputs, targets = make_batch(train_ids, batch_size, context_length, rng)
        logits, cache = model.forward(inputs, return_cache=True)
        loss, grad_logits = cross_entropy_with_logits(logits, targets)
        gradients = model.backward(grad_logits, cache)
        optimizer.step(model.params, gradients)

        if step == 1 or step % eval_interval == 0 or step == steps:
            validation_loss = evaluate_loss(
                model,
                val_ids,
                batch_size,
                context_length,
                rng,
                batches=eval_batches,
            )
            record = {
                "step": step,
                "train_loss": float(loss),
                "val_loss": float(validation_loss),
            }
            history.append(record)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_parameters = {
                    name: parameter.copy() for name, parameter in model.params.items()
                }
            if progress_callback is not None:
                progress_callback(step, float(loss), float(validation_loss), history)
    if restore_best:
        for name, parameter in best_parameters.items():
            model.params[name][...] = parameter
    return history
