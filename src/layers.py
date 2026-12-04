"""Small differentiable NumPy building blocks used by the transformer."""

from __future__ import annotations

import numpy as np


def linear_forward(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    output = x @ weight + bias
    return output, (x, weight)


def linear_backward(
    grad_output: np.ndarray,
    cache: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, weight = cache
    grad_x = grad_output @ weight.T
    grad_weight = x.reshape(-1, x.shape[-1]).T @ grad_output.reshape(-1, grad_output.shape[-1])
    grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(axis=0)
    return grad_x, grad_weight, grad_bias


def relu_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.maximum(x, 0.0), x


def relu_backward(grad_output: np.ndarray, cache: np.ndarray) -> np.ndarray:
    return grad_output * (cache > 0.0)


def layer_norm_forward(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    inverse_std = 1.0 / np.sqrt(variance + eps)
    normalized = centered * inverse_std
    return normalized * gamma + beta, (normalized, centered, inverse_std, gamma)


def layer_norm_backward(
    grad_output: np.ndarray,
    cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normalized, centered, inverse_std, gamma = cache
    dimension = centered.shape[-1]
    grad_gamma = np.sum(grad_output * normalized, axis=tuple(range(grad_output.ndim - 1)))
    grad_beta = np.sum(grad_output, axis=tuple(range(grad_output.ndim - 1)))
    grad_normalized = grad_output * gamma
    grad_variance = np.sum(
        grad_normalized * centered * (-0.5) * inverse_std**3,
        axis=-1,
        keepdims=True,
    )
    grad_mean = (
        np.sum(-grad_normalized * inverse_std, axis=-1, keepdims=True)
        + grad_variance * np.mean(-2.0 * centered, axis=-1, keepdims=True)
    )
    grad_x = (
        grad_normalized * inverse_std
        + grad_variance * 2.0 * centered / dimension
        + grad_mean / dimension
    )
    return grad_x, grad_gamma, grad_beta
