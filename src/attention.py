"""Causal multi-head self-attention and its explicit NumPy backward pass."""

from __future__ import annotations

import numpy as np

from .layers import linear_backward, linear_forward


def causal_mask(sequence_length: int) -> np.ndarray:
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive.")
    return np.tril(np.ones((sequence_length, sequence_length), dtype=bool))


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=axis, keepdims=True)


class CausalSelfAttention:
    """Attention layer whose parameter names are scoped by prefix."""

    def __init__(self, n_heads: int, prefix: str) -> None:
        if n_heads < 1:
            raise ValueError("n_heads must be positive.")
        self.n_heads = n_heads
        self.prefix = prefix

    def forward(
        self,
        x: np.ndarray,
        params: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, dict]:
        if x.ndim != 3:
            raise ValueError("Attention input must have shape (batch, sequence, channels).")
        batch_size, sequence_length, channels = x.shape
        if channels % self.n_heads:
            raise ValueError("The channel count must be divisible by n_heads.")
        head_dim = channels // self.n_heads
        prefix = self.prefix

        q, q_cache = linear_forward(x, params[f"{prefix}.wq"], params[f"{prefix}.bq"])
        k, k_cache = linear_forward(x, params[f"{prefix}.wk"], params[f"{prefix}.bk"])
        v, v_cache = linear_forward(x, params[f"{prefix}.wv"], params[f"{prefix}.bv"])
        q_heads = q.reshape(batch_size, sequence_length, self.n_heads, head_dim).transpose(0, 2, 1, 3)
        k_heads = k.reshape(batch_size, sequence_length, self.n_heads, head_dim).transpose(0, 2, 1, 3)
        v_heads = v.reshape(batch_size, sequence_length, self.n_heads, head_dim).transpose(0, 2, 1, 3)

        scale = 1.0 / np.sqrt(head_dim)
        scores = (q_heads @ k_heads.transpose(0, 1, 3, 2)) * scale
        mask = causal_mask(sequence_length)
        masked_scores = np.where(mask[None, None, :, :], scores, -1.0e9)
        attention = _softmax(masked_scores, axis=-1)
        context_heads = attention @ v_heads
        context = context_heads.transpose(0, 2, 1, 3).reshape(batch_size, sequence_length, channels)
        output, output_cache = linear_forward(
            context,
            params[f"{prefix}.wo"],
            params[f"{prefix}.bo"],
        )
        cache = {
            "x": x,
            "q_heads": q_heads,
            "k_heads": k_heads,
            "v_heads": v_heads,
            "attention": attention,
            "context_heads": context_heads,
            "mask": mask,
            "scale": scale,
            "q_cache": q_cache,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "output_cache": output_cache,
        }
        return output, cache

    def backward(
        self,
        grad_output: np.ndarray,
        cache: dict,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        prefix = self.prefix
        grad_context, grad_wo, grad_bo = linear_backward(
            grad_output, cache["output_cache"]
        )
        grad_context_heads = grad_context.reshape(
            grad_context.shape[0],
            grad_context.shape[1],
            self.n_heads,
            grad_context.shape[2] // self.n_heads,
        ).transpose(0, 2, 1, 3)

        attention = cache["attention"]
        q_heads = cache["q_heads"]
        k_heads = cache["k_heads"]
        v_heads = cache["v_heads"]
        grad_attention = grad_context_heads @ v_heads.transpose(0, 1, 3, 2)
        grad_v_heads = attention.transpose(0, 1, 3, 2) @ grad_context_heads
        grad_scores = attention * (
            grad_attention
            - np.sum(grad_attention * attention, axis=-1, keepdims=True)
        )
        grad_scores = np.where(cache["mask"][None, None, :, :], grad_scores, 0.0)
        grad_scores *= cache["scale"]
        grad_q_heads = grad_scores @ k_heads
        grad_k_heads = grad_scores.transpose(0, 1, 3, 2) @ q_heads

        grad_q = grad_q_heads.transpose(0, 2, 1, 3).reshape(cache["x"].shape)
        grad_k = grad_k_heads.transpose(0, 2, 1, 3).reshape(cache["x"].shape)
        grad_v = grad_v_heads.transpose(0, 2, 1, 3).reshape(cache["x"].shape)
        grad_x_q, grad_wq, grad_bq = linear_backward(grad_q, cache["q_cache"])
        grad_x_k, grad_wk, grad_bk = linear_backward(grad_k, cache["k_cache"])
        grad_x_v, grad_wv, grad_bv = linear_backward(grad_v, cache["v_cache"])

        gradients = {
            f"{prefix}.wq": grad_wq,
            f"{prefix}.bq": grad_bq,
            f"{prefix}.wk": grad_wk,
            f"{prefix}.bk": grad_bk,
            f"{prefix}.wv": grad_wv,
            f"{prefix}.bv": grad_bv,
            f"{prefix}.wo": grad_wo,
            f"{prefix}.bo": grad_bo,
        }
        return grad_x_q + grad_x_k + grad_x_v, gradients
