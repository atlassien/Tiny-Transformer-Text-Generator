"""A compact character-level transformer with manual forward/backward passes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .attention import CausalSelfAttention
from .layers import (
    layer_norm_backward,
    layer_norm_forward,
    linear_backward,
    linear_forward,
    relu_backward,
    relu_forward,
)


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    context_length: int = 64
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    seed: int = 42

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if self.context_length < 1:
            raise ValueError("context_length must be positive.")
        if self.d_model < 1 or self.d_ff < 1:
            raise ValueError("d_model and d_ff must be positive.")
        if self.n_heads < 1 or self.n_layers < 1:
            raise ValueError("n_heads and n_layers must be positive.")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "TransformerConfig":
        fields = {
            "vocab_size",
            "context_length",
            "d_model",
            "n_heads",
            "n_layers",
            "d_ff",
            "seed",
        }
        missing = fields.difference(payload)
        if missing:
            raise ValueError(f"Model configuration is missing fields: {sorted(missing)}")
        return cls(**{field: int(payload[field]) for field in fields})


class TransformerLM:
    """Transformer decoder that predicts the next character at every position."""

    def __init__(
        self,
        config: TransformerConfig,
        parameters: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.config = config
        self.params = (
            self._initialize_parameters(np.random.default_rng(config.seed))
            if parameters is None
            else parameters
        )
        self._validate_parameters()
        self.attention_layers = [
            CausalSelfAttention(config.n_heads, f"blocks.{index}")
            for index in range(config.n_layers)
        ]

    def _initialize_parameters(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        config = self.config

        def weight(shape: tuple[int, ...], scale: float = 0.02) -> np.ndarray:
            return (rng.standard_normal(shape) * scale).astype(np.float64)

        params: dict[str, np.ndarray] = {
            "token_embedding": weight((config.vocab_size, config.d_model)),
            "position_embedding": weight((config.context_length, config.d_model)),
            "ln_f_gamma": np.ones(config.d_model, dtype=np.float64),
            "ln_f_beta": np.zeros(config.d_model, dtype=np.float64),
            "lm_head_w": weight((config.d_model, config.vocab_size)),
            "lm_head_b": np.zeros(config.vocab_size, dtype=np.float64),
        }
        for index in range(config.n_layers):
            prefix = f"blocks.{index}"
            params.update(
                {
                    f"{prefix}.ln1_gamma": np.ones(config.d_model, dtype=np.float64),
                    f"{prefix}.ln1_beta": np.zeros(config.d_model, dtype=np.float64),
                    f"{prefix}.wq": weight((config.d_model, config.d_model)),
                    f"{prefix}.bq": np.zeros(config.d_model, dtype=np.float64),
                    f"{prefix}.wk": weight((config.d_model, config.d_model)),
                    f"{prefix}.bk": np.zeros(config.d_model, dtype=np.float64),
                    f"{prefix}.wv": weight((config.d_model, config.d_model)),
                    f"{prefix}.bv": np.zeros(config.d_model, dtype=np.float64),
                    f"{prefix}.wo": weight((config.d_model, config.d_model)),
                    f"{prefix}.bo": np.zeros(config.d_model, dtype=np.float64),
                    f"{prefix}.ln2_gamma": np.ones(config.d_model, dtype=np.float64),
                    f"{prefix}.ln2_beta": np.zeros(config.d_model, dtype=np.float64),
                    f"{prefix}.w1": weight((config.d_model, config.d_ff)),
                    f"{prefix}.b1": np.zeros(config.d_ff, dtype=np.float64),
                    f"{prefix}.w2": weight((config.d_ff, config.d_model)),
                    f"{prefix}.b2": np.zeros(config.d_model, dtype=np.float64),
                }
            )
        return params

    def _validate_parameters(self) -> None:
        expected = self._expected_shapes()
        if set(self.params) != set(expected):
            missing = sorted(set(expected).difference(self.params))
            extra = sorted(set(self.params).difference(expected))
            raise ValueError(f"Parameter keys do not match. Missing={missing}, extra={extra}")
        for name, shape in expected.items():
            array = np.asarray(self.params[name])
            if array.shape != shape:
                raise ValueError(
                    f"Parameter {name} has shape {array.shape}; expected {shape}."
                )
            if not np.issubdtype(array.dtype, np.floating):
                raise ValueError(f"Parameter {name} must use a floating-point dtype.")

    def _expected_shapes(self) -> dict[str, tuple[int, ...]]:
        config = self.config
        expected = {
            "token_embedding": (config.vocab_size, config.d_model),
            "position_embedding": (config.context_length, config.d_model),
            "ln_f_gamma": (config.d_model,),
            "ln_f_beta": (config.d_model,),
            "lm_head_w": (config.d_model, config.vocab_size),
            "lm_head_b": (config.vocab_size,),
        }
        for index in range(config.n_layers):
            prefix = f"blocks.{index}"
            expected.update(
                {
                    f"{prefix}.ln1_gamma": (config.d_model,),
                    f"{prefix}.ln1_beta": (config.d_model,),
                    f"{prefix}.wq": (config.d_model, config.d_model),
                    f"{prefix}.bq": (config.d_model,),
                    f"{prefix}.wk": (config.d_model, config.d_model),
                    f"{prefix}.bk": (config.d_model,),
                    f"{prefix}.wv": (config.d_model, config.d_model),
                    f"{prefix}.bv": (config.d_model,),
                    f"{prefix}.wo": (config.d_model, config.d_model),
                    f"{prefix}.bo": (config.d_model,),
                    f"{prefix}.ln2_gamma": (config.d_model,),
                    f"{prefix}.ln2_beta": (config.d_model,),
                    f"{prefix}.w1": (config.d_model, config.d_ff),
                    f"{prefix}.b1": (config.d_ff,),
                    f"{prefix}.w2": (config.d_ff, config.d_model),
                    f"{prefix}.b2": (config.d_model,),
                }
            )
        return expected

    @property
    def parameter_count(self) -> int:
        return int(sum(np.prod(value.shape) for value in self.params.values()))

    def _validate_token_ids(self, token_ids: np.ndarray) -> np.ndarray:
        token_ids = np.asarray(token_ids, dtype=np.int64)
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence).")
        if token_ids.shape[1] < 1:
            raise ValueError("The sequence must contain at least one token.")
        if token_ids.shape[1] > self.config.context_length:
            raise ValueError(
                f"Sequence length {token_ids.shape[1]} exceeds context length "
                f"{self.config.context_length}."
            )
        if np.any(token_ids < 0) or np.any(token_ids >= self.config.vocab_size):
            raise ValueError("token_ids contain an ID outside the vocabulary.")
        return token_ids

    def forward(
        self,
        token_ids: np.ndarray,
        return_cache: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict]:
        token_ids = self._validate_token_ids(token_ids)
        batch_size, sequence_length = token_ids.shape
        positions = self.params["position_embedding"][:sequence_length]
        x = self.params["token_embedding"][token_ids] + positions[None, :, :]
        block_caches: list[dict] = []

        for index, attention_layer in enumerate(self.attention_layers):
            prefix = f"blocks.{index}"
            x_before = x
            normalized_1, norm_1_cache = layer_norm_forward(
                x,
                self.params[f"{prefix}.ln1_gamma"],
                self.params[f"{prefix}.ln1_beta"],
            )
            attention_output, attention_cache = attention_layer.forward(
                normalized_1, self.params
            )
            x_after_attention = x + attention_output
            normalized_2, norm_2_cache = layer_norm_forward(
                x_after_attention,
                self.params[f"{prefix}.ln2_gamma"],
                self.params[f"{prefix}.ln2_beta"],
            )
            feed_forward_1, feed_forward_1_cache = linear_forward(
                normalized_2,
                self.params[f"{prefix}.w1"],
                self.params[f"{prefix}.b1"],
            )
            activated, relu_cache = relu_forward(feed_forward_1)
            feed_forward_2, feed_forward_2_cache = linear_forward(
                activated,
                self.params[f"{prefix}.w2"],
                self.params[f"{prefix}.b2"],
            )
            x = x_after_attention + feed_forward_2
            block_caches.append(
                {
                    "x_before": x_before,
                    "norm_1_cache": norm_1_cache,
                    "attention_cache": attention_cache,
                    "x_after_attention": x_after_attention,
                    "norm_2_cache": norm_2_cache,
                    "feed_forward_1_cache": feed_forward_1_cache,
                    "relu_cache": relu_cache,
                    "feed_forward_2_cache": feed_forward_2_cache,
                }
            )

        normalized_final, final_norm_cache = layer_norm_forward(
            x,
            self.params["ln_f_gamma"],
            self.params["ln_f_beta"],
        )
        logits, head_cache = linear_forward(
            normalized_final,
            self.params["lm_head_w"],
            self.params["lm_head_b"],
        )
        if not return_cache:
            return logits
        return logits, {
            "token_ids": token_ids,
            "sequence_length": sequence_length,
            "block_caches": block_caches,
            "final_norm_cache": final_norm_cache,
            "head_cache": head_cache,
        }

    def backward(self, grad_logits: np.ndarray, cache: dict) -> dict[str, np.ndarray]:
        if grad_logits.ndim != 3:
            raise ValueError("grad_logits must have shape (batch, sequence, vocabulary).")
        gradients = {name: np.zeros_like(value) for name, value in self.params.items()}
        grad_final_norm, gradients["lm_head_w"], gradients["lm_head_b"] = linear_backward(
            grad_logits, cache["head_cache"]
        )
        grad_x, gradients["ln_f_gamma"], gradients["ln_f_beta"] = layer_norm_backward(
            grad_final_norm, cache["final_norm_cache"]
        )

        for index in reversed(range(self.config.n_layers)):
            prefix = f"blocks.{index}"
            block = cache["block_caches"][index]
            grad_x_after_attention = grad_x
            grad_activated, gradients[f"{prefix}.w2"], gradients[f"{prefix}.b2"] = (
                linear_backward(grad_x, block["feed_forward_2_cache"])
            )
            grad_feed_forward_1 = relu_backward(grad_activated, block["relu_cache"])
            grad_norm_2, gradients[f"{prefix}.w1"], gradients[f"{prefix}.b1"] = (
                linear_backward(grad_feed_forward_1, block["feed_forward_1_cache"])
            )
            grad_x_after_attention_from_norm, gradients[f"{prefix}.ln2_gamma"], gradients[
                f"{prefix}.ln2_beta"
            ] = layer_norm_backward(grad_norm_2, block["norm_2_cache"])
            grad_x_after_attention += grad_x_after_attention_from_norm

            grad_norm_1, attention_gradients = self.attention_layers[index].backward(
                grad_x_after_attention, block["attention_cache"]
            )
            for name, gradient in attention_gradients.items():
                gradients[name] = gradient
            grad_x_before_attention, gradients[f"{prefix}.ln1_gamma"], gradients[
                f"{prefix}.ln1_beta"
            ] = layer_norm_backward(grad_norm_1, block["norm_1_cache"])
            grad_x = grad_x_after_attention + grad_x_before_attention

        np.add.at(gradients["token_embedding"], cache["token_ids"], grad_x)
        gradients["position_embedding"][: cache["sequence_length"]] = grad_x.sum(axis=0)
        return gradients
