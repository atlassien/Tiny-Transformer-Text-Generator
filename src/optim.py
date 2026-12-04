"""A small Adam optimizer implemented with NumPy arrays."""

from __future__ import annotations

import numpy as np


class Adam:
    def __init__(
        self,
        learning_rate: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        clip_norm: float | None = 1.0,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not 0 < beta1 < 1 or not 0 < beta2 < 1:
            raise ValueError("beta1 and beta2 must be between 0 and 1.")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        if clip_norm is not None and clip_norm <= 0:
            raise ValueError("clip_norm must be positive or None.")
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.clip_norm = clip_norm
        self.step_count = 0
        self.first_moment: dict[str, np.ndarray] = {}
        self.second_moment: dict[str, np.ndarray] = {}

    def step(
        self,
        parameters: dict[str, np.ndarray],
        gradients: dict[str, np.ndarray],
    ) -> float:
        if set(parameters) != set(gradients):
            raise ValueError("Parameters and gradients must contain the same keys.")
        total_squared_norm = sum(
            float(np.sum(gradient * gradient)) for gradient in gradients.values()
        )
        gradient_norm = float(np.sqrt(total_squared_norm))
        scale = 1.0
        if self.clip_norm is not None and gradient_norm > self.clip_norm:
            scale = self.clip_norm / (gradient_norm + 1e-12)

        self.step_count += 1
        correction1 = 1.0 - self.beta1**self.step_count
        correction2 = 1.0 - self.beta2**self.step_count
        for name, parameter in parameters.items():
            gradient = gradients[name] * scale
            first = self.first_moment.setdefault(name, np.zeros_like(parameter))
            second = self.second_moment.setdefault(name, np.zeros_like(parameter))
            first *= self.beta1
            first += (1.0 - self.beta1) * gradient
            second *= self.beta2
            second += (1.0 - self.beta2) * gradient * gradient
            first_hat = first / correction1
            second_hat = second / correction2
            parameter -= self.learning_rate * first_hat / (np.sqrt(second_hat) + self.epsilon)
        return gradient_norm
