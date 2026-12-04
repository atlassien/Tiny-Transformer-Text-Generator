import numpy as np

from src.loss import cross_entropy_with_logits
from src.model import TransformerConfig, TransformerLM


def make_small_model() -> TransformerLM:
    return TransformerLM(
        TransformerConfig(
            vocab_size=7,
            context_length=4,
            d_model=8,
            n_heads=2,
            n_layers=1,
            d_ff=16,
            seed=3,
        )
    )


def test_forward_shapes_and_backward_values_are_finite() -> None:
    model = make_small_model()
    inputs = np.asarray([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int64)
    targets = np.asarray([[1, 2, 3, 4], [2, 1, 0, 5]], dtype=np.int64)
    logits, cache = model.forward(inputs, return_cache=True)
    assert logits.shape == (2, 4, 7)
    loss, grad_logits = cross_entropy_with_logits(logits, targets)
    assert np.isfinite(loss)
    gradients = model.backward(grad_logits, cache)
    assert set(gradients) == set(model.params)
    assert all(np.isfinite(value).all() for value in gradients.values())


def test_lm_head_bias_gradient_matches_finite_difference() -> None:
    model = make_small_model()
    inputs = np.asarray([[0, 1, 2, 3]], dtype=np.int64)
    targets = np.asarray([[1, 2, 3, 4]], dtype=np.int64)
    logits, cache = model.forward(inputs, return_cache=True)
    _, grad_logits = cross_entropy_with_logits(logits, targets)
    gradients = model.backward(grad_logits, cache)

    index = 2
    original = model.params["lm_head_b"][index]
    epsilon = 1e-5
    model.params["lm_head_b"][index] = original + epsilon
    plus_loss, _ = cross_entropy_with_logits(model.forward(inputs), targets)
    model.params["lm_head_b"][index] = original - epsilon
    minus_loss, _ = cross_entropy_with_logits(model.forward(inputs), targets)
    model.params["lm_head_b"][index] = original
    numerical = (plus_loss - minus_loss) / (2.0 * epsilon)
    np.testing.assert_allclose(gradients["lm_head_b"][index], numerical, rtol=1e-4, atol=1e-5)
