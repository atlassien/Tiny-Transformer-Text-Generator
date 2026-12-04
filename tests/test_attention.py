import numpy as np

from src.attention import causal_mask


def test_causal_mask_hides_future_positions() -> None:
    mask = causal_mask(4)
    expected = np.asarray(
        [
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ]
    )
    np.testing.assert_array_equal(mask, expected)
