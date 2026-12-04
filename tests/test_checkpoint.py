import numpy as np

from src.checkpoint import load_checkpoint, save_checkpoint
from src.model import TransformerConfig, TransformerLM
from src.tokenizer import CharTokenizer


def test_checkpoint_round_trip(tmp_path) -> None:
    tokenizer = CharTokenizer.from_text("abc ")
    model = TransformerLM(
        TransformerConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=4,
            d_model=8,
            n_heads=2,
            n_layers=1,
            d_ff=16,
        )
    )
    inputs = np.asarray([[0, 1, 2, 3]], dtype=np.int64)
    expected = model.forward(inputs)
    save_checkpoint(model, tmp_path / "model", tokenizer=tokenizer)
    loaded_model, loaded_tokenizer = load_checkpoint(tmp_path / "model")
    assert loaded_tokenizer == tokenizer
    np.testing.assert_allclose(loaded_model.forward(inputs), expected)
