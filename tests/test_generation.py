import pytest

from src.generate import generate_text
from src.model import TransformerConfig, TransformerLM
from src.tokenizer import CharTokenizer


def test_generation_returns_prompt_plus_requested_characters() -> None:
    tokenizer = CharTokenizer.from_text("abcde ")
    model = TransformerLM(
        TransformerConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=8,
            d_model=8,
            n_heads=2,
            n_layers=1,
            d_ff=16,
        )
    )
    output = generate_text(model, tokenizer, "ab", max_new_tokens=6, seed=1)
    assert len(output) == 8
    assert output.startswith("ab")


def test_generation_validates_sampling_parameters() -> None:
    tokenizer = CharTokenizer.from_text("abc")
    model = TransformerLM(
        TransformerConfig(vocab_size=tokenizer.vocab_size, context_length=4, d_model=4, n_heads=2, n_layers=1, d_ff=8)
    )
    with pytest.raises(ValueError, match="temperature"):
        generate_text(model, tokenizer, "a", temperature=0)
    with pytest.raises(ValueError, match="top_k"):
        generate_text(model, tokenizer, "a", top_k=99)
