import pytest

from src.tokenizer import CharTokenizer


def test_encode_decode_round_trip() -> None:
    tokenizer = CharTokenizer.from_text("cab cab")
    encoded = tokenizer.encode("cab")
    assert tokenizer.decode(encoded) == "cab"
    assert tokenizer.vocab_size == 4


def test_unknown_character_is_rejected() -> None:
    tokenizer = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="outside the vocabulary"):
        tokenizer.encode("z")


def test_invalid_token_id_is_rejected() -> None:
    tokenizer = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="outside the vocabulary"):
        tokenizer.decode([99])
