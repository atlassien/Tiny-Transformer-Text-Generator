"""Character-level tokenization with explicit vocabulary validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CharTokenizer:
    """Map each character in a corpus to a stable integer ID."""

    chars: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.chars:
            raise ValueError("The vocabulary must contain at least one character.")
        if any(len(char) != 1 for char in self.chars):
            raise ValueError("Each vocabulary entry must be exactly one character.")
        if len(set(self.chars)) != len(self.chars):
            raise ValueError("The vocabulary cannot contain duplicate characters.")

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not isinstance(text, str) or not text:
            raise ValueError("Training text must be a non-empty string.")
        return cls(tuple(sorted(set(text))))

    @classmethod
    def from_dict(cls, payload: dict) -> "CharTokenizer":
        chars = payload.get("chars")
        if not isinstance(chars, list):
            raise ValueError("Tokenizer configuration must contain a character list.")
        return cls(tuple(chars))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @property
    def stoi(self) -> dict[str, int]:
        return {char: index for index, char in enumerate(self.chars)}

    @property
    def itos(self) -> dict[int, str]:
        return dict(enumerate(self.chars))

    def encode(self, text: str) -> list[int]:
        mapping = self.stoi
        unknown = sorted({char for char in text if char not in mapping})
        if unknown:
            preview = ", ".join(repr(char) for char in unknown[:5])
            raise ValueError(f"Text contains characters outside the vocabulary: {preview}")
        return [mapping[char] for char in text]

    def decode(self, ids: Iterable[int]) -> str:
        mapping = self.itos
        decoded: list[str] = []
        for token_id in ids:
            if int(token_id) != token_id or int(token_id) not in mapping:
                raise ValueError(f"Token ID {token_id!r} is outside the vocabulary.")
            decoded.append(mapping[int(token_id)])
        return "".join(decoded)

    def to_dict(self) -> dict:
        return {"chars": list(self.chars)}
