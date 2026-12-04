"""Portable checkpoint persistence without pickle."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import TransformerConfig, TransformerLM
from .tokenizer import CharTokenizer


def _checkpoint_paths(path: str | Path) -> tuple[Path, Path]:
    base = Path(path)
    if base.suffix in {".npz", ".json"}:
        base = base.with_suffix("")
    return base.with_suffix(".npz"), base.with_suffix(".json")


def save_checkpoint(
    model: TransformerLM,
    path: str | Path,
    tokenizer: CharTokenizer | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    weights_path, metadata_path = _checkpoint_paths(path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and (weights_path.exists() or metadata_path.exists()):
        raise FileExistsError(
            f"Checkpoint already exists at {weights_path} or {metadata_path}; "
            "choose another name or pass overwrite=True."
        )
    np.savez_compressed(weights_path, **model.params)
    metadata = {
        "format_version": 1,
        "model_config": model.config.to_dict(),
        "tokenizer": tokenizer.to_dict() if tokenizer is not None else None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return weights_path, metadata_path


def load_checkpoint(
    path: str | Path,
) -> tuple[TransformerLM, CharTokenizer | None]:
    weights_path, metadata_path = _checkpoint_paths(path)
    if not weights_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Both checkpoint files are required: {weights_path} and {metadata_path}."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format.")
    config = TransformerConfig.from_dict(metadata.get("model_config", {}))
    with np.load(weights_path, allow_pickle=False) as archive:
        parameters = {
            name: np.asarray(archive[name], dtype=np.float64)
            for name in archive.files
        }
    model = TransformerLM(config, parameters=parameters)
    tokenizer_payload = metadata.get("tokenizer")
    tokenizer = (
        CharTokenizer.from_dict(tokenizer_payload)
        if tokenizer_payload is not None
        else None
    )
    if tokenizer is not None and tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Checkpoint tokenizer size does not match model vocabulary size.")
    return model, tokenizer
