import numpy as np

from src.model import TransformerConfig, TransformerLM
from src.optim import Adam
from src.train import train_model


def test_training_records_loss_and_restores_finite_parameters() -> None:
    model = TransformerLM(
        TransformerConfig(
            vocab_size=6,
            context_length=4,
            d_model=8,
            n_heads=2,
            n_layers=1,
            d_ff=16,
            seed=8,
        )
    )
    corpus = np.tile(np.arange(6, dtype=np.int64), 20)
    history = train_model(
        model,
        corpus[:-12],
        corpus[-12:],
        Adam(learning_rate=0.001),
        steps=3,
        batch_size=2,
        context_length=4,
        rng=np.random.default_rng(9),
        eval_interval=1,
        restore_best=True,
    )
    assert len(history) == 3
    assert all(np.isfinite(record["val_loss"]) for record in history)
    assert all(np.isfinite(parameter).all() for parameter in model.params.values())
