from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp

from lth_jax.pruning.magnitude import magnitude_prune
from lth_jax.pruning.masks import apply_mask, count_nonzero, create_full_mask
from lth_jax.pruning.rewind import rewind
from lth_jax.training.loops import train
from lth_jax.training.optim import create_optimizer


def one_shot_prune(
    trained_model: eqx.Module,
    initial_params: eqx.Module,
    prune_fraction: float,
    train_data: tuple[jnp.ndarray, jnp.ndarray],
    test_data: tuple[jnp.ndarray, jnp.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
    key: jax.Array,
    optimizer_name: str = "adam",
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> dict[str, Any]:
    """Run one-shot pruning: prune by magnitude, rewind to θ_0, retrain.

    Returns a dict with the mask, trained model, history, and sparsity info.
    """
    # 1. Create mask by pruning trained model's weights
    mask = create_full_mask(trained_model)
    mask = magnitude_prune(trained_model, mask, prune_fraction)
    active, total, sparsity = count_nonzero(mask)
    print(
        f"Pruned {prune_fraction * 100:.0f}% → "
        f"{active:,}/{total:,} params remaining "
        f"({sparsity * 100:.1f}% sparse)"
    )

    # 2. Rewind to initial weights with mask applied
    rewound_model = rewind(trained_model, initial_params, mask)

    # 3. Retrain the winning ticket
    optimizer, opt_state = create_optimizer(
        rewound_model,
        lr=lr,
        optimizer_name=optimizer_name,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    trained_ticket, history, _ = train(
        model=rewound_model,
        optimizer=optimizer,
        opt_state=opt_state,
        train_data=train_data,
        test_data=test_data,
        epochs=epochs,
        batch_size=batch_size,
        key=key,
        mask=mask,
    )

    return {
        "mask": mask,
        "model": trained_ticket,
        "history": history,
        "active": active,
        "total": total,
        "sparsity": sparsity,
    }


def random_reinit_baseline(
    mask: eqx.Module,
    model_factory: Callable[[jax.Array], eqx.Module],
    model_key: jax.Array,
    train_data: tuple[jnp.ndarray, jnp.ndarray],
    test_data: tuple[jnp.ndarray, jnp.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
    key: jax.Array,
    optimizer_name: str = "adam",
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> dict[str, Any]:
    """Control: same mask but with fresh random weights instead of θ_0."""
    fresh_model = model_factory(model_key)
    masked_model = apply_mask(fresh_model, mask)

    optimizer, opt_state = create_optimizer(
        masked_model,
        lr=lr,
        optimizer_name=optimizer_name,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    trained_model, history, _ = train(
        model=masked_model,
        optimizer=optimizer,
        opt_state=opt_state,
        train_data=train_data,
        test_data=test_data,
        epochs=epochs,
        batch_size=batch_size,
        key=key,
        mask=mask,
    )

    return {
        "model": trained_model,
        "history": history,
    }
