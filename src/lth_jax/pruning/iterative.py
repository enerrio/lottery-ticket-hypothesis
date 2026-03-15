from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from lth_jax.analysis.mask_similarity import mask_similarity
from lth_jax.pruning.magnitude import magnitude_prune
from lth_jax.pruning.masks import count_nonzero, create_full_mask
from lth_jax.pruning.rewind import rewind
from lth_jax.training.loops import train
from lth_jax.training.optim import init_opt_state


def iterative_prune(
    initial_params: eqx.Module,
    train_data: tuple[jnp.ndarray, jnp.ndarray],
    test_data: tuple[jnp.ndarray, jnp.ndarray],
    rounds: int,
    prune_fraction: float,
    epochs: int,
    batch_size: int,
    optimizer: optax.GradientTransformation,
    key: jax.Array,
    eval_every_epochs: int = 1,
) -> list[dict[str, Any]]:
    """Iterative magnitude pruning (the LTH loop).

    Each round:
      1. Train the current (masked) model to completion
      2. Prune `prune_fraction` of remaining weights by magnitude
      3. Rewind to θ_0 with the cumulative mask applied
      4. Record accuracy at this sparsity level

    Returns a list of per-round result dicts.
    """
    prev_mask = create_full_mask(initial_params)
    mask = prev_mask
    model = initial_params
    results: list[dict[str, Any]] = []

    for round_idx in range(rounds):
        key, train_key = jr.split(key)

        # Train to completion
        opt_state = init_opt_state(optimizer, model)
        trained_model, history, _ = train(
            model=model,
            optimizer=optimizer,
            opt_state=opt_state,
            train_data=train_data,
            test_data=test_data,
            epochs=epochs,
            batch_size=batch_size,
            key=train_key,
            mask=mask,
            eval_every_epochs=eval_every_epochs,
        )

        # Prune by magnitude on trained weights
        prev_mask = mask
        mask = magnitude_prune(trained_model, mask, prune_fraction)
        active, total, sparsity = count_nonzero(mask)

        # Compute mask similarity vs previous round
        similarity = mask_similarity(prev_mask, mask)

        # Rewind to θ_0 with updated mask
        model = rewind(trained_model, initial_params, mask)

        test_acc = history[-1]["test_accuracy"]
        print(
            f"Round {round_idx + 1}/{rounds} | "
            f"{active:,}/{total:,} params ({sparsity * 100:.1f}% sparse) | "
            f"test_acc: {test_acc:.4f} | "
            f"mask_sim: {similarity['overall']:.4f}"
        )

        results.append(
            {
                "round": round_idx + 1,
                "active": active,
                "total": total,
                "sparsity": sparsity,
                "test_accuracy": test_acc,
                "history": history,
                "mask_similarity": similarity,
            }
        )

    return results
