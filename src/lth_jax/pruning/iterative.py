from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from lth_jax.analysis.mask_similarity import weight_rank_correlation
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
    on_round: Callable[[int, eqx.Module], None] | None = None,
) -> list[dict[str, Any]]:
    """Iterative magnitude pruning (the LTH loop).

    Round one trains the dense model. Each result describes the mask used
    during that round, including its accuracy and weight rank correlation
    with the preceding round. Between rounds, prune the trained model and
    rewind the survivors to the supplied checkpoint.

    Returns a list of per-round result dicts.
    """
    mask = create_full_mask(initial_params)
    model = initial_params
    results: list[dict[str, Any]] = []
    prev_trained_model: eqx.Module | None = None
    prev_mask: eqx.Module | None = None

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

        # Compute weight magnitude rank correlation vs previous round
        rank_corr = None
        if prev_trained_model is not None and prev_mask is not None:
            rank_corr = weight_rank_correlation(
                prev_trained_model,
                prev_mask,
                trained_model,
                mask,
            )

        prev_trained_model = trained_model
        prev_mask = mask

        active, total, sparsity = count_nonzero(mask)
        test_acc = history[-1]["test_accuracy"]
        overall = rank_corr["overall"] if rank_corr else None
        corr_str = f"{overall:.4f}" if overall is not None else "n/a"
        print(
            f"Round {round_idx + 1}/{rounds} | "
            f"{active:,}/{total:,} params ({sparsity * 100:.1f}% sparse) | "
            f"test_acc: {test_acc:.4f} | "
            f"rank_corr: {corr_str}"
        )

        results.append(
            {
                "round": round_idx + 1,
                "active": active,
                "total": total,
                "sparsity": sparsity,
                "test_accuracy": test_acc,
                "history": history,
                "mask_similarity": rank_corr,
            }
        )

        if on_round is not None:
            on_round(round_idx + 1, mask)

        if round_idx + 1 < rounds:
            mask = magnitude_prune(trained_model, mask, prune_fraction)
            model = rewind(trained_model, initial_params, mask)

    return results
