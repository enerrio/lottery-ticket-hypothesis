from typing import Any, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, Scalar

from lth_jax.data.mnist import batches
from lth_jax.pruning.masks import apply_mask
from lth_jax.training.losses import loss_fn
from lth_jax.training.metrics import accuracy

M = TypeVar("M", bound=eqx.Module)


@eqx.filter_jit
def train_step(
    model: eqx.Module,
    optimizer: optax.GradientTransformation,
    opt_state: optax.OptState,
    x: Float[Array, "batch dim"],
    y: Int[Array, " batch"],
) -> tuple[eqx.Module, optax.OptState, Scalar]:
    """Single training step: forward, loss, grads, update."""
    loss, grads = loss_fn(model, x, y)
    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


def evaluate(
    model: eqx.Module,
    x: Float[Array, "n dim"],
    y: Int[Array, " n"],
    batch_size: int = 1024,
) -> dict[str, float]:
    """Compute loss and accuracy over a full dataset."""
    n = x.shape[0]
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb, yb = x[start:end], y[start:end]
        logits = jax.vmap(model)(xb)
        batch_loss = optax.softmax_cross_entropy_with_integer_labels(logits, yb)
        total_loss += float(jnp.mean(batch_loss))
        total_acc += float(accuracy(logits, yb))
        num_batches += 1

    return {
        "loss": total_loss / num_batches,
        "accuracy": total_acc / num_batches,
    }


def train(
    model: M,
    optimizer: optax.GradientTransformation,
    opt_state: optax.OptState,
    train_data: tuple[jnp.ndarray, jnp.ndarray],
    test_data: tuple[jnp.ndarray, jnp.ndarray],
    epochs: int,
    batch_size: int,
    key: jax.Array,
    mask: eqx.Module | None = None,
) -> tuple[M, list[dict[str, Any]], M]:
    """Train for N epochs, returning (trained_model, metrics_history, initial_params).

    The initial_params (θ_0) are saved before any training for later rewinding.
    If a mask is provided, it is re-applied after every optimizer step to
    enforce sparsity.
    """
    initial_params = model

    x_train, y_train = train_data
    x_test, y_test = test_data
    n_train = x_train.shape[0]
    steps_per_epoch = n_train // batch_size

    history: list[dict[str, Any]] = []
    batch_gen = batches(x_train, y_train, batch_size, key)

    for epoch in range(epochs):
        epoch_loss = 0.0
        for _ in range(steps_per_epoch):
            xb, yb = next(batch_gen)
            model, opt_state, loss = train_step(model, optimizer, opt_state, xb, yb)
            if mask is not None:
                model = apply_mask(model, mask)
            epoch_loss += float(loss)

        train_loss = epoch_loss / steps_per_epoch
        test_metrics = evaluate(model, x_test, y_test)

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
        }
        history.append(record)
        print(
            f"Epoch {record['epoch']:3d} | "
            f"train_loss: {train_loss:.4f} | "
            f"test_loss: {test_metrics['loss']:.4f} | "
            f"test_acc: {test_metrics['accuracy']:.4f}"
        )

    return model, history, initial_params
