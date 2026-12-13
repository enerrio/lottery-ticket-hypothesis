from dataclasses import dataclass
from typing import Any, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, Scalar

from lth_jax.data import batches
from lth_jax.pruning.masks import apply_mask
from lth_jax.training.losses import batch_logits, loss_fn

M = TypeVar("M", bound=eqx.Module)


@dataclass
class Checkpoint:
    """A snapshot of model params and optimizer state at a given iteration."""

    params: eqx.Module
    opt_state: optax.OptState | None

    @property
    def has_opt_state(self) -> bool:
        return self.opt_state is not None


@eqx.filter_jit
def train_step(
    model: M,
    optimizer: optax.GradientTransformation,
    opt_state: optax.OptState,
    x: Float[Array, "batch ..."],
    y: Int[Array, " batch"],
    mask: eqx.Module | None = None,
) -> tuple[M, optax.OptState, Scalar, Scalar]:
    """Single training step: forward, loss, grads, update."""
    loss, grads = loss_fn(model, x, y)
    grad_norm = optax.tree_utils.tree_norm(grads)
    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    if mask is not None:
        model = apply_mask(model, mask)
    return model, opt_state, loss, grad_norm


@eqx.filter_jit
def _eval_batch(
    model: eqx.Module,
    x: Float[Array, "batch ..."],
    y: Int[Array, " batch"],
) -> tuple[Scalar, Scalar]:
    """Return summed loss and the count of correct predictions."""
    logits = batch_logits(model, x)
    batch_loss = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    return jnp.sum(batch_loss), jnp.sum(jnp.argmax(logits, axis=-1) == y)


def evaluate(
    model: eqx.Module,
    x: Float[Array, "n ..."],
    y: Int[Array, " n"],
    batch_size: int = 1024,
) -> dict[str, float]:
    """Compute loss and accuracy over a full dataset."""
    model = eqx.nn.inference_mode(model)
    n = x.shape[0]
    if n == 0 or y.shape[0] != n or batch_size <= 0:
        raise ValueError("Expected nonempty paired data and a positive batch size")
    total_loss = jnp.float32(0.0)
    total_correct = jnp.int32(0)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb, yb = x[start:end], y[start:end]
        batch_loss, correct = _eval_batch(model, xb, yb)
        total_loss = total_loss + batch_loss
        total_correct = total_correct + correct

    return {
        "loss": float(total_loss) / n,
        "accuracy": int(total_correct) / n,
    }


@eqx.filter_jit
def _copy_opt_state(opt_state: optax.OptState) -> optax.OptState:
    """Deep-copy an opt_state pytree (to snapshot it at iteration k)."""
    return jax.tree.map(lambda x: x.copy() if eqx.is_array(x) else x, opt_state)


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
    rewind_iterations: list[int] | None = None,
    eval_every_epochs: int = 1,
) -> tuple[M, list[dict[str, Any]], dict[int, Checkpoint]]:
    """Train for N epochs.

    Returns (trained_model, metrics_history, checkpoints).

    checkpoints is a dict mapping iteration number to a Checkpoint containing
    the model params and (for k > 0) optimizer state at that point:
      - k=0: θ_0 (initial params before any training), opt_state=None
      - k>0: params and opt_state snapshotted at iteration k

    If rewind_iterations is None or empty, defaults to [0] (classic θ_0 only).
    """
    if rewind_iterations is None or len(rewind_iterations) == 0:
        rewind_iterations = [0]
    if eval_every_epochs < 1:
        raise ValueError("eval_every_epochs must be >= 1")
    # Ensure 0 is always included (we always want θ_0)
    if 0 not in rewind_iterations:
        rewind_iterations = [0, *rewind_iterations]

    pending_k = set(rewind_iterations) - {0}
    checkpoints: dict[int, Checkpoint] = {0: Checkpoint(params=model, opt_state=None)}

    x_train, y_train = train_data
    x_test, y_test = test_data
    n_train = x_train.shape[0]
    if not 0 < batch_size <= n_train or epochs < 1:
        raise ValueError("Training requires at least one epoch and one full batch")
    steps_per_epoch = n_train // batch_size
    total_steps = steps_per_epoch * epochs
    if any(k < 0 or k > total_steps for k in pending_k):
        raise ValueError(f"Rewind iterations must be between 0 and {total_steps}")

    history: list[dict[str, Any]] = []
    batch_gen = batches(x_train, y_train, batch_size, key)
    global_step = 0

    for epoch in range(epochs):
        epoch_loss = jnp.float32(0.0)
        epoch_grad_norm = jnp.float32(0.0)
        for _ in range(steps_per_epoch):
            xb, yb = next(batch_gen)
            model, opt_state, loss, grad_norm = train_step(
                model, optimizer, opt_state, xb, yb, mask
            )
            epoch_loss = epoch_loss + loss
            epoch_grad_norm = epoch_grad_norm + grad_norm
            global_step += 1

            if global_step in pending_k:
                checkpoints[global_step] = Checkpoint(
                    params=model,
                    opt_state=_copy_opt_state(opt_state),
                )
                pending_k.discard(global_step)
                print(f"  [checkpoint saved at iteration {global_step}]")

        train_loss = float(epoch_loss) / steps_per_epoch
        avg_grad_norm = float(epoch_grad_norm) / steps_per_epoch
        should_eval = (epoch + 1) % eval_every_epochs == 0 or epoch == epochs - 1
        if not should_eval:
            continue

        test_metrics = evaluate(model, x_test, y_test)

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "grad_norm": avg_grad_norm,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
        }
        history.append(record)
        print(
            f"Epoch {record['epoch']:3d} | "
            f"train_loss: {train_loss:.4f} | "
            f"grad_norm: {avg_grad_norm:.4f} | "
            f"test_loss: {test_metrics['loss']:.4f} | "
            f"test_acc: {test_metrics['accuracy']:.4f}"
        )

    return model, history, checkpoints
