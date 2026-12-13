from collections.abc import Callable
from typing import cast

import equinox as eqx
import jax
import optax
from beartype import beartype
from jaxtyping import Array, Float, Int, Scalar, jaxtyped


def batch_logits(
    model: eqx.Module, x: Float[Array, "batch ..."]
) -> Float[Array, "batch classes"]:
    """Apply a single-example Equinox classifier to a batch."""
    # Equinox modules need not define __call__, but our classifiers do.
    classifier = cast(Callable[[Array], Array], model)
    return jax.vmap(classifier)(x)


@eqx.filter_value_and_grad
@jaxtyped(typechecker=beartype)
def loss_fn(
    model: eqx.Module,
    x: Float[Array, "batch ..."],
    y: Int[Array, " batch"],
) -> Scalar:
    """Forward pass + mean softmax cross-entropy loss over a batch."""
    logits = batch_logits(model, x)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    return loss.mean()
