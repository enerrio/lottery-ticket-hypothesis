import jax.numpy as jnp
from beartype import beartype
from jaxtyping import Array, Float, Int, jaxtyped


@jaxtyped(typechecker=beartype)
def accuracy(
    logits: Float[Array, "batch classes"],
    labels: Int[Array, " batch"],
) -> Float[Array, ""]:
    """Fraction of correct predictions in a batch."""
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == labels)
