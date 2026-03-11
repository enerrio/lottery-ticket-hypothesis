import equinox as eqx
import jax
import optax
from beartype import beartype
from jaxtyping import Array, Float, Int, Scalar, jaxtyped


@eqx.filter_value_and_grad
@jaxtyped(typechecker=beartype)
def loss_fn(
    model: eqx.Module,
    x: Float[Array, "batch dim1"],
    y: Int[Array, " batch"],
) -> Scalar:
    """Forward pass + mean softmax cross-entropy loss over a batch."""
    logits = jax.vmap(model)(x)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    return loss.mean()
