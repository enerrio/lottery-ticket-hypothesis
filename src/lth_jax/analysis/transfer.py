"""EXP-005 paired one-step probes for fixed-width subnetworks."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Int

from lth_jax.analysis.growth import Network
from lth_jax.models.mlp import MLP
from lth_jax.training.loops import train_step
from lth_jax.training.losses import batch_logits
from lth_jax.training.optim import init_opt_state


def candidate(dense: MLP, ids: Int[Array, " width"]) -> Network:
    first, _, hidden, _, head = dense.layers
    return Network(
        first,
        hidden.weight[ids],
        hidden.bias[ids],
        jnp.zeros_like(head.weight[:, ids]),
        head.bias,
    )


def unit_mask(dense: MLP, ids: Int[Array, " width"]) -> MLP:
    mask = jax.tree.map(lambda x: jnp.ones_like(x) if eqx.is_array(x) else x, dense)
    keep = jnp.zeros_like(mask.layers[2].bias).at[ids].set(1)
    return eqx.tree_at(
        lambda m: (m.layers[2].weight, m.layers[2].bias, m.layers[4].weight),
        mask,
        (mask.layers[2].weight * keep[:, None], keep, mask.layers[4].weight * keep),
    )


def top_half(weights: Array) -> Array:
    ids = jax.lax.top_k(jnp.abs(weights.ravel()), weights.size // 2)[1]
    return jnp.zeros(weights.size, dtype=bool).at[ids].set(True)


@eqx.filter_jit
def probe(model: Network, opt, a, b):
    state = init_opt_state(opt, model)

    def direction(train, held):
        after, _, before, _ = train_step(model, opt, state, *train)
        loss = optax.softmax_cross_entropy_with_integer_labels(
            batch_logits(after, held[0]), held[1]
        ).mean()
        return before, loss, after.outgoing

    la, new_b, left = direction(a, b)
    lb, new_a, right = direction(b, a)
    return ((la - new_a) + (lb - new_b)) / 2, left, right


@jax.jit
def stability(a: Array, b: Array):
    left, right = top_half(a), top_half(b)
    return (left & right).sum() / (left | right).sum()
