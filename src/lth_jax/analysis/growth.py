"""Single-event growth of the last ReLU layer of LeNet-300-100."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from lth_jax.models.mlp import MLP


class Network(eqx.Module):
    first: eqx.nn.Linear
    incoming: Array
    bias: Array
    outgoing: Array
    intercept: Array

    @classmethod
    def prefix(cls, dense: MLP, width: int):
        first, _, hidden, _, head = dense.layers
        return cls(
            first,
            hidden.weight[:width],
            hidden.bias[:width],
            head.weight[:, :width],
            head.bias,
        )

    def __call__(self, x: Float[Array, "784"]) -> Float[Array, "10"]:
        h = jax.nn.relu(self.first(x))
        return (
            self.outgoing @ jax.nn.relu(self.incoming @ h + self.bias) + self.intercept
        )


def gradients(
    model: Network,
    pool: eqx.nn.Linear,
    x: Float[Array, "batch 784"],
    y: Int[Array, " batch"],
):
    """Mean CE gradients for zero-initialized candidate output columns."""
    h = jax.nn.relu(jax.vmap(model.first)(x))
    active = jax.nn.relu(h @ model.incoming.T + model.bias)
    logits = active @ model.outgoing.T + model.intercept
    residual = jax.nn.softmax(logits) - jax.nn.one_hot(y, 10)
    candidates = jax.nn.relu(jax.vmap(pool)(h))
    return candidates.T @ residual / len(y)


def scores(a: Array, b: Array, method: str):
    left, right = jnp.linalg.norm(a, axis=1), jnp.linalg.norm(b, axis=1)
    if method == "magnitude":
        return (left + right) / 2
    if method == "agreement":
        scale = left * right
        return jnp.where(scale > 0, (a * b).sum(axis=1) / scale, -jnp.inf)
    raise ValueError(method)


def append_units(net: Network, weights: Array, bias: Array):
    return Network(
        net.first,
        jnp.concatenate((net.incoming, weights)),
        jnp.concatenate((net.bias, bias)),
        jnp.pad(net.outgoing, ((0, 0), (0, len(bias)))),
        net.intercept,
    )


@eqx.filter_jit
def grow(model, state, key, probes, method, size=200, count=20):
    pool_key, draw_key = jax.random.split(key)
    pool = eqx.nn.Linear(300, size, key=pool_key)
    if method == "random":
        ids = jax.random.permutation(draw_key, size)[:count]
    else:
        a, b = (gradients(model, pool, x, y) for x, y in probes)
        ids = jax.lax.top_k(scores(a, b, method), count)[1]
    assert pool.bias is not None
    weights, bias = pool.weight[ids], pool.bias[ids]

    # Adam's two moment trees expand identically. Keep both step counters.
    def expand(leaf):
        if isinstance(leaf, Network):
            return append_units(leaf, jnp.zeros_like(weights), jnp.zeros_like(bias))
        return leaf

    state = jax.tree.map(expand, state, is_leaf=lambda x: isinstance(x, Network))
    return append_units(model, weights, bias), state, ids
