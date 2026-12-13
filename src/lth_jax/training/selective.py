"""Fixed dense-forward Adam gates for EXP-004."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array

from lth_jax.models.mlp import MLP
from lth_jax.training.losses import loss_fn


def gated_update(update: Array, gate: Array, match: bool) -> Array:
    selected = update * gate
    if not match:
        return selected
    energy = jnp.sum(selected**2)
    return selected * jnp.sqrt(jnp.sum(update**2) / jnp.where(energy > 0, energy, 1))


@eqx.filter_jit
def agreement_gate(model: MLP, mask: MLP, first, second) -> MLP:
    """Double the relative weight of same-sign nonzero coordinates."""
    a = loss_fn(model, *first)[1]
    b = loss_fn(model, *second)[1]
    weighted = jax.tree.map(
        lambda m, x, y: m * (1.0 + (x * y > 0)), eqx.filter(mask, eqx.is_array), a, b
    )
    return eqx.combine(weighted, mask)


@eqx.filter_jit
def selective_step(
    model: MLP,
    optimizer: optax.GradientTransformation,
    state: optax.OptState,
    x: Array,
    y: Array,
    gate: MLP,
    match: bool,
):
    loss, grads = loss_fn(model, x, y)
    updates, state = optimizer.update(grads, state, eqx.filter(model, eqx.is_array))
    updates = jax.tree.map(
        lambda u, g: gated_update(u, g, match), updates, eqx.filter(gate, eqx.is_array)
    )
    return (
        eqx.apply_updates(model, updates),
        state,
        loss,
        optax.tree_utils.tree_norm(grads),
    )
