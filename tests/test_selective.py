import jax
import jax.numpy as jnp
import numpy as np
import optax

from lth_jax.analysis.generator import select, tensors
from lth_jax.models.mlp import MLP
from lth_jax.training.loops import train_step
from lth_jax.training.optim import init_opt_state
from lth_jax.training.selective import agreement_gate, gated_update, selective_step


def test_norm_and_zero():
    u = jnp.array([3.0, 4.0])
    gate = jnp.array([1.0, 0.0])
    np.testing.assert_allclose(gated_update(u, gate, True), [5, 0])
    np.testing.assert_allclose(gated_update(u, gate, False), [3, 0])
    np.testing.assert_array_equal(gated_update(u, gate * 0, True), [0, 0])


def test_dense_moments_and_frozen_coordinates():
    model = MLP(jax.random.key(1))
    mask = select(model, np.arange(266610))
    batch = (jnp.ones((2, 784)), jnp.array([0, 1]))
    gate = agreement_gate(model, mask, batch, batch)
    opt = optax.adam(0.001)
    state = init_opt_state(opt, model)
    dense, expected, *_ = train_step(model, opt, state, *batch)
    result, actual, *_ = selective_step(model, opt, state, *batch, gate, True)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-7)
    for w, d, r, g, m in zip(
        *map(tensors, (model, dense, result, gate, mask)), strict=True
    ):
        np.testing.assert_array_equal(g > 0, m)
        np.testing.assert_array_equal(w[m == 0], r[m == 0])
        np.testing.assert_allclose(
            jnp.linalg.norm(r - w), jnp.linalg.norm(d - w), rtol=1e-5
        )
