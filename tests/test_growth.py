import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from lth_jax.analysis.growth import Network, gradients, grow, scores
from lth_jax.models.mlp import MLP
from lth_jax.training.loops import train_step
from lth_jax.training.losses import batch_logits
from lth_jax.training.optim import init_opt_state


def test_gradient_and_ranking():
    model = Network.prefix(MLP(jax.random.key(1)), 80)
    pool = eqx.nn.Linear(300, 5, key=jax.random.key(2))
    x = jax.random.normal(jax.random.key(3), (8, 784))
    y = jnp.arange(8)
    h = jax.nn.relu(jax.vmap(model.first)(x))

    def loss(w):
        logits = batch_logits(model, x) + jax.nn.relu(jax.vmap(pool)(h)) @ w
        return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    np.testing.assert_allclose(
        gradients(model, pool, x, y), jax.grad(loss)(jnp.zeros((5, 10))), atol=1e-6
    )
    a = jnp.array([[1.0, 0], [10, 0], [0, 0]])
    b = jnp.array([[2.0, 0], [-10, 0], [1, 0]])
    np.testing.assert_allclose(scores(a, b, "agreement"), [1, -1, -np.inf])
    np.testing.assert_allclose(scores(a, b, "magnitude"), [1.5, 10, 0.5])


@pytest.mark.parametrize("method", ["agreement", "magnitude", "random"])
def test_growth(method):
    dense = MLP(jax.random.key(1))
    model = Network.prefix(dense, 80)
    opt = optax.adam(optax.piecewise_constant_schedule(0.0024, {512: 0.5}))
    x = jax.random.normal(jax.random.key(2), (16, 784))
    y = jnp.arange(16) % 10
    np.testing.assert_allclose(
        batch_logits(Network.prefix(dense, 100), x), batch_logits(dense, x)
    )
    model, state, _, _ = train_step(model, opt, init_opt_state(opt, model), x, y)
    wide, new, ids = grow(
        model, state, jax.random.key(3), [(x[:8], y[:8]), (x[8:], y[8:])], method
    )
    assert len(np.unique(ids)) == 20
    np.testing.assert_allclose(batch_logits(wide, x), batch_logits(model, x), atol=1e-6)
    np.testing.assert_array_equal(wide.outgoing[:, 80:], 0)
    for before, after in zip(jax.tree.leaves(state), jax.tree.leaves(new), strict=True):
        if not before.ndim:
            np.testing.assert_array_equal(before, after)
            continue
        np.testing.assert_array_equal(
            after,
            jnp.pad(
                before,
                [(0, b - a) for a, b in zip(before.shape, after.shape, strict=True)],
            ),
        )
    updated, _, _, _ = train_step(wide, opt, new, x, y)
    assert jnp.any(updated.outgoing[:, 80:] != 0)
