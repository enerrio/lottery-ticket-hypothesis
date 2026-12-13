import jax
import jax.numpy as jnp
import numpy as np
import optax

from lth_jax.analysis.transfer import candidate, probe, stability, unit_mask
from lth_jax.models.mlp import MLP
from lth_jax.training.loops import evaluate, train_step
from lth_jax.training.optim import init_opt_state


def test_common_start_and_mask():
    dense = MLP(jax.random.key(1))
    ids = jnp.array([1, 6, 25, 99])
    a, b = candidate(dense, ids), candidate(dense, ids - 1)
    x = jnp.ones(784)
    np.testing.assert_array_equal(a(x), b(x))
    mask = unit_mask(dense, ids)
    for m in (
        mask.layers[2].weight[:, 0],
        mask.layers[2].bias,
        mask.layers[4].weight[0],
    ):
        np.testing.assert_array_equal(np.flatnonzero(m), ids)


def test_probe_independent_steps():
    model = candidate(MLP(jax.random.key(2)), jnp.arange(20))
    a, b = [
        (jax.random.normal(jax.random.key(i), (8, 784)), jnp.arange(8)) for i in (3, 4)
    ]
    opt = optax.adam(0.0024)
    gain, left, right = probe(model, opt, a, b)
    expected = []
    for train, held, head in [(a, b, left), (b, a, right)]:
        after, *_ = train_step(model, opt, init_opt_state(opt, model), *train)
        np.testing.assert_allclose(after.outgoing, head, atol=1e-7)
        expected.append(evaluate(model, *held)["loss"] - evaluate(after, *held)["loss"])
    np.testing.assert_allclose(gain, np.mean(expected), atol=1e-6)
    assert stability(jnp.array([4, 3, 1, 2]), jnp.array([1, 3, 4, 2])) == jnp.float32(
        1 / 3
    )
