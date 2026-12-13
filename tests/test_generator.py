import jax
import jax.numpy as jnp
import numpy as np

from lth_jax.analysis.generator import features, select, tensors
from lth_jax.models.mlp import MLP
from lth_jax.pruning.magnitude import magnitude_prune
from lth_jax.pruning.masks import create_full_mask


def test_feature_order_and_density():
    model = MLP(jax.random.key(99))
    x = features(model, jnp.ones((4, 3, 784)), jnp.zeros((4, 3), dtype=int))
    assert x.shape == (266610, 10)
    assert np.isfinite(x).all()
    mask = select(model, np.asarray(x[:, 1]))
    expected = magnitude_prune(model, create_full_mask(model), 0.8)
    for a, b in zip(tensors(mask), tensors(expected), strict=True):
        np.testing.assert_array_equal(a, b)
    tied = select(model, np.zeros(len(x)))
    assert [int(a.sum()) for a in tensors(tied)] == [47040, 60, 6000, 20, 600, 6]
