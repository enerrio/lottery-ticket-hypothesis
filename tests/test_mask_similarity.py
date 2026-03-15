import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

from lth_jax.analysis.mask_similarity import jaccard_similarity, mask_similarity
from lth_jax.models.mlp import MLP
from lth_jax.pruning.masks import create_full_mask


def test_jaccard_identical():
    a = jnp.ones(10)
    assert jaccard_similarity(a, a) == 1.0


def test_jaccard_disjoint():
    a = jnp.array([1, 1, 0, 0])
    b = jnp.array([0, 0, 1, 1])
    assert jaccard_similarity(a, b) == 0.0


def test_jaccard_partial_overlap():
    a = jnp.array([1, 1, 1, 0])
    b = jnp.array([1, 1, 0, 1])
    # intersection=2, union=4
    assert jaccard_similarity(a, b) == 0.5


def test_jaccard_empty():
    a = jnp.zeros(5)
    assert jaccard_similarity(a, a) == 1.0


def test_mask_similarity_identical_masks():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    result = mask_similarity(mask, mask)
    assert result["overall"] == 1.0
    for k, v in result.items():
        assert v == 1.0


def test_mask_similarity_partial_change():
    model = MLP(key=jr.key(0))
    mask_a = create_full_mask(model)
    mask_b = create_full_mask(model)
    # Zero out half of first layer weight in mask_b
    w = mask_b.layers[0].weight
    zeroed = w.at[: w.shape[0] // 2, :].set(0.0)
    mask_b = eqx.tree_at(lambda m: m.layers[0].weight, mask_b, zeroed)

    result = mask_similarity(mask_a, mask_b)
    assert 0.0 < result["overall"] < 1.0
