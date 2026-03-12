import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from lth_jax.models.mlp import MLP
from lth_jax.pruning.masks import apply_mask, count_nonzero, create_full_mask


def test_full_mask_all_ones():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    for leaf in jax.tree.leaves(mask):
        if hasattr(leaf, "shape"):
            assert jnp.all(leaf == 1.0)


def test_full_mask_preserves_structure():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    model_structure = jax.tree.structure(model)
    mask_structure = jax.tree.structure(mask)
    assert model_structure == mask_structure


def test_apply_mask_identity_with_full_mask():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    masked_model = apply_mask(model, mask)
    for w, mw in zip(jax.tree.leaves(model), jax.tree.leaves(masked_model)):
        if hasattr(w, "shape"):
            assert jnp.array_equal(w, mw)


def test_apply_mask_zeros_out_weights():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    # Zero out the first layer weight mask
    first_weight_mask = jnp.zeros_like(mask.layers[0].weight)
    mask = eqx.tree_at(lambda m: m.layers[0].weight, mask, first_weight_mask)

    masked_model = apply_mask(model, mask)
    assert jnp.all(masked_model.layers[0].weight == 0.0)
    # Bias should be unchanged (mask is still ones)
    assert jnp.array_equal(masked_model.layers[0].bias, model.layers[0].bias)


def test_count_nonzero_full_mask():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    active, total, sparsity = count_nonzero(mask)
    assert active == total
    assert sparsity == 0.0
    assert total == 266_610  # 784*300+300 + 300*100+100 + 100*10+10


def test_count_nonzero_partial_mask():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    # Zero out first layer weights (784*300 = 235,200 params)
    first_weight_mask = jnp.zeros_like(mask.layers[0].weight)
    mask = eqx.tree_at(lambda m: m.layers[0].weight, mask, first_weight_mask)

    active, total, sparsity = count_nonzero(mask)
    assert active == total - 784 * 300
    assert sparsity > 0.0
