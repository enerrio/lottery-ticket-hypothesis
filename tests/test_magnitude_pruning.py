import jax.numpy as jnp
import jax.random as jr

from lth_jax.models.mlp import MLP
from lth_jax.pruning.magnitude import magnitude_prune
from lth_jax.pruning.masks import count_nonzero, create_full_mask


def test_prune_reduces_active_params():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    _, total_before, _ = count_nonzero(mask)

    pruned_mask = magnitude_prune(model, mask, prune_fraction=0.2)
    active_after, _, sparsity = count_nonzero(pruned_mask)

    assert active_after < total_before
    assert sparsity > 0.0


def test_prune_50_percent():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)

    pruned_mask = magnitude_prune(model, mask, prune_fraction=0.5)
    active, total, sparsity = count_nonzero(pruned_mask)

    # Should be roughly 50% sparse (last layer pruned at 25%, so not exact)
    assert 0.3 < sparsity < 0.7


def test_smallest_weights_are_pruned():
    """Verify that the smallest magnitude weights are the ones zeroed out."""
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)

    pruned_mask = magnitude_prune(model, mask, prune_fraction=0.2)

    # For the first linear layer: all pruned positions should have
    # smaller |weight| than all surviving positions
    w = model.layers[0].weight
    m = pruned_mask.layers[0].weight
    pruned_vals = jnp.abs(w[m == 0])
    surviving_vals = jnp.abs(w[m == 1])

    if pruned_vals.size > 0 and surviving_vals.size > 0:
        assert float(jnp.max(pruned_vals)) <= float(jnp.min(surviving_vals))


def test_last_layer_pruned_less():
    """The last Linear layer should be pruned at half the rate."""
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)

    pruned_mask = magnitude_prune(model, mask, prune_fraction=0.4)

    # First layer sparsity
    m0 = pruned_mask.layers[0].weight
    sparsity_first = 1.0 - float(jnp.count_nonzero(m0)) / m0.size

    # Last layer sparsity (layers[4] is the third Linear)
    m_last = pruned_mask.layers[4].weight
    sparsity_last = 1.0 - float(jnp.count_nonzero(m_last)) / m_last.size

    assert sparsity_last < sparsity_first


def test_prune_zero_fraction_is_noop():
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)

    pruned_mask = magnitude_prune(model, mask, prune_fraction=0.0)
    active, total, sparsity = count_nonzero(pruned_mask)

    assert active == total
    assert sparsity == 0.0


def test_prune_respects_existing_mask():
    """Pruning should only operate on currently active (mask=1) entries."""
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)

    # First round: prune 20%
    mask1 = magnitude_prune(model, mask, prune_fraction=0.2)
    active1, _, _ = count_nonzero(mask1)

    # Second round: prune 20% of remaining
    mask2 = magnitude_prune(model, mask1, prune_fraction=0.2)
    active2, _, _ = count_nonzero(mask2)

    assert active2 < active1
