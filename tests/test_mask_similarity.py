import equinox as eqx
import jax
import jax.random as jr
import numpy as np
import pytest

from lth_jax.analysis.mask_similarity import _spearman, weight_rank_correlation
from lth_jax.models.mlp import MLP
from lth_jax.pruning.masks import create_full_mask


def test_rank_correlation_identical_models():
    """Same model compared to itself should have correlation ~1.0."""
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    result = weight_rank_correlation(model, mask, model, mask)
    assert result["overall"] == pytest.approx(1.0)


def test_rank_correlation_different_models():
    """Different random models should have lower correlation."""
    model_a = MLP(key=jr.key(0))
    model_b = MLP(key=jr.key(1))
    mask = create_full_mask(model_a)
    result = weight_rank_correlation(model_a, mask, model_b, mask)
    # Random models should have low correlation (close to 0)
    overall = result["overall"]
    assert overall is not None and abs(overall) < 0.5


def test_rank_correlation_returns_per_layer():
    """Should include per-layer weight correlations."""
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    result = weight_rank_correlation(model, mask, model, mask)
    weight_keys = [k for k in result if k != "overall" and "weight" in k]
    assert len(weight_keys) > 0
    for k in weight_keys:
        assert result[k] == pytest.approx(1.0)


def test_rank_correlation_with_partial_mask():
    """Correlation should work with partially masked models."""
    model_a = MLP(key=jr.key(0))
    model_b = MLP(key=jr.key(1))
    mask = create_full_mask(model_a)
    # Zero out half of first layer in mask
    w = mask.layers[0].weight
    zeroed = w.at[: w.shape[0] // 2, :].set(0.0)
    mask = eqx.tree_at(lambda m: m.layers[0].weight, mask, zeroed)

    result = weight_rank_correlation(model_a, mask, model_b, mask)
    overall = result["overall"]
    assert overall is not None and -1.0 <= overall <= 1.0


def test_rank_correlation_scaled_model():
    """Scaling all weights uniformly should preserve rank correlation."""
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)

    # Scale all weights by 2x — rankings should be identical
    scaled = jax.tree.map(
        lambda w: w * 2 if eqx.is_array(w) else w,
        model,
    )
    result = weight_rank_correlation(model, mask, scaled, mask)
    assert result["overall"] == pytest.approx(1.0)


def test_conv_bias_excluded_from_layer_and_pooled_ranks():
    layer = eqx.nn.Conv2d(1, 4, kernel_size=1, key=jr.key(7))
    mask = create_full_mask(layer)
    changed = eqx.tree_at(lambda m: m.bias, layer, jax.numpy.ones((4, 1, 1)))
    result = weight_rank_correlation(layer, mask, changed, mask)
    assert result == pytest.approx({"weight": 1.0, "overall": 1.0})


def test_spearman_uses_average_ranks_for_ties():
    a = np.array([1, 1, 2])
    b = np.array([1, 2, 3])
    assert _spearman(a, b) == pytest.approx(np.sqrt(3) / 2)
    assert _spearman(a, np.array([2, 1, 3])) == pytest.approx(_spearman(a, b))


def test_undefined_correlations_are_null():
    assert _spearman(np.ones(3), np.arange(3)) is None
    layer = eqx.nn.Linear(2, 1, key=jr.key(4))
    mask = create_full_mask(layer)
    sparse = eqx.tree_at(lambda m: m.weight, mask, jax.numpy.array([[1, 0]]))
    assert weight_rank_correlation(layer, mask, layer, sparse) == {
        "overall": None,
        "weight": None,
    }
