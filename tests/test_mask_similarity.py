import equinox as eqx
import jax
import jax.random as jr

from lth_jax.analysis.mask_similarity import weight_rank_correlation
from lth_jax.models.mlp import MLP
from lth_jax.pruning.masks import create_full_mask


def test_rank_correlation_identical_models():
    """Same model compared to itself should have correlation ~1.0."""
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    result = weight_rank_correlation(model, mask, model, mask)
    assert result["overall"] > 0.99


def test_rank_correlation_different_models():
    """Different random models should have lower correlation."""
    model_a = MLP(key=jr.key(0))
    model_b = MLP(key=jr.key(1))
    mask = create_full_mask(model_a)
    result = weight_rank_correlation(model_a, mask, model_b, mask)
    # Random models should have low correlation (close to 0)
    assert abs(result["overall"]) < 0.5


def test_rank_correlation_returns_per_layer():
    """Should include per-layer weight correlations."""
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    result = weight_rank_correlation(model, mask, model, mask)
    weight_keys = [k for k in result if k != "overall" and "weight" in k]
    assert len(weight_keys) > 0
    for k in weight_keys:
        assert result[k] > 0.99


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
    assert "overall" in result
    assert -1.0 <= result["overall"] <= 1.0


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
    assert result["overall"] > 0.99
