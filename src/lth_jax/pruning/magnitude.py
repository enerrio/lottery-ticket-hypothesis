import equinox as eqx
import jax.numpy as jnp

from lth_jax.models.mlp import MLP


def magnitude_prune(
    model: MLP,
    mask: MLP,
    prune_fraction: float,
) -> MLP:
    """Prune weights by magnitude, per-layer.

    For each Linear layer, takes the currently active weights (where mask=1),
    sorts by absolute value, and zeros out the bottom `prune_fraction`.
    The last Linear layer is pruned at half the rate to preserve the classifier.

    Returns the updated mask.
    """
    linear_indices = [
        i for i, layer in enumerate(model.layers) if isinstance(layer, eqx.nn.Linear)
    ]
    last_linear_idx = linear_indices[-1]

    new_layers = list(mask.layers)

    for idx in linear_indices:
        frac = prune_fraction / 2 if idx == last_linear_idx else prune_fraction
        layer_mask = mask.layers[idx]
        layer_weights = model.layers[idx].weight

        # Prune weights
        new_weight_mask = _prune_array(layer_weights, layer_mask.weight, frac)
        # Prune biases
        new_bias_mask = _prune_array(model.layers[idx].bias, layer_mask.bias, frac)

        new_layers[idx] = eqx.tree_at(
            lambda l: (l.weight, l.bias),
            layer_mask,
            (new_weight_mask, new_bias_mask),
        )

    return eqx.tree_at(lambda m: m.layers, mask, new_layers)


def _prune_array(weights: jnp.ndarray, mask: jnp.ndarray, frac: float) -> jnp.ndarray:
    """Zero out the bottom `frac` of currently-active entries by absolute value."""
    active = mask == 1
    active_vals = jnp.where(active, jnp.abs(weights), jnp.inf)
    threshold = jnp.percentile(active_vals[active], frac * 100)
    new_mask = jnp.where(active_vals < threshold, 0.0, mask)
    return new_mask
