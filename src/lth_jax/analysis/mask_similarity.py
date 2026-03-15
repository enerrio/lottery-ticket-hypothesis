"""Mask similarity analysis for early-bird ticket detection.

Computes Jaccard similarity between pruning masks at consecutive rounds
to detect when the winning ticket structure stabilizes.
"""

import equinox as eqx
import jax
import jax.numpy as jnp


def jaccard_similarity(mask_a: jnp.ndarray, mask_b: jnp.ndarray) -> float:
    """Jaccard similarity between two binary arrays.

    J(A, B) = |A ∩ B| / |A ∪ B|
    """
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    intersection = jnp.sum(a & b)
    union = jnp.sum(a | b)
    if union == 0:
        return 1.0
    return float(intersection / union)


def mask_similarity(mask_a: eqx.Module, mask_b: eqx.Module) -> dict[str, float]:
    """Compute Jaccard similarity between two masks, overall and per-layer.

    Returns a dict with 'overall' and per-layer keys like 'layer_0_weight'.
    """
    leaves_a = [l for l in jax.tree.leaves(mask_a) if eqx.is_array(l)]
    leaves_b = [l for l in jax.tree.leaves(mask_b) if eqx.is_array(l)]

    per_layer: dict[str, float] = {}
    all_a = []
    all_b = []

    for i, (la, lb) in enumerate(zip(leaves_a, leaves_b)):
        # Classify as weight or bias by shape
        suffix = "weight" if la.ndim >= 2 else "bias"
        key = f"layer_{i}_{suffix}"
        per_layer[key] = jaccard_similarity(la, lb)
        all_a.append(la.flatten())
        all_b.append(lb.flatten())

    overall = jaccard_similarity(jnp.concatenate(all_a), jnp.concatenate(all_b))

    return {"overall": overall, **per_layer}
