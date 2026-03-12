from typing import TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp

M = TypeVar("M", bound=eqx.Module)


def create_full_mask(model: M) -> M:
    """Create an all-ones mask with the same structure as the model.

    Array leaves get ones, non-array leaves (e.g. relu) are left as-is.
    """
    return jax.tree.map(
        lambda leaf: jnp.ones_like(leaf) if eqx.is_array(leaf) else leaf,
        model,
    )


def apply_mask(model: M, mask: eqx.Module) -> M:
    """Element-wise multiply model weights by mask."""
    return jax.tree.map(
        lambda w, m: w * m if eqx.is_array(w) else w,
        model,
        mask,
    )


def count_nonzero(mask: eqx.Module) -> tuple[int, int, float]:
    """Count active parameters and compute sparsity.

    Returns (active, total, sparsity_pct) where sparsity_pct is the
    fraction of parameters that are zeroed out.
    """
    arrays = [leaf for leaf in jax.tree.leaves(mask) if eqx.is_array(leaf)]
    total = sum(int(a.size) for a in arrays)
    active = sum(int(jnp.count_nonzero(a)) for a in arrays)
    sparsity = 1.0 - active / total if total > 0 else 0.0
    return active, total, sparsity
