from typing import TypeVar

import equinox as eqx

from lth_jax.pruning.masks import apply_mask

M = TypeVar("M", bound=eqx.Module)


def rewind(
    model: eqx.Module,
    initial_params: M,
    mask: eqx.Module,
) -> M:
    """Replace model weights with mask * initial_params (θ_0)."""
    return apply_mask(initial_params, mask)
