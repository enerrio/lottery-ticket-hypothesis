import equinox as eqx

from lth_jax.pruning.masks import apply_mask


def rewind(
    model: eqx.Module,
    initial_params: eqx.Module,
    mask: eqx.Module,
) -> eqx.Module:
    """Replace model weights with mask * initial_params (θ_0)."""
    return apply_mask(initial_params, mask)
