"""Weight magnitude rank stability across completed pruning rounds."""

import equinox as eqx
import jax
import numpy as np


def weight_rank_correlation(
    model_a: eqx.Module,
    mask_a: eqx.Module,
    model_b: eqx.Module,
    mask_b: eqx.Module,
) -> dict[str, float | None]:
    """Compare absolute weights active in both rounds, by path and pooled.

    Equinox Conv2d biases have three dimensions, so identify weights by their
    field name. Undefined correlations are represented as JSON null.
    """
    structure = jax.tree.structure(model_a)
    if any(jax.tree.structure(t) != structure for t in (mask_a, model_b, mask_b)):
        raise ValueError("Both models and masks must have matching structures")

    all_mags_a = []
    all_mags_b = []
    per_layer = {}
    for (path, wa), ma, wb, mb in zip(
        jax.tree.leaves_with_path(model_a),
        jax.tree.leaves(mask_a),
        jax.tree.leaves(model_b),
        jax.tree.leaves(mask_b),
        strict=True,
    ):
        if not path or path[-1] != jax.tree_util.GetAttrKey("weight"):
            continue
        common = (np.asarray(ma) == 1) & (np.asarray(mb) == 1)
        mags_a = np.abs(np.asarray(wa)[common])
        mags_b = np.abs(np.asarray(wb)[common])
        all_mags_a.append(mags_a)
        all_mags_b.append(mags_b)
        name = jax.tree_util.keystr(path).lstrip(".")
        per_layer[name] = _spearman(mags_a, mags_b)

    overall = None
    if all_mags_a:
        overall = _spearman(np.concatenate(all_mags_a), np.concatenate(all_mags_b))
    return {"overall": overall, **per_layer}


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Pearson correlation of average ranks, including ties."""
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def _rank(x: np.ndarray) -> np.ndarray:
    """Assign each group of equal values the midpoint of its sorted positions."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    midpoints = counts.cumsum() - (counts + 1) / 2
    return midpoints[inverse]
