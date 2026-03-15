"""Mask stability analysis for early-bird ticket detection.

Tracks whether weight magnitude rankings stabilize across iterative pruning
rounds. High rank correlation between rounds means the same weights keep
ending up as least important — the winning ticket structure is determined early.
"""

import equinox as eqx
import jax
import numpy as np


def _extract_active_magnitudes(
    model: eqx.Module, mask: eqx.Module
) -> tuple[np.ndarray, np.ndarray]:
    """Extract absolute weight magnitudes for active (mask=1) weights.

    Returns (magnitudes, global_indices) as numpy arrays.
    """
    model_leaves = [l for l in jax.tree.leaves(model) if eqx.is_array(l)]
    mask_leaves = [l for l in jax.tree.leaves(mask) if eqx.is_array(l)]

    magnitudes = []
    indices = []
    offset = 0

    for w, m in zip(model_leaves, mask_leaves):
        w_flat = np.asarray(w.flatten())
        m_flat = np.asarray(m.flatten())
        active = m_flat == 1
        magnitudes.append(np.abs(w_flat[active]))
        indices.append(np.where(active)[0] + offset)
        offset += len(w_flat)

    return np.concatenate(magnitudes), np.concatenate(indices)


def weight_rank_correlation(
    model_a: eqx.Module,
    mask_a: eqx.Module,
    model_b: eqx.Module,
    mask_b: eqx.Module,
) -> dict[str, float]:
    """Spearman rank correlation of weight magnitudes between two rounds.

    Computes correlation only over weights that are active in BOTH masks
    (the common surviving set). High correlation means the relative importance
    ordering is stable — the winning ticket structure is consistent.

    Also computes per-layer correlations for weight arrays (ndim >= 2).
    """
    model_leaves_a = [l for l in jax.tree.leaves(model_a) if eqx.is_array(l)]
    mask_leaves_a = [l for l in jax.tree.leaves(mask_a) if eqx.is_array(l)]
    model_leaves_b = [l for l in jax.tree.leaves(model_b) if eqx.is_array(l)]
    mask_leaves_b = [l for l in jax.tree.leaves(mask_b) if eqx.is_array(l)]

    all_mags_a = []
    all_mags_b = []
    per_layer: dict[str, float] = {}

    for i, (wa, ma, wb, mb) in enumerate(
        zip(model_leaves_a, mask_leaves_a, model_leaves_b, mask_leaves_b)
    ):
        wa_flat = np.asarray(wa.flatten())
        ma_flat = np.asarray(ma.flatten())
        wb_flat = np.asarray(wb.flatten())
        mb_flat = np.asarray(mb.flatten())

        # Weights active in both rounds
        common = (ma_flat == 1) & (mb_flat == 1)
        if np.sum(common) < 2:
            continue

        mags_a = np.abs(wa_flat[common])
        mags_b = np.abs(wb_flat[common])
        all_mags_a.append(mags_a)
        all_mags_b.append(mags_b)

        # Per-layer (weights only)
        if wa.ndim >= 2:
            suffix = "weight"
            key = f"layer_{i}_{suffix}"
            per_layer[key] = _spearman(mags_a, mags_b)

    if not all_mags_a:
        return {"overall": 0.0}

    overall = _spearman(np.concatenate(all_mags_a), np.concatenate(all_mags_b))
    return {"overall": overall, **per_layer}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation between two arrays."""
    if len(a) < 2:
        return 0.0
    rank_a = _rank(a)
    rank_b = _rank(b)
    d = rank_a - rank_b
    n = len(a)
    return float(1 - 6 * np.sum(d**2) / (n * (n**2 - 1)))


def _rank(x: np.ndarray) -> np.ndarray:
    """Rank values (average rank for ties)."""
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    return ranks
