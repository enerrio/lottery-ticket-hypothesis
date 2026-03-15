"""Stratified subsampling for data efficiency experiments."""

import jax.numpy as jnp
import jax.random as jr
import numpy as np


def stratified_subsample(
    images: jnp.ndarray,
    labels: jnp.ndarray,
    fraction: float,
    key: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Subsample training data, preserving class balance.

    For each class, randomly selects `fraction` of examples.
    Returns (subsampled_images, subsampled_labels).
    """
    if fraction >= 1.0:
        return images, labels

    labels_np = np.asarray(labels)
    seed = int(jr.randint(key, (), 0, 2**31 - 1))
    rng = np.random.default_rng(seed)

    indices = []
    for cls in np.unique(labels_np):
        cls_indices = np.where(labels_np == cls)[0]
        n_keep = max(1, int(len(cls_indices) * fraction))
        selected = rng.choice(cls_indices, size=n_keep, replace=False)
        indices.append(selected)

    indices = np.sort(np.concatenate(indices))
    return images[indices], labels[indices]
