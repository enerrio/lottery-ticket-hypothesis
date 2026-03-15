import pickle
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=np.exceptions.VisibleDeprecationWarning,
                message="dtype",
            )
            batch = pickle.load(f, encoding="bytes")
    images = batch[b"data"]  # (10000, 3072) uint8
    labels = np.array(batch[b"labels"], dtype=np.uint8)
    return images, labels


def load_cifar10(data_dir: str | Path) -> dict[str, jnp.ndarray]:
    """Load CIFAR-10 from the extracted `cifar-10-batches-py` directory.

    Expects the standard directory layout from
    `cifar-10-python.tar.gz` after extraction:
        data_dir/
            data_batch_1
            data_batch_2
            ...
            data_batch_5
            test_batch

    Returns spatial float32 images in [0, 1] (shape (N, 3, 32, 32)) and int32 labels.
    """
    data_dir = Path(data_dir)

    train_images = []
    train_labels = []
    for i in range(1, 6):
        imgs, lbls = _load_batch(data_dir / f"data_batch_{i}")
        train_images.append(imgs)
        train_labels.append(lbls)

    x_train = np.concatenate(train_images)
    y_train = np.concatenate(train_labels)

    x_test, y_test = _load_batch(data_dir / "test_batch")

    return {
        "x_train": jnp.array(x_train.reshape(-1, 3, 32, 32), dtype=jnp.float32) / 255.0,
        "y_train": jnp.array(y_train, dtype=jnp.int32),
        "x_test": jnp.array(x_test.reshape(-1, 3, 32, 32), dtype=jnp.float32) / 255.0,
        "y_test": jnp.array(y_test, dtype=jnp.int32),
    }


def batches(
    images: jnp.ndarray,
    labels: jnp.ndarray,
    batch_size: int,
    key: jax.Array,
):
    """Yield (image_batch, label_batch) forever, reshuffling each epoch.

    Backend-aware: on CPU, shuffles in numpy and converts per-batch to avoid
    large JAX allocations. On GPU, keeps data on-device and shuffles via
    index gather to avoid per-batch CPU→GPU transfers.
    """
    n = images.shape[0]
    use_gpu = jax.default_backend() != "cpu"
    seed = int(jr.randint(key, (), 0, 2**31 - 1))
    rng = np.random.default_rng(seed)

    if use_gpu:
        images = jnp.asarray(images)
        labels = jnp.asarray(labels)
        while True:
            perm = jnp.array(rng.permutation(n))
            images_shuffled = images[perm]
            labels_shuffled = labels[perm]
            for start in range(0, n, batch_size):
                end = start + batch_size
                if end > n:
                    break
                yield images_shuffled[start:end], labels_shuffled[start:end]
    else:
        images_np = np.asarray(images)
        labels_np = np.asarray(labels)
        while True:
            perm = rng.permutation(n)
            images_shuffled = images_np[perm]
            labels_shuffled = labels_np[perm]
            for start in range(0, n, batch_size):
                end = start + batch_size
                if end > n:
                    break
                yield (
                    jnp.array(images_shuffled[start:end]),
                    jnp.array(labels_shuffled[start:end]),
                )
