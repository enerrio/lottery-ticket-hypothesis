import gzip
import struct
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np


def _open_maybe_gzip(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def _load_images(path: str | Path) -> np.ndarray:
    with _open_maybe_gzip(path) as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number for image file: {magic}")
        data = f.read()
    images = np.frombuffer(data, dtype=np.uint8)
    images = images.reshape(num_images, rows * cols)
    return images


def _load_labels(path: str | Path) -> np.ndarray:
    with _open_maybe_gzip(path) as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid magic number for label file: {magic}")
        data = f.read()
    labels = np.frombuffer(data, dtype=np.uint8)
    return labels


def load_mnist(data_dir: str | Path) -> dict[str, jnp.ndarray]:
    """Load MNIST, returning flat float32 images in [0, 1] and int32 labels."""
    data_dir = Path(data_dir)

    def find_file(base: str) -> Path:
        raw = data_dir / base
        gz = data_dir / f"{base}.gz"
        if raw.exists():
            return raw
        if gz.exists():
            return gz
        raise FileNotFoundError(f"Could not find {raw} or {gz}")

    x_train = _load_images(find_file("train-images-idx3-ubyte"))
    y_train = _load_labels(find_file("train-labels-idx1-ubyte"))
    x_test = _load_images(find_file("t10k-images-idx3-ubyte"))
    y_test = _load_labels(find_file("t10k-labels-idx1-ubyte"))

    return {
        "x_train": jnp.array(x_train, dtype=jnp.float32) / 255.0,
        "y_train": jnp.array(y_train, dtype=jnp.int32),
        "x_test": jnp.array(x_test, dtype=jnp.float32) / 255.0,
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
                    break  # drop incomplete last batch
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
                    break  # drop incomplete last batch
                yield (
                    jnp.array(images_shuffled[start:end]),
                    jnp.array(labels_shuffled[start:end]),
                )
