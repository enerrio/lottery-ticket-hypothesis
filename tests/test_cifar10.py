import jax
import jax.numpy as jnp

from lth_jax.data.cifar10 import batches, load_cifar10

DATA_DIR = "data/raw/cifar-10-batches-py"


def test_load_cifar10_shapes_and_dtypes():
    data = load_cifar10(DATA_DIR)
    assert data["x_train"].shape == (50000, 3, 32, 32)
    assert data["x_test"].shape == (10000, 3, 32, 32)
    assert data["y_train"].shape == (50000,)
    assert data["y_test"].shape == (10000,)
    assert data["x_train"].dtype == jnp.float32
    assert data["y_train"].dtype == jnp.int32


def test_load_cifar10_value_range():
    data = load_cifar10(DATA_DIR)
    assert float(data["x_train"].min()) >= 0.0
    assert float(data["x_train"].max()) <= 1.0


def test_batches_yields_correct_shapes():
    data = load_cifar10(DATA_DIR)
    key = jax.random.key(0)
    gen = batches(data["x_train"], data["y_train"], batch_size=128, key=key)
    x, y = next(gen)
    assert x.shape == (128, 3, 32, 32)
    assert y.shape == (128,)
    assert x.dtype == jnp.float32
    assert y.dtype == jnp.int32


def test_batches_shuffles_between_epochs():
    data = load_cifar10(DATA_DIR)
    key = jax.random.key(42)
    # Use full dataset as one batch so each next() call = one epoch
    gen = batches(data["x_train"], data["y_train"], batch_size=50000, key=key)
    _, y1 = next(gen)
    _, y2 = next(gen)
    assert not jnp.array_equal(y1, y2)
