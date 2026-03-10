import jax
import jax.numpy as jnp

from lth_jax.data.mnist import batches, load_mnist

DATA_DIR = "data/raw/mnist"


def test_load_mnist_shapes_and_dtypes():
    data = load_mnist(DATA_DIR)
    assert data["x_train"].shape == (60000, 784)
    assert data["x_test"].shape == (10000, 784)
    assert data["y_train"].shape == (60000,)
    assert data["y_test"].shape == (10000,)
    assert data["x_train"].dtype == jnp.float32
    assert data["y_train"].dtype == jnp.int32


def test_load_mnist_value_range():
    data = load_mnist(DATA_DIR)
    assert float(data["x_train"].min()) >= 0.0
    assert float(data["x_train"].max()) <= 1.0


def test_batches_yields_correct_shapes():
    data = load_mnist(DATA_DIR)
    key = jax.random.key(0)
    gen = batches(data["x_train"], data["y_train"], batch_size=128, key=key)
    x, y = next(gen)
    assert x.shape == (128, 784)
    assert y.shape == (128,)
    assert x.dtype == jnp.float32
    assert y.dtype == jnp.int32


def test_batches_shuffles_between_epochs():
    """Two epochs should produce different orderings."""
    data = load_mnist(DATA_DIR)
    key = jax.random.key(42)
    gen = batches(data["x_train"], data["y_train"], batch_size=60000, key=key)
    _, y1 = next(gen)  # full epoch 1 (single batch = all data)
    _, y2 = next(gen)  # full epoch 2
    assert not jnp.array_equal(y1, y2)
