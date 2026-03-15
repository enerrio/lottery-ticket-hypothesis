import jax.numpy as jnp
import jax.random as jr
import numpy as np

from lth_jax.data.subsample import stratified_subsample


def test_subsample_reduces_size():
    images = jnp.ones((100, 784))
    labels = jnp.array([i % 10 for i in range(100)], dtype=jnp.int32)
    x_sub, y_sub = stratified_subsample(images, labels, 0.5, jr.key(0))
    assert x_sub.shape[0] == 50
    assert y_sub.shape[0] == 50


def test_subsample_preserves_class_balance():
    # 10 classes, 20 per class
    labels = jnp.array([i // 20 for i in range(200)], dtype=jnp.int32)
    images = jnp.ones((200, 784))
    _, y_sub = stratified_subsample(images, labels, 0.5, jr.key(0))

    # Each class should have ~10 examples
    counts = np.bincount(np.asarray(y_sub))
    assert len(counts) == 10
    for c in counts:
        assert c == 10


def test_subsample_fraction_1_is_identity():
    images = jnp.ones((100, 784))
    labels = jnp.arange(100, dtype=jnp.int32)
    x_sub, y_sub = stratified_subsample(images, labels, 1.0, jr.key(0))
    assert x_sub.shape[0] == 100
    assert jnp.array_equal(y_sub, labels)


def test_subsample_different_keys_give_different_samples():
    labels = jnp.array([i % 10 for i in range(100)], dtype=jnp.int32)
    images = jnp.arange(100)[:, None].astype(jnp.float32)
    _, y1 = stratified_subsample(images, labels, 0.5, jr.key(0))
    _, y2 = stratified_subsample(images, labels, 0.5, jr.key(1))
    # Very unlikely to be identical with different keys
    assert not jnp.array_equal(y1, y2)


def test_subsample_keeps_at_least_one_per_class():
    # 10 classes, 2 per class — 10% subsample should keep 1 each
    labels = jnp.array([i // 2 for i in range(20)], dtype=jnp.int32)
    images = jnp.ones((20, 784))
    _, y_sub = stratified_subsample(images, labels, 0.1, jr.key(0))
    assert len(np.unique(np.asarray(y_sub))) == 10
