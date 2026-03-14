import jax
import jax.numpy as jnp
import jax.random as jr

from lth_jax.models.convnet import ConvNet
from lth_jax.models.mlp import MLP


def test_mlp_output_shape_single():
    model = MLP(key=jr.key(0))
    x = jnp.ones(784)
    out = model(x)
    assert out.shape == (10,)


def test_mlp_output_shape_batched():
    model = MLP(key=jr.key(0))
    x = jnp.ones((32, 784))
    out = jax.vmap(model)(x)
    assert out.shape == (32, 10)


def test_mlp_output_dtype():
    model = MLP(key=jr.key(0))
    x = jnp.ones(784)
    out = model(x)
    assert out.dtype == jnp.float32


def test_mlp_different_seeds_give_different_params():
    m1 = MLP(key=jr.key(0))
    m2 = MLP(key=jr.key(1))
    w1 = m1.layers[0].weight
    w2 = m2.layers[0].weight
    assert not jnp.array_equal(w1, w2)


def test_mlp_layer_shapes():
    model = MLP(key=jr.key(0))
    linear_layers = [l for l in model.layers if hasattr(l, "weight")]
    assert len(linear_layers) == 3
    assert linear_layers[0].weight.shape == (300, 784)
    assert linear_layers[1].weight.shape == (100, 300)
    assert linear_layers[2].weight.shape == (10, 100)


# --- ConvNet tests ---


def test_convnet_conv2_output_shape():
    model = ConvNet(variant="conv2", key=jr.key(0))
    x = jnp.ones((3, 32, 32))
    out = model(x)
    assert out.shape == (10,)


def test_convnet_conv4_output_shape():
    model = ConvNet(variant="conv4", key=jr.key(0))
    x = jnp.ones((3, 32, 32))
    out = model(x)
    assert out.shape == (10,)


def test_convnet_conv6_output_shape():
    model = ConvNet(variant="conv6", key=jr.key(0))
    x = jnp.ones((3, 32, 32))
    out = model(x)
    assert out.shape == (10,)


def test_convnet_batched():
    model = ConvNet(variant="conv2", key=jr.key(0))
    x = jnp.ones((16, 3, 32, 32))
    out = jax.vmap(model)(x)
    assert out.shape == (16, 10)


def test_convnet_invalid_variant():
    try:
        ConvNet(variant="conv3", key=jr.key(0))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
