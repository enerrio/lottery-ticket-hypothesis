import jax
import jax.numpy as jnp
import jax.random as jr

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
