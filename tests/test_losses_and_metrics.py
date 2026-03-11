import jax
import jax.numpy as jnp
import jax.random as jr

from lth_jax.models.mlp import MLP
from lth_jax.training.losses import loss_fn
from lth_jax.training.metrics import accuracy


class TestLossFn:
    def test_loss_is_positive(self):
        model = MLP(key=jr.key(0))
        x = jnp.ones((4, 784))
        y = jnp.array([0, 1, 2, 3])
        loss, _grads = loss_fn(model, x, y)
        assert float(loss) > 0.0

    def test_loss_is_scalar(self):
        model = MLP(key=jr.key(0))
        x = jnp.ones((4, 784))
        y = jnp.zeros(4, dtype=jnp.int32)
        loss, _grads = loss_fn(model, x, y)
        assert loss.shape == ()

    def test_returns_grads_for_all_linear_layers(self):
        model = MLP(key=jr.key(0))
        x = jnp.ones((4, 784))
        y = jnp.zeros(4, dtype=jnp.int32)
        _loss, grads = loss_fn(model, x, y)
        # filter_value_and_grad puts None for non-array leaves (relu)
        # but all Linear layer weights/biases should have array grads
        for i, layer in enumerate(grads.layers):
            if hasattr(layer, "weight"):
                assert isinstance(layer.weight, jax.Array), (
                    f"layer {i} weight grad missing"
                )
                assert isinstance(layer.bias, jax.Array), f"layer {i} bias grad missing"
            else:
                assert layer is None

    def test_grads_are_nonzero(self):
        model = MLP(key=jr.key(0))
        x = jr.normal(jr.key(1), (8, 784))
        y = jnp.array([0, 1, 2, 3, 4, 5, 6, 7])
        _loss, grads = loss_fn(model, x, y)
        grad_leaves = jax.tree.leaves(grads)
        total_grad_norm = sum(float(jnp.sum(g**2)) for g in grad_leaves)
        assert total_grad_norm > 0.0


class TestAccuracy:
    def test_perfect_accuracy(self):
        logits = jnp.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
        labels = jnp.array([0, 1, 2])
        assert float(accuracy(logits, labels)) == 1.0

    def test_zero_accuracy(self):
        logits = jnp.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
        labels = jnp.array([1, 2, 0])  # all wrong
        assert float(accuracy(logits, labels)) == 0.0

    def test_partial_accuracy(self):
        logits = jnp.array([[10.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 10.0]])
        labels = jnp.array([0, 1, 1, 0])  # 2 out of 4 correct
        assert float(accuracy(logits, labels)) == 0.5

    def test_accuracy_is_scalar(self):
        logits = jnp.ones((8, 10))
        labels = jnp.zeros(8, dtype=jnp.int32)
        acc = accuracy(logits, labels)
        assert acc.shape == ()
