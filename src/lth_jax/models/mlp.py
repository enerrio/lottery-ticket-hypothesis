import equinox as eqx
import jax
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray, jaxtyped
from beartype import beartype


class MLP(eqx.Module):
    layers: list

    def __init__(self, key: PRNGKeyArray):
        key1, key2, key3 = jr.split(key, 3)
        self.layers = [
            eqx.nn.Linear(784, 300, key=key1),
            jax.nn.relu,
            eqx.nn.Linear(300, 100, key=key2),
            jax.nn.relu,
            eqx.nn.Linear(100, 10, key=key3),
        ]

    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, " dim1"]) -> Float[Array, " label"]:
        for layer in self.layers:
            x = layer(x)
        return x
