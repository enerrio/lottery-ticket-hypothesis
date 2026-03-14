import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from beartype import beartype
from jaxtyping import Array, Float, PRNGKeyArray, jaxtyped

# Channel configurations for each variant
VARIANTS: dict[str, list[int]] = {
    "conv2": [64, 64],
    "conv4": [64, 64, 128, 128],
    "conv6": [64, 64, 128, 128, 256, 256],
}


class ConvNet(eqx.Module):
    conv_layers: list
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear

    def __init__(self, variant: str = "conv2", *, key: PRNGKeyArray):
        if variant not in VARIANTS:
            raise ValueError(
                f"Unknown variant: {variant!r} (expected one of {list(VARIANTS)})"
            )

        channels = VARIANTS[variant]
        keys = jr.split(key, len(channels) + 2)

        # Build conv layers
        in_ch = 3
        self.conv_layers = []
        for i, out_ch in enumerate(channels):
            self.conv_layers.append(
                eqx.nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, key=keys[i])
            )
            in_ch = out_ch

        # Compute the spatial size after all max pools
        # Max pool happens after every 2 conv layers
        num_pools = len(channels) // 2
        spatial = 32 // (2**num_pools)
        fc_in = channels[-1] * spatial * spatial

        self.fc1 = eqx.nn.Linear(fc_in, 256, key=keys[-2])
        self.fc2 = eqx.nn.Linear(256, 10, key=keys[-1])

    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "3 32 32"]) -> Float[Array, " 10"]:
        for i, conv in enumerate(self.conv_layers):
            x = jax.nn.relu(conv(x))
            # Max pool after every 2nd conv layer
            if i % 2 == 1:
                x = eqx.nn.MaxPool2d(kernel_size=2, stride=2)(x)

        x = jnp.ravel(x)
        x = jax.nn.relu(self.fc1(x))
        x = self.fc2(x)
        return x
