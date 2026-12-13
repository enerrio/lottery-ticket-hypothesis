"""EXP-002. Learn membership in early LeNet magnitude masks."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array

from lth_jax.models.mlp import MLP
from lth_jax.training.losses import loss_fn


def tensors(net: MLP) -> list[Array]:
    return jax.tree.leaves(eqx.filter(net, eqx.is_array))


@eqx.filter_jit
def features(initial: MLP, images: Array, labels: Array) -> Array:
    """Rows follow flattened weight, bias order within each linear layer."""
    grads = jax.vmap(lambda x, y: loss_fn(initial, x, y)[1])(images, labels)
    x = images.reshape(-1, 784)
    rows = []
    for i in (0, 2, 4):
        layer = initial.layers[i]
        out = jax.vmap(layer)(x)
        active = (out > 0).mean(0) if i < 4 else jax.nn.softmax(out).mean(0)
        for bias in (False, True):
            name = "bias" if bias else "weight"
            w = getattr(layer, name) * jnp.sqrt(x.shape[1])
            g = getattr(grads.layers[i], name)
            mean = g.mean(0)
            scale = jnp.sqrt(jnp.mean(g**2) + 1e-16)
            dest = active if bias else active[:, None]
            src = 1.0 if bias else x.mean(0)
            cols = jnp.broadcast_arrays(
                w,
                abs(w),
                jnp.arcsinh(mean / scale),
                jnp.log1p(abs(g).mean(0) / scale),
                jnp.sign(g).mean(0),
                -w * jnp.sign(g).mean(0),
                src,
                dest,
                i / 4,
                float(bias),
            )
            rows.append(jnp.stack([c.ravel() for c in cols], axis=1))
        x = jax.nn.relu(out)
    return jnp.concatenate(rows)


def fit(x: Array, y: Array) -> eqx.nn.MLP:
    """Fixed-size random minibatches from pooled parameter examples."""
    net = eqx.nn.MLP(x.shape[1], 1, 16, 1, key=jax.random.key(401))
    params, static = eqx.partition(net, eqx.is_array)
    opt = optax.adam(0.01)

    def step(carry, key):
        p, state = carry
        idx = jax.random.randint(key, (2048,), 0, len(y))

        def objective(weights):
            logits = jax.vmap(eqx.combine(weights, static))(x[idx])[:, 0]
            return optax.sigmoid_binary_cross_entropy(logits, y[idx]).mean()

        updates, state = opt.update(jax.grad(objective)(p), state)
        return (optax.apply_updates(p, updates), state), None

    (params, _), _ = jax.lax.scan(
        step, (params, opt.init(params)), jax.random.split(jax.random.key(402), 512)
    )
    return eqx.combine(params, static)


@eqx.filter_jit
def predict(net: eqx.nn.MLP, x: Array) -> Array:
    return jax.vmap(net)(x)[:, 0]


def select(initial: MLP, scores: np.ndarray) -> MLP:
    """Keep exact per-tensor budgets even with tied scores."""
    if (
        scores.shape != (sum(w.size for w in tensors(initial)),)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected one finite score per parameter")
    masks = []
    offset = 0
    for i, w in enumerate(tensors(initial)):
        k = round(w.size * (0.6 if i >= 4 else 0.2))
        chunk = scores[offset : offset + w.size]
        keep = np.argpartition(chunk, -k)[-k:]
        mask = np.zeros(w.size, np.float32)
        mask[keep] = 1
        masks.append(jnp.asarray(mask.reshape(w.shape)))
        offset += w.size
    return eqx.combine(
        jax.tree.unflatten(
            jax.tree.structure(eqx.filter(initial, eqx.is_array)), masks
        ),
        eqx.filter(initial, eqx.is_array, inverse=True),
    )
