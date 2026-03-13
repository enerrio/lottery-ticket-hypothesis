import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from lth_jax.models.mlp import MLP
from lth_jax.pruning.masks import create_full_mask
from lth_jax.pruning.rewind import rewind


def test_rewind_with_full_mask_returns_initial_params():
    """Rewinding with a full mask should return exactly the initial params."""
    init_model = MLP(key=jr.key(0))
    trained_model = MLP(key=jr.key(1))  # different weights
    mask = create_full_mask(init_model)

    rewound = rewind(trained_model, init_model, mask)

    for w_init, w_rewound in zip(jax.tree.leaves(init_model), jax.tree.leaves(rewound)):
        if hasattr(w_init, "shape"):
            assert jnp.array_equal(w_init, w_rewound)


def test_rewind_applies_mask_to_initial_params():
    """Rewinding should zero out initial params where mask is zero."""
    init_model = MLP(key=jr.key(0))
    trained_model = MLP(key=jr.key(1))
    mask = create_full_mask(init_model)

    # Zero out first layer weight mask
    zeroed_weight = jnp.zeros_like(mask.layers[0].weight)
    mask = eqx.tree_at(lambda m: m.layers[0].weight, mask, zeroed_weight)

    rewound = rewind(trained_model, init_model, mask)

    # First layer weights should be all zeros
    assert jnp.all(rewound.layers[0].weight == 0.0)
    # First layer bias should still match init (mask is ones)
    assert jnp.array_equal(rewound.layers[0].bias, init_model.layers[0].bias)


def test_rewind_ignores_trained_weights():
    """Rewound model should use init params, not trained params."""
    init_model = MLP(key=jr.key(0))
    trained_model = MLP(key=jr.key(1))
    mask = create_full_mask(init_model)

    rewound = rewind(trained_model, init_model, mask)

    # Should match init, not trained
    w_init = init_model.layers[0].weight
    w_trained = trained_model.layers[0].weight
    w_rewound = rewound.layers[0].weight

    assert jnp.array_equal(w_rewound, w_init)
    assert not jnp.array_equal(w_rewound, w_trained)


def test_rewind_preserves_structure():
    init_model = MLP(key=jr.key(0))
    trained_model = MLP(key=jr.key(1))
    mask = create_full_mask(init_model)

    rewound = rewind(trained_model, init_model, mask)

    assert jax.tree.structure(rewound) == jax.tree.structure(init_model)
