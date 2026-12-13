import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from lth_jax.analysis.tickets import load_ticket, save_ticket, shuffle
from lth_jax.pruning.masks import count_nonzero
from scripts.inspect_ticket import compare


def test_hand_checked_ticket(tmp_path):
    model = eqx.nn.MLP(3, 2, 2, 0, key=jr.key(1))
    initial = eqx.tree_at(
        lambda m: m.layers[0].weight,
        model,
        jnp.array([[1.0, -2.0, 0.0], [-4.0, 5.0, 6.0]]),
    )
    mask = eqx.tree_at(
        lambda m: (m.layers[0].weight, m.layers[0].bias),
        model,
        (jnp.array([[1, 0, 1], [1, 0, 0]]), jnp.array([0, 1])),
    )
    save_ticket(
        mask, initial=initial, directory=tmp_path, seed=1, rewind=4, round_number=2
    )
    meta, layers = load_ticket(tmp_path / "round_2.npz")
    assert (meta["active"], meta["total"]) == count_nonzero(mask)[:2] == (4, 8)
    layer = layers["layers[0]"]
    assert layer.measures() == dict(
        edges=3,
        biases=1,
        positive=1,
        negative=1,
        zero=1,
        fan_in=[2, 1],
        fan_out=[2, 0, 1],
    )
    control = shuffle(layers, 8)["layers[0]"]
    assert control.edges.sum() == 3
    np.testing.assert_array_equal(control.signs, layer.signs)
    np.testing.assert_array_equal(control.biases, layer.biases)

    path = tmp_path / "round_2.npz"
    fig, report = compare(path, path, 0)
    assert report["layers_a"] == report["layers_b"]
    for trace in fig.data[:2]:
        np.testing.assert_array_equal(trace.z, [[3, 0, 2], [1, 0, 0]])
    _, report = compare(path, None, 8)
    assert report["layers_b"]["layers[0]"] == control.measures()
