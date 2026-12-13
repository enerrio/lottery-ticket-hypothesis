import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

from lth_jax.models.mlp import MLP
from lth_jax.pruning.masks import create_full_mask
from lth_jax.training.loops import evaluate, train, train_step
from lth_jax.training.optim import build_optimizer, init_opt_state


def _make_fake_data(key, n=256):
    """Small random dataset for fast tests."""
    k1, k2 = jr.split(key)
    x = jr.normal(k1, (n, 784))
    y = jr.randint(k2, (n,), 0, 10)
    return x, y


@pytest.fixture(scope="module")
def optimizer():
    """Single optimizer instance shared across all tests to avoid JIT retracing."""
    return build_optimizer()


def test_train_step_loss_decreases(optimizer):
    key = jr.key(0)
    k1, k2 = jr.split(key)
    model = MLP(key=k1)
    opt_state = init_opt_state(optimizer, model)
    x, y = _make_fake_data(k2, n=64)

    _, _, loss0, _ = train_step(model, optimizer, opt_state, x, y, mask=None)

    # Run several steps
    for _ in range(20):
        model, opt_state, loss, _ = train_step(
            model, optimizer, opt_state, x, y, mask=None
        )

    assert float(loss) < float(loss0)


def test_train_step_updates_model(optimizer):
    key = jr.key(42)
    k1, k2 = jr.split(key)
    model = MLP(key=k1)
    opt_state = init_opt_state(optimizer, model)
    x, y = _make_fake_data(k2, n=64)

    w_before = model.layers[0].weight.copy()
    model, _, _, _ = train_step(model, optimizer, opt_state, x, y, mask=None)
    w_after = model.layers[0].weight

    assert not jnp.array_equal(w_before, w_after)


def test_evaluate_returns_loss_and_accuracy():
    model = MLP(key=jr.key(0))
    x, y = _make_fake_data(jr.key(1), n=128)
    metrics = evaluate(model, x, y)

    assert "loss" in metrics
    assert "accuracy" in metrics
    assert metrics["loss"] > 0.0
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_train_loss_decreases_over_epochs(optimizer):
    key = jr.key(0)
    k1, k2, k3 = jr.split(key, 3)
    model = MLP(key=k1)
    opt_state = init_opt_state(optimizer, model)

    train_data = _make_fake_data(k2, n=256)
    test_data = _make_fake_data(k3, n=64)

    trained_model, history, checkpoints = train(
        model,
        optimizer,
        opt_state,
        train_data,
        test_data,
        epochs=3,
        batch_size=64,
        key=jr.key(99),
    )

    assert len(history) == 3
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_train_returns_initial_params(optimizer):
    key = jr.key(0)
    k1, k2, k3 = jr.split(key, 3)
    model = MLP(key=k1)
    opt_state = init_opt_state(optimizer, model)

    train_data = _make_fake_data(k2, n=128)
    test_data = _make_fake_data(k3, n=64)

    trained_model, _, checkpoints = train(
        model,
        optimizer,
        opt_state,
        train_data,
        test_data,
        epochs=2,
        batch_size=64,
        key=jr.key(99),
    )

    # θ_0 checkpoint should always be present
    assert 0 in checkpoints
    initial_params = checkpoints[0].params
    assert isinstance(initial_params, MLP)
    assert isinstance(trained_model, MLP)
    w_init = initial_params.layers[0].weight
    w_trained = trained_model.layers[0].weight
    assert not jnp.array_equal(w_init, w_trained)


def test_train_can_skip_intermediate_evals(optimizer):
    key = jr.key(7)
    k1, k2, k3 = jr.split(key, 3)
    model = MLP(key=k1)
    opt_state = init_opt_state(optimizer, model)

    train_data = _make_fake_data(k2, n=256)
    test_data = _make_fake_data(k3, n=64)

    _, history, _ = train(
        model,
        optimizer,
        opt_state,
        train_data,
        test_data,
        epochs=5,
        batch_size=64,
        key=jr.key(8),
        eval_every_epochs=2,
    )

    assert [record["epoch"] for record in history] == [2, 4, 5]


def test_evaluate_weights_partial_batch_by_example():
    model = MLP(key=jr.key(0))
    x = jnp.zeros((5, 784))
    predicted = jnp.argmax(model(x[0]))
    y = jnp.full(5, predicted).at[-1].set((predicted + 1) % 10)
    full = evaluate(model, x, y, batch_size=5)
    uneven = evaluate(model, x, y, batch_size=4)
    assert uneven["accuracy"] == 4 / 5
    assert uneven["loss"] == pytest.approx(full["loss"])


def test_mask_enforced_across_training_shapes(optimizer):
    model = MLP(key=jr.key(0))
    mask = create_full_mask(model)
    mask = eqx.tree_at(
        lambda m: m.layers[0].weight, mask, mask.layers[0].weight.at[:, 0].set(0)
    )
    state = init_opt_state(optimizer, model)
    for size in (4, 8, 16):
        x, y = _make_fake_data(jr.key(size), n=size)
        model, state, _, _ = train_step(model, optimizer, state, x, y, mask)
        assert jnp.all(model.layers[0].weight[:, 0] == 0)
