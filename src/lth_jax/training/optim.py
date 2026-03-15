import equinox as eqx
import optax

from lth_jax.config import Config


def build_optimizer(
    optimizer_name: str = "adam",
    lr: float = 1.2e-3,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> optax.GradientTransformation:
    """Build an optimizer transform (without initializing state).

    Reuse the returned object across training runs to avoid JIT retracing.
    Supports "adam" and "sgd" (SGD with momentum).
    """
    if optimizer_name == "adam":
        transforms = [optax.scale_by_adam()]
    elif optimizer_name == "sgd":
        transforms = [optax.trace(decay=momentum)]
    else:
        raise ValueError(
            f"Unknown optimizer: {optimizer_name!r} (expected 'adam' or 'sgd')"
        )

    if weight_decay > 0:
        transforms.append(optax.add_decayed_weights(weight_decay))
    transforms.append(optax.scale_by_learning_rate(lr))

    return optax.chain(*transforms)


def init_opt_state(
    optimizer: optax.GradientTransformation,
    model: eqx.Module,
) -> optax.OptState:
    """Initialize optimizer state from model params."""
    return optimizer.init(eqx.filter(model, eqx.is_array))


def create_optimizer(
    model: eqx.Module,
    lr: float = 1.2e-3,
    optimizer_name: str = "adam",
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> tuple[optax.GradientTransformation, optax.OptState]:
    """Create an optimizer and initialize its state from model params.

    Convenience wrapper around build_optimizer + init_opt_state.
    Note: each call creates a new optimizer object, which causes JIT retracing.
    For multi-run pipelines, prefer build_optimizer once + init_opt_state per run.
    """
    optimizer = build_optimizer(optimizer_name, lr, momentum, weight_decay)
    opt_state = init_opt_state(optimizer, model)
    return optimizer, opt_state


def create_optimizer_from_config(
    model: eqx.Module, config: Config
) -> tuple[optax.GradientTransformation, optax.OptState]:
    """Create an optimizer from a Config object."""
    return create_optimizer(
        model,
        lr=config.lr,
        optimizer_name=config.optimizer,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
