import equinox as eqx
import optax

from lth_jax.config import Config


def create_optimizer(
    model: eqx.Module,
    lr: float = 1.2e-3,
    optimizer_name: str = "adam",
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> tuple[optax.GradientTransformation, optax.OptState]:
    """Create an optimizer and initialize its state from model params.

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

    optimizer = optax.chain(*transforms)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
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
