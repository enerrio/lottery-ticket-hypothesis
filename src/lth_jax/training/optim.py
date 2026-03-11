import equinox as eqx
import optax


def create_optimizer(
    model: eqx.Module, lr: float = 1.2e-3
) -> tuple[optax.GradientTransformation, optax.OptState]:
    """Create an Adam optimizer and initialize its state from model params."""
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    return optimizer, opt_state
