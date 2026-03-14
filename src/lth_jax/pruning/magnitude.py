from typing import Any, TypeVar

import equinox as eqx
import jax.numpy as jnp

M = TypeVar("M", bound=eqx.Module)

_ParamLayer = eqx.nn.Linear | eqx.nn.Conv2d


def magnitude_prune(
    model: M,
    mask: M,
    prune_fraction: float,
) -> M:
    """Prune weights by magnitude, per-layer.

    For each parameterized layer (Linear or Conv2d), takes the currently active
    weights (where mask=1), sorts by absolute value, and zeros out the bottom
    `prune_fraction`. The last Linear layer is pruned at half the rate to
    preserve the classifier.

    Works with any Equinox model structure (MLP, ConvNet, etc.).

    Returns the updated mask.
    """
    # Collect all parameterized layers with their paths
    layers_with_paths: list[tuple[str, _ParamLayer, _ParamLayer]] = []
    _collect_layers(model, mask, "", layers_with_paths)

    if not layers_with_paths:
        return mask

    # Find the last Linear layer (classifier) — prune it at half rate
    last_linear_path = None
    for path, layer, _ in layers_with_paths:
        if isinstance(layer, eqx.nn.Linear):
            last_linear_path = path

    # Apply pruning to each layer, building up replacements
    result: Any = mask
    for path, layer, layer_mask in layers_with_paths:
        is_last_linear = path == last_linear_path
        frac = prune_fraction / 2 if is_last_linear else prune_fraction

        new_weight_mask = _prune_array(layer.weight, layer_mask.weight, frac)
        new_layer_mask = eqx.tree_at(lambda l: l.weight, layer_mask, new_weight_mask)

        if layer.bias is not None and layer_mask.bias is not None:
            new_bias_mask = _prune_array(layer.bias, layer_mask.bias, frac)
            new_layer_mask = eqx.tree_at(
                lambda l: l.bias, new_layer_mask, new_bias_mask
            )

        # Replace the layer mask in the full mask tree
        result = _replace_at_path(result, path, new_layer_mask)

    return result


def _collect_layers(
    model: eqx.Module,
    mask: eqx.Module,
    prefix: str,
    result: list[tuple[str, _ParamLayer, _ParamLayer]],
) -> None:
    """Recursively collect parameterized layers (Linear, Conv2d) with their paths."""
    for attr_name in vars(model):
        attr = getattr(model, attr_name)
        mask_attr = getattr(mask, attr_name)
        path = f"{prefix}.{attr_name}" if prefix else attr_name

        if isinstance(attr, (eqx.nn.Linear, eqx.nn.Conv2d)):
            result.append((path, attr, mask_attr))
        elif isinstance(attr, eqx.Module):
            _collect_layers(attr, mask_attr, path, result)
        elif isinstance(attr, list):
            for i, (item, mask_item) in enumerate(zip(attr, mask_attr)):
                item_path = f"{path}[{i}]"
                if isinstance(item, (eqx.nn.Linear, eqx.nn.Conv2d)):
                    result.append((item_path, item, mask_item))
                elif isinstance(item, eqx.Module):
                    _collect_layers(item, mask_item, item_path, result)


def _replace_at_path(root: Any, path: str, new_value: Any) -> Any:
    """Replace a nested attribute in a pytree given a dot/bracket path."""
    parts = _parse_path(path)
    return _replace_nested(root, parts, new_value)


def _parse_path(path: str) -> list[str | int]:
    """Parse 'conv_layers[0]' into ['conv_layers', 0]."""
    result: list[str | int] = []
    for part in path.split("."):
        if "[" in part:
            attr, rest = part.split("[", 1)
            result.append(attr)
            idx = int(rest.rstrip("]"))
            result.append(idx)
        else:
            result.append(part)
    return result


def _replace_nested(obj: Any, parts: list[str | int], new_value: Any) -> Any:
    """Replace a value deep in a nested structure of modules and lists."""
    key = parts[0]
    rest = parts[1:]

    if isinstance(key, int):
        new_list = list(obj)
        if not rest:
            new_list[key] = new_value
        else:
            new_list[key] = _replace_nested(obj[key], rest, new_value)
        return new_list

    # key is str
    if not rest:
        return eqx.tree_at(lambda o: getattr(o, key), obj, new_value)
    child = getattr(obj, key)
    new_child = _replace_nested(child, rest, new_value)
    return eqx.tree_at(lambda o: getattr(o, key), obj, new_child)


def _prune_array(weights: jnp.ndarray, mask: jnp.ndarray, frac: float) -> jnp.ndarray:
    """Zero out the bottom `frac` of currently-active entries by absolute value."""
    active = mask == 1
    active_vals = jnp.where(active, jnp.abs(weights), jnp.inf)
    threshold = jnp.percentile(active_vals[active], frac * 100)
    new_mask = jnp.where(active_vals < threshold, 0.0, mask)
    return new_mask
