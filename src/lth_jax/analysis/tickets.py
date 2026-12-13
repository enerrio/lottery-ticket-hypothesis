"""Portable trained masks with signs from the original dense initialization."""

import json
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from lth_jax.pruning.masks import count_nonzero
from lth_jax.utils.io import check_output_dir


@dataclass
class Layer:
    edges: np.ndarray
    signs: np.ndarray
    biases: np.ndarray

    @property
    def matrix(self) -> np.ndarray:
        # Conv columns enumerate (input channel, kernel row, kernel column).
        return self.edges.reshape(len(self.edges), -1)

    def measures(self) -> dict:
        active = self.signs[self.edges]
        return dict(
            edges=int(self.edges.sum()),
            biases=int(self.biases.sum()),
            positive=int((active > 0).sum()),
            negative=int((active < 0).sum()),
            zero=int((active == 0).sum()),
            fan_in=self.matrix.sum(axis=1).tolist(),
            fan_out=self.edges.sum(axis=(0, *range(2, self.edges.ndim))).tolist(),
        )


def save_ticket(
    mask: eqx.Module,
    *,
    initial: eqx.Module,
    directory: Path,
    seed: int,
    rewind: int,
    round_number: int | None = None,
    fraction: float | None = None,
) -> None:
    """Record a completed round or a single one-shot training pass."""
    if (round_number is None) == (fraction is None):
        raise ValueError("Specify one round or one prune fraction")
    if jax.tree.structure(initial) != jax.tree.structure(mask):
        raise ValueError("Initialization and mask structures differ")
    check_output_dir(directory)
    arrays = {}
    paths = []
    for (path, value), weight in zip(
        jax.tree.leaves_with_path(mask), jax.tree.leaves(initial), strict=True
    ):
        if not eqx.is_array(value):
            continue
        name = jax.tree_util.keystr(path).lstrip(".")
        if value.shape != weight.shape or not np.isin(value, [0, 1]).all():
            raise ValueError(f"Invalid mask at {name}")
        arrays[name] = np.asarray(value, dtype=bool)
        if name.endswith(".weight"):
            paths.append(name.removesuffix(".weight"))
            arrays[name + ".sign"] = np.sign(np.asarray(weight)).astype(np.int8)
    active, total, _ = count_nonzero(mask)
    fields = [
        arrays[p + "." + field]
        for p in paths
        for field in ("weight", "bias")
        if p + "." + field in arrays
    ]
    if (sum(a.sum() for a in fields), sum(a.size for a in fields)) != (active, total):
        raise ValueError("Unaccounted parameters in mask")
    method = "iterative" if round_number is not None else "one_shot"
    metadata = dict(
        seed=seed,
        rewind=rewind,
        method=method,
        round=round_number or 1,
        fraction=fraction,
        paths=paths,
        active=active,
        total=total,
    )
    stem = f"round_{round_number}" if round_number else f"prune_{fraction}"
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / f"{stem}.npz",
        allow_pickle=False,
        metadata=json.dumps(metadata),
        **arrays,
    )


def load_ticket(path: Path) -> tuple[dict, dict[str, Layer]]:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        return meta, {
            p: Layer(
                data[p + ".weight"],
                data[p + ".weight.sign"],
                data.get(p + ".bias", np.empty(0, bool)),
            )
            for p in meta["paths"]
        }


def shuffle(layers: dict[str, Layer], seed: int) -> dict[str, Layer]:
    rng = np.random.default_rng(seed)
    return {
        p: Layer(
            rng.permutation(layer.edges.ravel()).reshape(layer.edges.shape),
            layer.signs,
            layer.biases,
        )
        for p, layer in layers.items()
    }
