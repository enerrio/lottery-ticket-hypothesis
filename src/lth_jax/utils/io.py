import json
from pathlib import Path
from typing import TypeVar

import equinox as eqx

M = TypeVar("M", bound=eqx.Module)


def check_output_dir(path: str | Path) -> None:
    """Prevent old configs from overwriting the published experiment archive."""
    archive = Path(__file__).resolve().parents[3] / "outputs"
    if Path(path).resolve().is_relative_to(archive.resolve()):
        raise ValueError("outputs/ holds the blog-v1 archive. Write new runs in runs/.")


def save_checkpoint(path: str | Path, model: eqx.Module) -> None:
    """Save model parameters to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        eqx.tree_serialise_leaves(f, model)


def load_checkpoint(path: str | Path, skeleton: M) -> M:
    """Load model parameters from disk into a skeleton model."""
    with open(path, "rb") as f:
        return eqx.tree_deserialise_leaves(f, skeleton)


def save_metrics(path: str | Path, history: list[dict]) -> None:
    """Save training metrics history as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)
