from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1.2e-3
    data_dir: str = "data/raw/mnist"
    output_dir: str = "outputs/mnist/mlp/baseline"
    model: str = "mlp"
    optimizer: str = "adam"
    momentum: float = 0.9
    weight_decay: float = 0.0
    rewind_iterations: list[int] = field(default_factory=lambda: [0])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)
