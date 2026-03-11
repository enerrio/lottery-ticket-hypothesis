from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1.2e-3
    data_dir: str = "data/raw/mnist"
    output_dir: str = "outputs/mnist_mlp"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)
