# MNIST research baseline · LeNet-300-100

The dense reference reached **98.23%** test accuracy. The highest final accuracy
among sparse iterative runs was **98.52%** in round 9 at
83.13% sparsity, with 44,990 active parameters.
Round 11 was the sparsest tested iterative model to match or exceed the dense
score (98.23% accuracy with 28,864 parameters).

These are final epoch scores on the 10,000 MNIST test examples, using seed 42.
The initialization and shuffle keys are deterministic, but the data order
varies between runs. Treat small differences and the best of several rounds
as descriptive results from one seed. The archived blog series uses different
dependencies and metric definitions.

## Protocol

- Revision `ffd9216be1e4afcb49897e793121507071112248`, Python 3.13.12, CPU,
  JAX 0.12.1, Equinox 0.13.8, Optax 0.2.9.
- Adam at 0.0012, 20 epochs, batch size 64. Full-data training uses
  937 updates per epoch (18,740 per run). Training drops the last partial
  batch. Test accuracy counts every example.
- Each retraining starts at step zero with fresh optimizer state. Magnitude
  pruning treats weights and biases separately and halves the classifier's
  pruning rate. Tables show measured sparsity. Differences are percentage points.

## One-shot pruning

Both conditions use the mask found from the trained dense reference.

| Requested pruning | Sparsity | Original weights | Fresh weights | Original minus fresh |
| ---: | ---: | ---: | ---: | ---: |
| 20% | 19.96% | 98.05% | 98.19% | -0.14 |
| 50% | 49.91% | 98.27% | 98.07% | +0.20 |
| 80% | 79.85% | 98.05% | 97.83% | +0.22 |

## Iterative pruning

Round 1 trains a separate dense model from the same initialization with a
different shuffle. Each following round prunes 20% of remaining parameters
per layer, subject to the classifier exception. Each row uses the mask trained
in that round. Spearman ρ compares the magnitudes of weights active in both
that round and its predecessor, excluding biases.

| Round | Active | Sparsity | Accuracy | Versus dense | Spearman ρ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 266,610 | 0.00% | 98.25% | +0.02 | — |
| 2 | 213,389 | 19.96% | 98.10% | -0.13 | 0.302 |
| 3 | 170,802 | 35.94% | 98.32% | +0.09 | 0.338 |
| 4 | 136,722 | 48.72% | 98.39% | +0.16 | 0.401 |
| 5 | 109,450 | 58.95% | 97.62% | -0.61 | 0.450 |
| 6 | 87,624 | 67.13% | 98.21% | -0.02 | 0.511 |
| 7 | 70,157 | 73.69% | 98.31% | +0.08 | 0.541 |
| 8 | 56,178 | 78.93% | 98.22% | -0.01 | 0.565 |
| 9 | 44,990 | 83.13% | 98.52% | +0.29 | 0.578 |
| 10 | 36,033 | 86.48% | 98.36% | +0.13 | 0.631 |
| 11 | 28,864 | 89.17% | 98.23% | +0.00 | 0.653 |
| 12 | 23,126 | 91.33% | 98.21% | -0.02 | 0.662 |

## Subset retraining

Dense and sparse models use the same stratified subset at each fraction.
Masks come from the full training set, so these scores measure the data
needed to retrain with a known mask. Parentheses give the difference from
the dense model on that subset.

| Data fraction | Examples | Dense | 79.85% sparse | 94.82% sparse |
| ---: | ---: | ---: | ---: | ---: |
| 50% | 29,997 | 97.42% | 97.60% (+0.18) | 97.08% (-0.34) |
| 25% | 14,995 | 97.01% | 97.25% (+0.24) | 96.38% (-0.63) |
| 10% | 5,996 | 95.29% | 95.76% (+0.47) | 94.78% (-0.51) |

## Reproduction

[Run metadata](metadata.json) records package versions and SHA-256 hashes for
the lockfile, original input files, run configs and local dense checkpoints.
[Training settings](train.yaml) and [evaluation settings](evaluate.yaml) match
the repository MNIST defaults at the recorded revision apart from output paths.

To repeat training, use a fresh checkout of that revision with MNIST in
`data/raw/mnist/`. Run `uv sync --locked` and `make run-lth-mnist` from the root.
This writes to `runs/mnist/mlp/`. Use a fresh directory to avoid overwriting runs.

The [combined summary](experiments/summary.json) and all 19 full-data histories
are included here. Only final metrics are saved for the nine subset runs.
To regenerate the four interactive plots from these files without training,
run the following from the repository root after `uv sync --locked`.

```sh
.venv/bin/python scripts/make_plots.py --results-dir baselines/mnist/ffd9216-seed42/experiments --output-dir runs/mnist/ffd9216-plots
```
