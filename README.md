# Lottery Ticket Hypothesis in JAX

Implementation of the [Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635) (Frankle & Carbin, 2019) in JAX/Equinox.

**The core claim:** a randomly-initialized dense neural network contains a sparse subnetwork (a "winning ticket") that — when trained in isolation from its original initialization — matches or exceeds the dense network's accuracy in at most the same number of iterations. When those winning tickets are randomly re-initialized instead, they perform significantly worse, confirming that the specific initial weights matter, not just the mask structure.

This project studies magnitude pruning, weight rewinding, subset retraining and weight rank stability on MNIST and CIFAR-10.

See the [experiment tracker](EXPERIMENTS.md) for research priorities, open work and results.

**Blog post:** [The Lottery Ticket Hypothesis](https://enerrio.bearblog.dev/lotto) - covers the theory, reproduction results, and original experiments.

## MNIST research baseline

The [seed 42 baseline](baselines/mnist/ffd9216-seed42/README.md) records the
20-epoch dense run, one-shot controls, 12 iterative rounds and subset
experiments with the upgraded dependencies and version 2 metrics.
It includes the histories and instructions for regenerating the plots.

## Reproducing the blog

The [published snapshot](https://github.com/enerrio/lottery-ticket-hypothesis/tree/e7d54c82798e38ee5f8460db023b2157a8ce44de)
is tagged `blog-v1`. Use that commit in a separate checkout with Python 3.13 and
`uv sync --locked` to reproduce the original code and plots. The tracked
`outputs/`, notebooks and [FINDINGS.md](FINDINGS.md) preserve the historical record.

The research scripts write to `runs/` and produce version 2 experiment summaries.
Use a fresh directory for each experiment. Repeating the same targets reuses
the same research paths. The plotter expects a version 2 summary.

## Historical results from the blog

> **Reading these tables.** The original iterative loop recorded the sparsity
> of the next mask alongside the current accuracy. Round one trained dense.
> For subsequent rounds, read the previous row's sparsity within each rewind
> series. For example, Conv-6 at 81.62% used 69.72% sparsity. This shift applies
> only to historical iterative runs. The original evaluation also gave the short
> last batch equal weight, and some reported convolution kernel correlations
> came from biases. Version 2 corrects all three issues. The numbers below
> retain the original reporting conventions.

### MNIST + LeNet-300-100

The archived MNIST results use the original post-pruning parameter counts.

| Configuration                            | Accuracy   | Parameters |
| ---------------------------------------- | ---------- | ---------- |
| Dense baseline                           | 97.70%     | 266,610    |
| Best winning ticket (iterative, round 6) | **98.35%** | ~70,000    |
| One-shot 80% sparse                      | 98.19%     | ~54,000    |
| Random re-init 80% sparse                | 97.84%     | ~54,000    |

### CIFAR-10 + Conv-2

| Configuration                                         | Accuracy                       |
| ----------------------------------------------------- | ------------------------------ |
| Dense baseline                                        | 71.42%                         |
| Best iterative (k=0, round 3, labeled 83% sparse)     | 71.83%                         |
| Best iterative with weight rewind k=100               | **72.29%**                     |
| One-shot 80% sparse: winning ticket vs random re-init | 71.18% vs 67.51% (+3.67pp gap) |

### CIFAR-10 + Conv-4

| Configuration                                         | Accuracy                       |
| ----------------------------------------------------- | ------------------------------ |
| Dense baseline                                        | 74.74%                         |
| Best iterative (k=0, round 3, labeled 83% sparse)     | **79.42%**                     |
| One-shot 80% sparse: winning ticket vs random re-init | 75.80% vs 66.49% (+9.31pp gap) |

### CIFAR-10 + Conv-6

Conv-6 showed the largest one-shot accuracy gap at 80% pruning.

| Configuration                                         | Accuracy                        |
| ----------------------------------------------------- | ------------------------------- |
| Dense baseline                                        | 75.75%                          |
| Best iterative (k=0, round 3, labeled 83% sparse)     | 81.17%                          |
| Best iterative with weight rewind k=100               | **81.62%**                      |
| One-shot 80% sparse: winning ticket vs random re-init | 73.77% vs 10.00% (+63.78pp gap) |

At 80% sparsity, **random re-init collapses to chance (10%)** while the winning ticket still approaches baseline — the most dramatic demonstration that the original initialization is essential for deeper networks.

### Cross-Experiment Summary

|                             | MNIST + MLP      | CIFAR-10 + Conv2 | CIFAR-10 + Conv4 | CIFAR-10 + Conv6 |
| --------------------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| Baseline accuracy           | 97.70%           | 71.42%           | 74.74%           | 75.75%           |
| Best iterative accuracy     | 98.35% (+0.65pp) | 72.29% (+0.87pp) | 79.42% (+4.68pp) | 81.62% (+5.87pp) |
| Ticket vs re-init gap (80%) | +0.35pp          | +3.67pp          | +9.31pp          | +63.78pp         |
| Data efficiency (best)      | +0.65pp          | +3.00pp          | +7.39pp          | +10.99pp         |

See [FINDINGS.md](FINDINGS.md) for detailed results, analysis, and conclusions.

## How It Works

The pruning pipeline (the LTH loop):

1. **Train** the dense network to completion, saving initial weights θ₀
2. **Prune** — per-layer magnitude pruning: sort weights by |value|, zero out the smallest fraction. Last layer is pruned at half rate to protect the classifier.
3. **Rewind** — apply the pruning mask to θ₀ (not the trained weights), producing a sparse initial network
4. **Retrain** with the mask enforced after every optimizer step
5. **Repeat** from step 2 for iterative pruning (each round compounds sparsity)

**One-shot pruning** performs steps 1-4 once at various sparsity levels (20%, 50%, 80%).
**Iterative pruning** repeats the loop, pruning a fraction of remaining weights each round — this finds winning tickets at much higher sparsity levels.

## Project Structure

```
lottery-ticket/
├── configs/                        # YAML experiment configurations
│   ├── mnist_mlp.yaml              # MNIST dense baseline
│   ├── cifar10_conv{2,4,6}.yaml    # CIFAR-10 dense baselines
│   └── experiments/                # Pruning + evaluation configs
├── scripts/
│   ├── train.py                    # Train dense baselines
│   ├── evaluate.py                 # Run pruning experiments
│   └── make_plots.py              # Generate result plots
├── src/lth_jax/
│   ├── data/                       # Data loaders (MNIST, CIFAR-10, subsampling)
│   ├── models/                     # MLP (LeNet-300-100), ConvNet (Conv-2/4/6)
│   ├── pruning/                    # Masks, magnitude pruning, rewind, one-shot, iterative
│   ├── training/                   # Training loop, losses, metrics, optimizer
│   ├── analysis/                   # Weight rank stability across rounds
│   └── utils/                      # Checkpoint I/O, metrics serialization
├── tests/                          # Unit and integration tests
├── notebooks/                      # Exploration notebooks
├── baselines/                      # Research reference runs and metadata
├── outputs/                        # Published blog-v1 artifacts
├── runs/                           # Local research runs (ignored by Git)
└── FINDINGS.md                     # Detailed experimental results
```

## Setup

Requires Python >= 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/enerrio/lottery-ticket-hypothesis.git
cd lottery-ticket-hypothesis
make install
```

### Data

**MNIST** and **CIFAR-10** must be placed manually:

MNIST: https://github.com/fgnt/mnist

CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html

```bash
# Download and extract MNIST/CIFAR-10
# Expected MNIST location: data/raw/mnist/
# Expected CIFAR-10 location: data/raw/cifar-10-batches-py/
```

## Usage

### Full Pipeline

Each experiment has a single `make` target that trains the dense baseline, runs all pruning experiments, and generates plots:

```bash
# MNIST (fast — minutes)
make run-lth-mnist

# CIFAR-10 Conv-2
make run-lth-cifar10-conv2

# CIFAR-10 Conv-4
make run-lth-cifar10-conv4

# CIFAR-10 Conv-6
make run-lth-cifar10-conv6

# All CIFAR-10 variants
make run-lth-cifar10
```

### Individual Steps

```bash
# Train dense baselines
make run-mnist
make run-cifar10-conv2

# Run pruning experiments (requires trained baseline)
make run-experiments-cifar10-conv2

# Generate plots (requires experiment results)
make run-plots-cifar10-conv2
```

### Running a Single Training Script

```bash
uv run python scripts/train.py --config configs/mnist_mlp.yaml
```

## Experiments

### Models and Datasets

| Model               | Dataset  | Optimizer                  | Epochs | Params |
| ------------------- | -------- | -------------------------- | ------ | ------ |
| LeNet-300-100 (MLP) | MNIST    | Adam, lr=1.2e-3            | 20     | 267k   |
| Conv-2              | CIFAR-10 | SGD, lr=0.01, momentum=0.9 | 30     | ~4.2M  |
| Conv-4              | CIFAR-10 | SGD, lr=0.01, momentum=0.9 | 30     | ~2.4M  |
| Conv-6              | CIFAR-10 | SGD, lr=0.01, momentum=0.9 | 30     | ~2.2M  |

### What Gets Plotted

The experiment pipeline produces up to six interactive HTML plots (via Plotly):

- **Accuracy vs. sparsity** — the core result: winning ticket, random re-init, and iterative pruning accuracy across sparsity levels
- **Training curves** — loss, accuracy, and gradient norm over epochs for dense vs. sparse networks
- **Rewind comparison (iterative)** — how different rewind points (k=0, 100, 500) affect iterative pruning
- **Rewind comparison (one-shot)** — same comparison for one-shot pruning
- **Data efficiency** — winning ticket vs. dense accuracy on reduced data subsets (50%, 25%, 10%)
- **Weight rank stability** — Spearman rank correlation across completed pruning rounds

### Interpreting research runs

- **Weight rewinding** restores weights from iteration k and starts with a fresh
  optimizer at a fixed learning rate. The configured epochs cover retraining.
  Account for the initial k steps when comparing total training budgets.
- **Iterative pruning** counts training runs, starting with a dense round.
  Each row reports the active count, total count, sparsity and test accuracy
  of the same model. Evaluation sums losses and correct predictions over
  all examples. The evaluator also scores the dense checkpoint this way.
- **Rank stability** uses average ranks for ties and compares surviving weights
  by their parameter paths. Biases are excluded. Undefined correlations are
  stored as JSON null. These comparisons across completed rounds cannot
  establish when a ticket first appeared within training.
- **Data efficiency** measures retraining on stratified subsets after mask
  discovery on the full training set.

## Development

```bash
make test        # Run the test suite
make lint        # Ruff check + format check
make format      # Auto-format
make typecheck   # Type-check with ty
make check       # All of the above
```

## Technical Notes

- **Framework**: Models are [Equinox](https://github.com/patrick-kidger/equinox) modules (pytrees). Masks share the model's pytree structure — array leaves get 0/1 masks, non-array leaves pass through unchanged.
- **JIT compilation**: `train_step` and evaluation are `@eqx.filter_jit` compiled. Mask application happens inside the JIT boundary.
- **Type checking**: Uses [jaxtyping](https://github.com/patrick-kidger/jaxtyping) with beartype runtime checking.

## References

- Frankle, J., & Carbin, M. (2019). [The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks](https://arxiv.org/abs/1803.03635). ICLR 2019.
- Frankle, J., Dziugaite, G. K., Roy, D. M., & Carbin, M. (2020). [Stabilizing the Lottery Ticket Hypothesis](https://arxiv.org/abs/1903.01611).
- Frankle, J., et al. (2020). [Linear Mode Connectivity and the Lottery Ticket Hypothesis](https://arxiv.org/abs/1912.05671). ICML 2020.
- You, H., et al. (2020). [Drawing Early-Bird Tickets: Toward More Efficient Training of Deep Networks](https://arxiv.org/abs/1909.11957). ICLR 2020.
