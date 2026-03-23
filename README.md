# Lottery Ticket Hypothesis in JAX

Implementation of the [Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635) (Frankle & Carlin, 2019) in JAX/Equinox.

**The core claim:** a randomly-initialized dense neural network contains a sparse subnetwork (a "winning ticket") that — when trained in isolation from its original initialization — matches or exceeds the dense network's accuracy in at most the same number of iterations. When those winning tickets are randomly re-initialized instead, they perform significantly worse, confirming that the specific initial weights matter, not just the mask structure.

This project reproduces the paper's key results on MNIST and CIFAR-10, implements learning rate rewinding (Frankle et al., 2020), and explores original research directions around training efficiency, data efficiency, and early-bird ticket detection.

**Blog post:** [The Lottery Ticket Hypothesis](https://enerrio.bearblog.dev/lottery-ticket-hypothesis/) - covers the theory, reproduction results, and original experiments.

## Key Results

### MNIST + LeNet-300-100

Winning tickets at **74-93% sparsity** (only ~19k of 267k parameters) exceed the dense baseline:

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
| Best winning ticket (iterative, round 3, 83% sparse)  | 71.83%                         |
| Best with LR rewind k=100                             | **72.29%**                     |
| One-shot 80% sparse: winning ticket vs random re-init | 71.18% vs 67.51% (+3.67pp gap) |

### CIFAR-10 + Conv-4

| Configuration                                         | Accuracy                       |
| ----------------------------------------------------- | ------------------------------ |
| Dense baseline                                        | 74.74%                         |
| Best winning ticket (iterative, round 3, 83% sparse)  | **79.42%**                     |
| One-shot 80% sparse: winning ticket vs random re-init | 75.80% vs 66.49% (+9.31pp gap) |

### CIFAR-10 + Conv-6

The lottery ticket effect is strongest on the deepest architecture:

| Configuration                                         | Accuracy                        |
| ----------------------------------------------------- | ------------------------------- |
| Dense baseline                                        | 75.75%                          |
| Best winning ticket (iterative, round 3, 83% sparse)  | 81.17%                          |
| Best with LR rewind k=100                             | **81.62%**                      |
| One-shot 80% sparse: winning ticket vs random re-init | 73.77% vs 10.00% (+63.78pp gap) |

At 80% sparsity, **random re-init collapses to chance (10%)** while the winning ticket still approaches baseline — the most dramatic demonstration that the original initialization is essential for deeper networks.

### Cross-Experiment Summary

|                             | MNIST + MLP      | CIFAR-10 + Conv2 | CIFAR-10 + Conv4 | CIFAR-10 + Conv6 |
| --------------------------- | ---------------- | ---------------- | ---------------- | ---------------- |
| Baseline accuracy           | 97.70%           | 71.42%           | 74.74%           | 75.75%           |
| Best ticket accuracy        | 98.35% (+0.65pp) | 72.29% (+0.87pp) | 79.42% (+4.68pp) | 81.62% (+5.87pp) |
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
│   ├── analysis/                   # Mask similarity (early-bird detection)
│   └── utils/                      # Checkpoint I/O, metrics serialization
├── tests/                          # 58 tests covering all core modules
├── notebooks/                      # Exploration notebooks
├── outputs/                        # Experiment artifacts
└── FINDINGS.md                     # Detailed experimental results
```

## Setup

Requires Python >= 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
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

The experiment pipeline produces six interactive HTML plots (via Plotly):

- **Accuracy vs. sparsity** — the core result: winning ticket, random re-init, and iterative pruning accuracy across sparsity levels
- **Training curves** — loss, accuracy, and gradient norm over epochs for dense vs. sparse networks
- **Rewind comparison (iterative)** — how different rewind points (k=0, 100, 500) affect iterative pruning
- **Rewind comparison (one-shot)** — same comparison for one-shot pruning
- **Data efficiency** — winning ticket vs. dense accuracy on reduced data subsets (50%, 25%, 10%)
- **Mask similarity** — Spearman rank correlation across pruning rounds (early-bird detection)

### Learning Rate Rewinding

For deeper networks where θ₀ rewinding may fail, the training loop saves checkpoints at configurable iterations. The evaluation script tests rewinding to each checkpoint, comparing accuracy across rewind points. This implements [Frankle et al., 2020](https://arxiv.org/abs/1912.05671). Conv-6 shows a clear benefit from k=100 rewinding (+0.45pp over θ₀).

### Early-Bird Detection

Weight magnitude rank correlation (Spearman) is tracked across pruning rounds to detect when the winning ticket structure stabilizes. Key findings:

- **Shallow networks** (MLP): no clear early-bird signal — rank correlation increases steadily across all rounds
- **Deeper ConvNets** (Conv-4, Conv-6): middle conv blocks reach correlations of 0.80-0.89 by round 3, indicating stable ticket structure
- **Rank collapse predicts accuracy collapse**: Conv-6 at round 5 shows near-zero/negative correlations, directly predicting its drop to chance accuracy

### Data Efficiency

Winning tickets generalize better from less data, with the effect scaling with model depth:

- MNIST: +0.65pp at 10% data
- Conv-2: +3.00pp at 10% data
- Conv-4: +7.39pp at 25% data
- Conv-6: +10.99pp at 25% data

## Development

```bash
make test        # Run 58 tests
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

- Frankle, J., & Carlin, M. (2019). [The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks](https://arxiv.org/abs/1803.03635). ICLR 2019.
- Frankle, J., Dziugaite, G. K., Roy, D. M., & Carlin, M. (2020). [Stabilizing the Lottery Ticket Hypothesis](https://arxiv.org/abs/1903.01611).
- Frankle, J., et al. (2020). [Linear Mode Connectivity and the Lottery Ticket Hypothesis](https://arxiv.org/abs/1912.05671). ICML 2020.
- You, H., et al. (2020). [Drawing Early-Bird Tickets: Toward More Efficient Training of Deep Networks](https://arxiv.org/abs/1909.11957). ICLR 2020.
