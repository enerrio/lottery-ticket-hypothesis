## Project Overview

Implementation of the **Lottery Ticket Hypothesis** (Frankle & Carlin, 2019) in JAX/Equinox. The core claim: a randomly-initialized dense network contains a sparse subnetwork ("winning ticket") that — when trained in isolation from its original initialization — matches or exceeds the dense network's accuracy in at most the same number of iterations.

**Pipeline:** Train dense network → magnitude-prune smallest weights → rewind surviving weights to their initial values (θ₀) → retrain the sparse subnetwork with the pruning mask enforced. Iterative pruning repeats this loop, finding winning tickets at ~10-20% of original size.

The project also implements key follow-up work:

- **Learning rate rewinding** (Frankle et al., 2020) — rewind to an early checkpoint (iteration k) instead of iteration 0, enabling lottery tickets at scale (deeper networks, higher learning rates)
- **Early-bird ticket detection** — track mask similarity across pruning rounds to detect when the winning ticket structure stabilizes (often within 10-20% of training)

And explores original research questions:

- **Training efficiency** — do winning tickets converge faster (fewer iterations to target accuracy)?
- **Data efficiency** — do winning tickets generalize better when retrained on smaller data subsets (50%, 25%, 10%)?
- **Superposition and interpretability** — does pruning reduce superposition and force neuron specialization? Compare activation patterns (PCA, cosine similarity) across dense, winning ticket, and random sparse networks
- **Structural visualization** — adjacency matrices, weight survival heatmaps, connectivity graphs across sparsity levels

## Commands

- `make install` — install dependencies via `uv sync`
- `make test` — run pytest
- `make lint` — ruff check + format check
- `make format` — auto-format with ruff
- `make typecheck` — type-check with ty
- `make check` — lint + typecheck + test
- Run a single test: `.venv/bin/pytest tests/test_masks.py -k test_name`
- Train: `.venv/bin/python scripts/train.py --config configs/mnist_mlp.yaml`

## Architecture

**Framework**: Models are Equinox modules (pytrees). Masks share the model's pytree structure — array leaves get 0/1 masks, non-array leaves (like `jax.nn.relu`) pass through unchanged. This structural mirroring is central to the design.

**Pruning pipeline** (the LTH loop):

1. Train model to completion → get trained weights and saved initial weights (θ₀)
2. `magnitude_prune()` — per-layer: sort active weights by |value|, zero out bottom fraction in the mask. Last linear layer is pruned at half rate.
3. `rewind()` — apply mask to θ₀ (not trained weights), producing sparse initial network
4. Retrain with mask enforced after every optimizer step (`apply_mask` in training loop)
5. Repeat from step 2 for iterative pruning

**Key conventions**:

- Models are called with `jax.vmap(model)(batch)` — the `__call__` takes a single example
- `train_step` is `@eqx.filter_jit` compiled
- Type annotations use jaxtyping (`Float[Array, "batch dim"]`) with beartype runtime checking
- Ruff ignores `F722` (jaxtyping string annotations) and `E741`
- Config is a simple dataclass loaded from YAML (`Config.from_yaml()`)
- Run artifacts go under `artifacts/runs/`
