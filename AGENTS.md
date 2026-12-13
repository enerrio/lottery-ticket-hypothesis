# Lottery Ticket Hypothesis in JAX

This repo studies [Frankle and Carbin's Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635)
on MNIST (LeNet-300-100) and CIFAR-10 (Conv-2, Conv-4, Conv-6). A winning ticket
matches or beats the dense model's test accuracy within the same training budget
when trained from its original initialization. The random reinitialization
control keeps the mask and draws fresh weights.

## Research sessions and commits

- Check [EXPERIMENTS.md](EXPERIMENTS.md) for open work and handoff notes at
  the start of a research session. Follow the user's chosen experiment. If
  asked for the next one, take the highest-priority open item. Leave the
  others for separate sessions unless the user asks for more.
- Work on the `research` branch for new experiments. Update the tracker when
  starting, pausing or finishing work. Record the next concrete step or link
  the results, including negative or inconclusive findings.
- Commit changes regularly at meaningful milestones. Commit tested code and
  configs before long runs so their Git revision is reproducible. After
  verifying results, commit a concise write-up, run metadata and compact
  measurements with the tracker update. Include the experiment ID in related
  commits. Keep raw runs, datasets, checkpoints and unrelated edits local.

## Preserve the published baseline

- Tag `blog-v1` marks commit `e7d54c82798e38ee5f8460db023b2157a8ce44de`.
  The [post](https://enerrio.bearblog.dev/lotto/) links directly to plots under
  `outputs/` and the inverse-pruning and weight-clamping notebooks. Keep those
  paths stable. Treat the tracked outputs, notebooks and `FINDINGS.md` as historical.
- Use Python 3.13 and `uv sync --locked` for reproduction. Test upgrades separately.
  Keep changes to the training protocol, metrics, seeds or dependency versions
  separate from attempts to reproduce the published results.
- The research configs and `make run-*` targets write under `runs/`. Repeating
  them can overwrite earlier research runs. The scripts protect `outputs/`.
  For new runs, copy the YAML files outside the tracked configs. Use a fresh
  directory per run, with sibling `baseline/`, `experiments/` and `plots/`.
  Set training `output_dir` and evaluation `baseline_dir` to the same new
  `baseline/`, then set evaluation `output_dir` to the new `experiments/`.
  Pass the new paths to the plotting script. Record configs, seed, Git revision,
  backend and package versions with the run.
- Model checkpoints (`.eqx`) and raw datasets are local. A fresh clone has saved
  summaries and plots but needs dense training before pruning. Check that every
  requested rewind checkpoint exists for this run. Evaluation rejects missing
  checkpoints but can reuse stale ones if directories are shared.

## Setup and checks

Run commands from the repository root. Place raw or gzipped MNIST IDX files in
`data/raw/mnist/` and the extracted CIFAR-10 Python batches in
`data/raw/cifar-10-batches-py/`. Both datasets are needed for the full test suite.

- `make install` runs `uv sync`. Prefer the locked command above for the baseline.
- `make check` runs `make lint` (Ruff checks and formatting), `make typecheck` (ty)
  and `make test` (pytest). `make format` edits files.
- Run a focused test with `.venv/bin/pytest tests/test_masks.py -k test_name`.
  Without datasets, use `.venv/bin/pytest --ignore=tests/test_mnist.py --ignore=tests/test_cifar10.py`
  and report the omitted suites.

## Experiment flow

1. `scripts/train.py --config` loads a training YAML via `Config.from_yaml()`.
   Use `configs/mnist_mlp.yaml` or `configs/cifar10_conv{2,4,6}.yaml` as templates.
   It saves trained weights, initialization, requested step checkpoints and metrics.
2. `scripts/evaluate.py --config` reads a separate YAML mapping. Start from
   `configs/experiments/evaluate.yaml` for MNIST or the matching
   `evaluate_cifar10_conv*.yaml`. It runs one-shot, iterative and subset
   experiments. `scripts/prune.py` is the standalone one-shot entry point.
3. `scripts/make_plots.py --results-dir … --output-dir …` reads the experiment
   summary (schema version 2) and histories. Use `blog-v1` for the archived
   schema. Run each Python script with `.venv/bin/python`.

## Capture masks routinely and inspect them selectively

- For new pruning runs, set `capture_masks: true` in the run's evaluation
  YAML. The evaluator saves the mask used for each one-shot ticket and
  iterative round under `experiments/rewind_k*/masks/*.npz`. For custom
  experiments, save the masks used at meaningful milestones. Reserve
  per-step capture for questions about how connectivity changes over time.
- Summarize fan-in, fan-out, disconnected units and initial sign balance
  with `Layer.measures()` in [tickets.py](src/lth_jax/analysis/tickets.py).
  Count biases separately. Keep snapshots local unless they support a
  published result or a reusable example.
- Use the [EXP-001 inspector](research/exp-001/README.md) to investigate
  unexpected results or compare methods. Run
  `.venv/bin/python scripts/inspect_ticket.py MASK.npz --output-dir RUN/plots`
  for a shuffle that preserves each layer's edge count. Add
  `--compare OTHER.npz` to compare compatible masks instead. Treat visual
  patterns as hypotheses and test their effect on learning with controls.

## Implementation conventions

- Code lives in `src/lth_jax/`. Equinox modules accept one example. Use
  `jax.vmap(model)(batch)` for batches, jaxtyping annotations and beartype
  checks where applicable. Ruff ignores F722 and E741.
- Masks mirror the model pytree. Array leaves get binary masks and non-array
  leaves pass through. Magnitude pruning thresholds active weights and biases
  separately per layer, with half the pruning rate for the final linear layer.
- Rewind applies the cumulative mask to the chosen weights (initial or step k).
  Retraining starts with fresh optimizer state and a fixed learning rate.
  Reuse the Optax transform across runs. Keep mask enforcement inside the
  `eqx.filter_jit` training step after every update.
- One-shot pruning uses the saved dense model. Iterative pruning starts dense
  and trains each round before deriving the next mask. Historical summaries
  pair round accuracy with the **next** mask's sparsity. Only for those archives,
  use zero for round one and the previous row's sparsity thereafter within each k.
  Historical evaluation averages batch means equally, including the short final
  batch. Version 2 uses the trained mask and per-example means. Do not shift
  version 2 rows or mix the two metric definitions.
- Subset experiments use masks discovered on the full training set. The rank
  analysis compares common surviving weights across completed pruning rounds.
  Within-training mask stability, steps to target accuracy, activation overlap
  and connectivity visualizations are separate research questions.
