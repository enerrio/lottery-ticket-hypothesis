# EXP-001 · Where LeNet keeps connections

The seed-42 ticket disconnected **74 of 784 input pixels**. Most of the low
fan-out pixels lie along the border. A uniform shuffle within each layer left
all pixels connected. Both masks average 150 edges per pixel, but the standard
deviation was 62.1 for the ticket and 8.7 for the shuffle.

![MNIST fan-out per pixel on a shared scale](pixels.png)

Eight of 300 first hidden units had no incoming weights and nine had no
outgoing weights. The shuffle had none in either category. These counts can
overlap. Biases are excluded from degrees.

| Layer | Surviving edges | Active biases | Positive at initialization | Negative at initialization | Fan-in range | Fan-out range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 784 → 300 | 117,600 | 150 | 58,325 | 59,275 | 0–486 | 0–224 |
| 300 → 100 | 15,000 | 50 | 7,541 | 7,459 | 3–193 | 0–83 |
| 100 → 10 | 750 | 7 | 359 | 391 | 70–80 | 3–10 |

The one-shot target was 50% pruning with half that rate in the output layer.
The 133,350 edges and 207 biases match 133,557 of 266,610 parameters from
`count_nonzero` (49.905% sparse). Across layers the initial signs were close
to balanced. No surviving weight started at exactly zero.

After 20 epochs from step zero, the ticket scored **98.33%** on MNIST against
**98.23%** for the 20-epoch dense checkpoint. This was one initialization and
one shuffle (NumPy seed 0). We used the shuffle only to compare structure.
These observations cannot establish whether the spatial pattern improves accuracy.

## Explore this ticket

From the repository root with Python 3.13, run

```sh
uv sync --locked
.venv/bin/python scripts/inspect_ticket.py research/exp-001/prune_0.5.npz \
  --shuffle-seed 0 --output-dir runs/exp-001-view/plots
```

Open `ticket.html` locally. Zoom into a layer and hover to see zero-based input
and output indices. Grey marks pruned positions. The other colors show the
original dense weight sign, including a separate color for surviving zeros.
Each pair of degree series shares axes. The shuffle permutes weight membership
within each layer, keeping signs at their original positions and biases fixed.
[Per-unit degrees](degrees.json) and the [snapshot](prune_0.5.npz) work without
datasets or checkpoints.

## Inspect another run

Copy [train.yaml](train.yaml) and [evaluate.yaml](evaluate.yaml) to a fresh
directory under `runs/`. Set training `output_dir` and evaluation `baseline_dir`
to its `baseline/`, and evaluation `output_dir` to its `experiments/`. Keep
`capture_masks: true` in evaluation. For iterative masks set `rounds` above
zero. Request matching rewind checkpoints in training and evaluation.

```sh
run=runs/my-run
.venv/bin/python scripts/train.py --config "$run/train.yaml"
.venv/bin/python scripts/evaluate.py --config "$run/evaluate.yaml"
.venv/bin/python scripts/inspect_ticket.py \
  "$run/experiments/rewind_k0/masks/prune_0.5.npz" \
  --compare research/exp-001/prune_0.5.npz --output-dir "$run/plots"
```

Use matching layer paths and shapes. Each `rewind_k*/masks/` folder has
`prune_<fraction>.npz` for one-shot tickets and `round_<n>.npz` for iterative
training, starting with dense round 1. Signs always come from step zero.
For convolutions each column represents a flattened input-channel and kernel
offset. Degrees count kernel coefficients per channel, excluding spatial reuse.

## Provenance

We copied the seed-42 dense and initialization checkpoints from
`runs/mnist/ffd9216-seed42/baseline` to the fresh baseline directory and
verified that both step-zero files matched. We reran only the 50% ticket.
The evaluator splits random keys by fraction order, so this standalone run
uses a different minibatch stream from the earlier three-fraction sweep.
See [revisions, versions and checkpoint hashes](metadata.json) and the
[version 2 summary](summary.json). The inspector was committed at `f9aa8d5`.
