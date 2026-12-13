"""Run the fixed EXP-004 MNIST protocol in a fresh local directory."""

import csv
import json
import platform
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from lth_jax.analysis.generator import select, tensors
from lth_jax.analysis.tickets import save_ticket
from lth_jax.data import load_mnist
from lth_jax.models.mlp import MLP
from lth_jax.pruning.masks import apply_mask
from lth_jax.training.loops import evaluate, train_step
from lth_jax.training.optim import init_opt_state
from lth_jax.training.selective import agreement_gate, selective_step

METHODS = ["dense", "prune", "raw", "ticket", "random", "agreement"]
TEST = list(range(201, 209))
OPT = optax.adam(optax.piecewise_constant_schedule(0.0024, {512: 0.5}))


def run(model, method, seed, batches, valid, test, out):
    initial = model
    mask = gate = prune = None
    event_s = 0.0
    start = perf_counter()
    state = init_opt_state(OPT, model)
    previous = False
    hit = seconds = None
    evaluate(model, *valid)
    for n, (x, y) in enumerate(batches, 1):
        if gate is None:
            model, state, _, _ = train_step(model, OPT, state, x, y, prune)
        else:
            model, state, _, _ = selective_step(
                model, OPT, state, x, y, gate, method != "raw"
            )
        if n % 64:
            continue
        acc = evaluate(model, *valid)["accuracy"]
        if hit is None and previous and acc >= 0.96:
            hit, seconds = n, perf_counter() - start
        previous = acc >= 0.96
        if n == 128:
            pre = acc
            if method != "dense":
                t = perf_counter()
                weights = tensors(model)
                if method == "random":
                    scores = np.random.default_rng(seed + 3000).random(
                        sum(w.size for w in weights)
                    )
                else:
                    scores = np.concatenate(
                        [np.abs(np.asarray(w)).ravel() for w in weights]
                    )
                mask = select(model, scores)
                if method == "prune":
                    model = apply_mask(model, mask)
                    prune = mask
                elif method == "agreement":
                    gate = agreement_gate(model, mask, *batches[128:130])
                else:
                    gate = mask
                jax.block_until_ready((model, mask, gate))
                event_s = perf_counter() - t
        if n == 256:
            early = acc
    elapsed = perf_counter() - start
    if mask is not None and out is not None:
        folder = out / f"seed_{seed}" / method
        save_ticket(
            mask,
            initial=initial,
            directory=folder / "masks",
            seed=seed,
            rewind=128,
            fraction=0.8,
        )
        if method == "agreement":
            assert gate is not None
            np.savez_compressed(
                folder / "scales.npz",
                *[np.asarray(w, dtype=np.uint8) for w in tensors(gate)],
            )
    return dict(
        method=method,
        event_s=event_s,
        val128=pre,
        val256=early,
        steps=hit,
        target_s=seconds,
        total_s=elapsed,
        final_val=acc,
        test=evaluate(model, *test)["accuracy"],
    )


def main():
    Path("runs").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="exp-004-", dir="runs"))
    print(root, flush=True)
    base = root / "baseline"
    out = root / "experiments"
    for folder in (base, out, root / "plots"):
        folder.mkdir()
    cfg = yaml.safe_load(Path("configs/mnist_mlp.yaml").read_text())
    del cfg["epochs"], cfg["seed"]
    cfg.update(
        output_dir=str(base),
        seeds=TEST,
        split_seed=20261212,
        lr=0.0024,
        halve_after=512,
        discovery=128,
        updates=1536,
    )
    evaluation = dict(
        output_dir=str(out),
        baseline_dir=str(base),
        methods=METHODS,
        seeds=TEST,
        capture_masks=True,
        prune_fraction=0.8,
        agreement_multiplier=2,
        probes=2,
        target=0.96,
        interval=64,
        consecutive=2,
        warmup=90,
    )
    for name, config in (("train", cfg), ("evaluate", evaluation)):
        (root / f"{name}.yaml").write_text(yaml.safe_dump(config))
    meta = dict(
        train=cfg,
        evaluate=evaluation,
        python=platform.python_version(),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        platform=platform.platform(),
        backend=jax.default_backend(),
        packages={
            p: version(p)
            for p in (
                "jax",
                "jaxlib",
                "numpy",
                "equinox",
                "optax",
                "pyyaml",
                "beartype",
                "jaxtyping",
            )
        },
    )
    data = load_mnist(cfg["data_dir"])
    idx = np.random.default_rng(cfg["split_seed"]).permutation(60000)
    x, y = np.asarray(data["x_train"]), np.asarray(data["y_train"])
    valid = jnp.asarray(x[idx[:5000]]), jnp.asarray(y[idx[:5000]])
    test = data["x_test"], data["y_test"]

    rows = []
    for seed in [90, *TEST]:
        warm = seed == 90
        n = 256 if warm else cfg["updates"]
        rng = np.random.default_rng(seed + 1000)
        ids = np.concatenate([rng.permutation(idx[5000:]) for _ in range(2)])
        batches = [
            (jnp.asarray(x[b]), jnp.asarray(y[b])) for b in ids[: n * 64].reshape(n, 64)
        ]
        dense = MLP(jax.random.key(seed))
        jax.block_until_ready((dense, batches, valid, test))
        order = (
            METHODS
            if warm
            else np.random.default_rng(seed + 2000).permutation(METHODS).tolist()
        )
        costs = {}
        for name in order:
            start = perf_counter()
            result = run(dense, name, seed, batches, valid, test, None if warm else out)
            if warm:
                costs[name] = perf_counter() - start
            else:
                rows.append(dict(seed=seed, **result))
        if warm:
            meta.update(warmup_s=costs, warmup_steps=n)
            (root / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        else:
            with (root / "results.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(seed, flush=True)


if __name__ == "__main__":
    main()
