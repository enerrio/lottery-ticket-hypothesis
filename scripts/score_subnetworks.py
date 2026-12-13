"""Run the fixed EXP-005 MNIST protocol in a fresh local directory."""

import csv
import json
import platform
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from lth_jax.analysis.tickets import save_ticket
from lth_jax.analysis.transfer import candidate, probe, stability, unit_mask
from lth_jax.data import load_mnist
from lth_jax.models.mlp import MLP
from lth_jax.training.loops import evaluate, train_step
from lth_jax.training.optim import init_opt_state

TEST = list(range(301, 317))
OPT = optax.adam(optax.piecewise_constant_schedule(0.0024, {512: 0.5}))


def measure(model, batches, valid, repeats):
    initial = evaluate(model, *valid)["loss"]
    times = []
    for _ in range(repeats):
        t = perf_counter()
        gain, left, right = jax.block_until_ready(probe(model, OPT, *batches[:2]))
        times.append(perf_counter() - t)
    seconds = float(np.median(times))
    state = init_opt_state(OPT, model)
    for x, y in batches[2:]:
        model, state, _, _ = train_step(model, OPT, state, x, y)
    final = evaluate(model, *valid)
    return dict(
        initial=initial,
        gain=float(gain),
        probe_s=seconds,
        score=float(gain) / seconds,
        stability=float(stability(left, right)),
        improvement=initial - final["loss"],
        accuracy=final["accuracy"],
    )


def main():
    Path("runs").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="exp-005-", dir="runs"))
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
        updates=128,
    )
    evaluation: dict = dict(
        output_dir=str(out),
        baseline_dir=str(base),
        discovery=0,
        width=50,
        candidates=16,
        probes=2,
        repeats=5,
        warmup=90,
        capture_masks=True,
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

    rows = []
    for seed in [evaluation["warmup"], *TEST]:
        warm = seed == evaluation["warmup"]
        n = cfg["updates"] + evaluation["probes"]
        size = cfg["batch_size"]
        ids = np.random.default_rng(seed + 1000).permutation(idx[5000:])[: n * size]
        batches = [(jnp.asarray(x[b]), jnp.asarray(y[b])) for b in ids.reshape(n, size)]
        dense = MLP(jax.random.key(seed))
        dense = eqx.tree_at(
            lambda m: m.layers[4].weight, dense, jnp.zeros_like(dense.layers[4].weight)
        )
        rng = np.random.default_rng(seed + 3000)
        jax.block_until_ready((dense, batches, valid))
        for draw in range(1 if warm else evaluation["candidates"]):
            t = perf_counter()
            units = jnp.asarray(
                np.sort(rng.choice(100, evaluation["width"], replace=False))
            )
            model = candidate(dense, units)
            result = measure(model, batches, valid, evaluation["repeats"])
            if warm:
                meta["warmup_s"] = perf_counter() - t
                (root / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
                continue
            save_ticket(
                unit_mask(dense, units),
                initial=dense,
                directory=out / f"seed_{seed}" / f"draw_{draw}" / "masks",
                seed=seed,
                rewind=0,
                fraction=1 - len(units) / 100,
            )
            rows.append(
                dict(
                    seed=seed,
                    draw=draw,
                    magnitude=float(jnp.abs(model.incoming).mean()),
                    **result,
                )
            )
        if not warm:
            assert len({r["initial"] for r in rows if r["seed"] == seed}) == 1
            with (root / "results.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(seed, flush=True)


if __name__ == "__main__":
    main()
