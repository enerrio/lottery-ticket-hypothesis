"""Run the fixed EXP-002 MNIST protocol in a fresh local directory."""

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

from lth_jax.analysis.generator import features, fit, predict, select, tensors
from lth_jax.analysis.tickets import save_ticket
from lth_jax.data import load_mnist
from lth_jax.models.mlp import MLP
from lth_jax.pruning.masks import apply_mask
from lth_jax.training.loops import evaluate, train_step
from lth_jax.training.optim import init_opt_state

TRAIN = list(range(101, 109))
TEST = list(range(201, 209))
OPT = optax.adam(optax.piecewise_constant_schedule(0.0024, {512: 0.5}))


def flat(model):
    return np.concatenate([np.asarray(w).ravel() for w in tensors(model)])


def discover(initial, batches):
    model = initial
    state = init_opt_state(OPT, model)
    for x, y in batches[:128]:
        model, state, _, _ = train_step(model, OPT, state, x, y)
    return select(initial, abs(flat(model)))


def probe(initial, batches):
    x, y = zip(*batches[:4], strict=True)
    return features(initial, jnp.stack(x), jnp.stack(y))


def run(initial, mask, batches, valid, test):
    start = perf_counter()
    model = initial if mask is None else apply_mask(initial, mask)
    state = init_opt_state(OPT, model)
    before = evaluate(model, *valid)["accuracy"]
    previous = False
    hit = seconds = None
    for n, (x, y) in enumerate(batches, 1):
        model, state, _, _ = train_step(model, OPT, state, x, y, mask)
        if n % 64 == 0:
            acc = evaluate(model, *valid)["accuracy"]
            if hit is None and previous and acc >= 0.96:
                hit, seconds = n, perf_counter() - start
            previous = acc >= 0.96
    elapsed = perf_counter() - start
    return dict(
        start_val=before,
        steps=hit,
        train_to_target_s=seconds,
        train_s=elapsed,
        final_val=acc,
        test=evaluate(model, *test)["accuracy"],
    )


def main():
    Path("runs").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="exp-002-", dir="runs"))
    print(root, flush=True)
    base = root / "baseline"
    out = root / "experiments"
    for folder in (base, out, root / "plots"):
        folder.mkdir()
    cfg = yaml.safe_load(Path("configs/mnist_mlp.yaml").read_text())
    del cfg["epochs"], cfg["seed"]
    cfg.update(
        output_dir=str(base),
        seeds=TRAIN,
        split_seed=20261212,
        lr=0.0024,
        halve_after=512,
        discovery=128,
        updates=1536,
    )
    evaluation = dict(
        output_dir=str(out),
        baseline_dir=str(base),
        capture_masks=True,
        seeds=TEST,
        fresh_offset=100,
        prune_fraction=0.8,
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

    def prepare(seed, n):
        rng = np.random.default_rng(seed + 1000)
        ids = np.concatenate([rng.permutation(idx[5000:]) for _ in range(2)])
        batches = [
            (jnp.asarray(x[b]), jnp.asarray(y[b])) for b in ids[: n * 64].reshape(n, 64)
        ]
        return jax.block_until_ready((MLP(jax.random.key(seed)), batches))

    def capture(mask, initial, seed, name):
        save_ticket(
            mask,
            initial=initial,
            directory=out / f"seed_{seed}" / name / "masks",
            seed=seed,
            rewind=0,
            fraction=0.8,
        )

    inputs = []
    labels = []
    cost = 0.0
    for seed in TRAIN:
        initial, batches = prepare(seed, 128)
        start = perf_counter()
        inputs.append(probe(initial, batches))
        teacher = discover(initial, batches)
        labels.append(flat(teacher))
        jax.block_until_ready(inputs[-1])
        cost += perf_counter() - start
        if seed == TRAIN[0]:
            donor = teacher
        capture(teacher, initial, seed, "teacher")
    start = perf_counter()
    net = jax.block_until_ready(
        fit(jnp.concatenate(inputs), jnp.asarray(np.concatenate(labels)))
    )
    meta.update(teachers_s=cost, fit_s=perf_counter() - start)
    eqx.tree_serialise_leaves(base / "generator.eqx", net)
    print("Fit complete", flush=True)

    rows = []
    for seed in [90, *TEST]:
        initial, batches = prepare(seed, 1536)
        fresh = jax.block_until_ready(MLP(jax.random.key(seed + 100)))
        rng = np.random.default_rng(seed + 2000)

        def generate():
            return select(initial, np.asarray(predict(net, probe(initial, batches))))

        methods = dict(
            dense=lambda: None,
            random=lambda: select(initial, rng.random(266610)),
            reuse=lambda: donor,
            initial=lambda: select(initial, abs(flat(initial))),
            magnitude=lambda: discover(initial, batches),
            generated=generate,
        )
        warm = perf_counter()
        start = perf_counter()
        candidate = jax.block_until_ready(generate())
        inference = perf_counter() - start
        methods["fresh"] = generate
        for name in rng.permutation(list(methods)):
            if name in ("generated", "fresh"):
                mask, selection = candidate, inference
            else:
                start = perf_counter()
                mask = jax.block_until_ready(methods[name]())
                selection = perf_counter() - start
            model = fresh if name == "fresh" else initial
            result = run(
                model, mask, batches if seed != 90 else batches[:64], valid, test
            )
            if seed == 90:
                continue
            rows.append(dict(seed=seed, method=name, selection_s=selection, **result))
            if mask is not None:
                capture(mask, model, seed + 100 if name == "fresh" else seed, name)
        if seed == 90:
            meta.update(warmup_s=perf_counter() - warm)
            (root / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        else:
            with (root / "results.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(seed, flush=True)


if __name__ == "__main__":
    main()
