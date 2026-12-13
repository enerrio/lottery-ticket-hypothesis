import argparse
import time
from functools import partial
from pathlib import Path

import jax.random as jr
import yaml

from lth_jax.data.cifar10 import load_cifar10
from lth_jax.data.mnist import load_mnist
from lth_jax.models.convnet import ConvNet
from lth_jax.models.mlp import MLP
from lth_jax.pruning.one_shot import one_shot_prune, random_reinit_baseline
from lth_jax.training.optim import build_optimizer
from lth_jax.utils.io import (
    check_output_dir,
    load_checkpoint,
    save_checkpoint,
    save_metrics,
)


def _model_factory(model_name, key):
    if model_name == "mlp":
        return MLP(key=key)
    return ConvNet(variant=model_name, key=key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    check_output_dir(cfg["output_dir"])
    print(f"Config: {cfg}")

    key = jr.key(cfg["seed"])
    model_name = cfg.get("model", "mlp")

    # Load data
    if model_name == "mlp":
        data = load_mnist(cfg["data_dir"])
    else:
        data = load_cifar10(cfg["data_dir"])
    train_data = (data["x_train"], data["y_train"])
    test_data = (data["x_test"], data["y_test"])

    # Load trained baseline and initial params
    baseline_dir = Path(cfg["baseline_dir"])
    skeleton = _model_factory(model_name, jr.key(0))
    trained_model = load_checkpoint(baseline_dir / "model_trained.eqx", skeleton)
    initial_params = load_checkpoint(baseline_dir / "model_init.eqx", skeleton)

    # Build optimizer once to avoid JIT retracing
    optimizer = build_optimizer(
        optimizer_name=cfg.get("optimizer", "adam"),
        lr=cfg["lr"],
        momentum=cfg.get("momentum", 0.9),
        weight_decay=cfg.get("weight_decay", 0.0),
    )

    output_dir = Path(cfg["output_dir"])
    all_results = []

    for frac in cfg["prune_fractions"]:
        print(f"\n{'=' * 60}")
        print(f"One-shot pruning: {frac * 100:.0f}%")
        print(f"{'=' * 60}")

        key, ticket_key, reinit_key, reinit_model_key = jr.split(key, 4)

        start = time.time()
        result = one_shot_prune(
            trained_model=trained_model,
            initial_params=initial_params,
            prune_fraction=frac,
            train_data=train_data,
            test_data=test_data,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            optimizer=optimizer,
            key=ticket_key,
        )
        elapsed = time.time() - start

        ticket_acc = result["history"][-1]["test_accuracy"]
        print(f"Winning ticket accuracy: {ticket_acc:.4f} ({elapsed:.1f}s)")

        # Random re-init baseline
        print(f"\nRandom re-init baseline at {frac * 100:.0f}% sparsity:")
        reinit_result = random_reinit_baseline(
            mask=result["mask"],
            model_factory=partial(_model_factory, model_name),
            model_key=reinit_model_key,
            train_data=train_data,
            test_data=test_data,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            optimizer=optimizer,
            key=reinit_key,
        )
        reinit_acc = reinit_result["history"][-1]["test_accuracy"]
        print(f"Random re-init accuracy: {reinit_acc:.4f}")

        # Save results
        frac_dir = output_dir / f"prune_{int(frac * 100)}"
        save_checkpoint(frac_dir / "winning_ticket.eqx", result["model"])
        save_metrics(frac_dir / "ticket_metrics.json", result["history"])
        save_metrics(frac_dir / "reinit_metrics.json", reinit_result["history"])

        all_results.append(
            {
                "prune_fraction": frac,
                "sparsity": result["sparsity"],
                "ticket_accuracy": ticket_acc,
                "reinit_accuracy": reinit_acc,
            }
        )

    # Summary
    print(f"\n{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
    for r in all_results:
        print(
            f"Prune {r['prune_fraction'] * 100:4.0f}% | "
            f"sparsity {r['sparsity'] * 100:5.1f}% | "
            f"ticket {r['ticket_accuracy']:.4f} | "
            f"reinit {r['reinit_accuracy']:.4f}"
        )

    save_metrics(output_dir / "summary.json", all_results)


if __name__ == "__main__":
    main()
