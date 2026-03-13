"""Run one-shot and iterative pruning experiments and save results."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.random as jr
import yaml

from lth_jax.data.mnist import load_mnist
from lth_jax.models.mlp import MLP
from lth_jax.pruning.iterative import iterative_prune
from lth_jax.pruning.one_shot import one_shot_prune, random_reinit_baseline
from lth_jax.utils.io import load_checkpoint, save_metrics


def run_one_shot(
    trained_model: MLP,
    initial_params: MLP,
    train_data: tuple,
    test_data: tuple,
    cfg: dict,
    key: jax.Array,
) -> list[dict]:
    """Run one-shot pruning at multiple sparsity levels."""
    results = []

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
            lr=cfg["lr"],
            key=ticket_key,
        )
        elapsed = time.time() - start
        ticket_acc = result["history"][-1]["test_accuracy"]
        print(f"Winning ticket accuracy: {ticket_acc:.4f} ({elapsed:.1f}s)")

        print(f"\nRandom re-init baseline at {frac * 100:.0f}% sparsity:")
        reinit_result = random_reinit_baseline(
            mask=result["mask"],
            model_key=reinit_model_key,
            train_data=train_data,
            test_data=test_data,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            key=reinit_key,
        )
        reinit_acc = reinit_result["history"][-1]["test_accuracy"]
        print(f"Random re-init accuracy: {reinit_acc:.4f}")

        # Save per-fraction results
        frac_dir = Path(cfg["output_dir"]) / "one_shot" / f"prune_{int(frac * 100)}"
        save_metrics(frac_dir / "ticket_metrics.json", result["history"])
        save_metrics(frac_dir / "reinit_metrics.json", reinit_result["history"])

        results.append(
            {
                "prune_fraction": frac,
                "sparsity": result["sparsity"],
                "ticket_accuracy": ticket_acc,
                "reinit_accuracy": reinit_acc,
                "ticket_history": result["history"],
                "reinit_history": reinit_result["history"],
            }
        )

    return results


def run_iterative(
    initial_params: MLP,
    train_data: tuple,
    test_data: tuple,
    cfg: dict,
    key: jax.Array,
) -> list[dict]:
    """Run iterative pruning."""
    print(f"\n{'=' * 60}")
    print(
        f"Iterative pruning: {cfg['rounds']} rounds, "
        f"{cfg['prune_fraction'] * 100:.0f}% per round"
    )
    print(f"{'=' * 60}")

    results = iterative_prune(
        initial_params=initial_params,
        train_data=train_data,
        test_data=test_data,
        rounds=cfg["rounds"],
        prune_fraction=cfg["prune_fraction"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["lr"],
        key=key,
    )

    # Save per-round results
    iter_dir = Path(cfg["output_dir"]) / "iterative"
    for r in results:
        save_metrics(iter_dir / f"round_{r['round']}_metrics.json", r["history"])

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"Config: {cfg}")
    key = jr.key(cfg["seed"])

    # Load data
    data = load_mnist(cfg["data_dir"])
    train_data = (data["x_train"], data["y_train"])
    test_data = (data["x_test"], data["y_test"])

    # Load baseline
    baseline_dir = Path(cfg["baseline_dir"])
    skeleton = MLP(key=jr.key(0))
    trained_model = load_checkpoint(baseline_dir / "model_trained.eqx", skeleton)
    initial_params = load_checkpoint(baseline_dir / "model_init.eqx", skeleton)

    # Load baseline accuracy
    with open(baseline_dir / "metrics.json") as f:
        baseline_metrics = json.load(f)
    baseline_acc = baseline_metrics[-1]["test_accuracy"]
    print(f"Dense baseline accuracy: {baseline_acc:.4f}")

    output_dir = Path(cfg["output_dir"])

    # Run experiments
    key, os_key, it_key = jr.split(key, 3)

    one_shot_results = run_one_shot(
        trained_model,
        initial_params,
        train_data,
        test_data,
        cfg,
        os_key,
    )

    iterative_results = run_iterative(
        initial_params,
        train_data,
        test_data,
        cfg,
        it_key,
    )

    # Save combined summary (strip history for the summary file)
    summary = {
        "baseline_accuracy": baseline_acc,
        "one_shot": [
            {
                "prune_fraction": r["prune_fraction"],
                "sparsity": r["sparsity"],
                "ticket_accuracy": r["ticket_accuracy"],
                "reinit_accuracy": r["reinit_accuracy"],
            }
            for r in one_shot_results
        ],
        "iterative": [
            {
                "round": r["round"],
                "sparsity": r["sparsity"],
                "test_accuracy": r["test_accuracy"],
            }
            for r in iterative_results
        ],
    }
    save_metrics(output_dir / "summary.json", [summary])

    # Print summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Dense baseline: {baseline_acc:.4f}")
    print("\nOne-shot:")
    for r in one_shot_results:
        print(
            f"  {r['sparsity'] * 100:5.1f}% sparse | "
            f"ticket {r['ticket_accuracy']:.4f} | "
            f"reinit {r['reinit_accuracy']:.4f}"
        )
    print("\nIterative:")
    for r in iterative_results:
        print(
            f"  Round {r['round']}: {r['sparsity'] * 100:5.1f}% sparse | "
            f"acc {r['test_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()
