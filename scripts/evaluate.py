"""Run one-shot and iterative pruning experiments and save results.

Supports multiple rewind checkpoints (k values) for learning rate rewinding
comparisons. For each k, runs the full pruning suite and saves results to
a separate subdirectory.
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.random as jr
import optax
import yaml

from lth_jax.data.cifar10 import load_cifar10
from lth_jax.data.mnist import load_mnist
from lth_jax.models.convnet import ConvNet
from lth_jax.models.mlp import MLP
from lth_jax.pruning.iterative import iterative_prune
from lth_jax.pruning.one_shot import one_shot_prune, random_reinit_baseline
from lth_jax.training.optim import build_optimizer
from lth_jax.utils.io import load_checkpoint, save_metrics


def _model_factory(model_name: str, key: jax.Array) -> eqx.Module:
    if model_name == "mlp":
        return MLP(key=key)
    else:
        return ConvNet(variant=model_name, key=key)


def _load_data(cfg: dict) -> dict:
    model_name = cfg.get("model", "mlp")
    if model_name == "mlp":
        return load_mnist(cfg["data_dir"])
    else:
        return load_cifar10(cfg["data_dir"])


def run_one_shot(
    trained_model: eqx.Module,
    initial_params: eqx.Module,
    train_data: tuple,
    test_data: tuple,
    cfg: dict,
    optimizer: optax.GradientTransformation,
    key: jax.Array,
    eval_every_epochs: int = 1,
    include_random_reinit: bool = True,
) -> list[dict]:
    """Run one-shot pruning at multiple sparsity levels."""
    results = []
    model_name = cfg.get("model", "mlp")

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
            eval_every_epochs=eval_every_epochs,
        )
        elapsed = time.time() - start
        ticket_acc = result["history"][-1]["test_accuracy"]
        print(f"Winning ticket accuracy: {ticket_acc:.4f} ({elapsed:.1f}s)")

        reinit_result = None
        reinit_acc = None
        if include_random_reinit:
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
                eval_every_epochs=eval_every_epochs,
            )
            reinit_acc = reinit_result["history"][-1]["test_accuracy"]
            print(f"Random re-init accuracy: {reinit_acc:.4f}")
        else:
            print(f"\nSkipping random re-init baseline at {frac * 100:.0f}% sparsity")

        results.append(
            {
                "prune_fraction": frac,
                "sparsity": result["sparsity"],
                "ticket_accuracy": ticket_acc,
                "reinit_accuracy": reinit_acc,
                "ticket_history": result["history"],
                "reinit_history": reinit_result["history"] if reinit_result else None,
            }
        )

    return results


def run_iterative(
    initial_params: eqx.Module,
    train_data: tuple,
    test_data: tuple,
    cfg: dict,
    optimizer: optax.GradientTransformation,
    key: jax.Array,
    eval_every_epochs: int = 1,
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
        optimizer=optimizer,
        key=key,
        eval_every_epochs=eval_every_epochs,
    )

    return results


def run_for_rewind_k(
    k: int,
    trained_model: eqx.Module,
    initial_params: eqx.Module,
    train_data: tuple,
    test_data: tuple,
    cfg: dict,
    optimizer: optax.GradientTransformation,
    key: jax.Array,
    eval_every_epochs: int = 1,
    include_random_reinit: bool = True,
) -> dict:
    """Run the full pruning suite for a single rewind checkpoint k."""
    print(f"\n{'#' * 60}")
    print(f"  REWIND k={k}")
    print(f"{'#' * 60}")

    key, os_key, it_key = jr.split(key, 3)

    one_shot_results = run_one_shot(
        trained_model,
        initial_params,
        train_data,
        test_data,
        cfg,
        optimizer,
        os_key,
        eval_every_epochs=eval_every_epochs,
        include_random_reinit=include_random_reinit,
    )

    iterative_results = run_iterative(
        initial_params,
        train_data,
        test_data,
        cfg,
        optimizer,
        it_key,
        eval_every_epochs=eval_every_epochs,
    )

    return {
        "one_shot": one_shot_results,
        "iterative": iterative_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"Config: {cfg}")
    key = jr.key(cfg["seed"])

    # Load data
    data = _load_data(cfg)
    train_data = (data["x_train"], data["y_train"])
    test_data = (data["x_test"], data["y_test"])

    # Load baseline
    model_name = cfg.get("model", "mlp")
    baseline_dir = Path(cfg["baseline_dir"])
    skeleton = _model_factory(model_name, jr.key(0))
    trained_model = load_checkpoint(baseline_dir / "model_trained.eqx", skeleton)

    # Load baseline accuracy
    with open(baseline_dir / "metrics.json") as f:
        baseline_metrics = json.load(f)
    baseline_acc = baseline_metrics[-1]["test_accuracy"]
    print(f"Dense baseline accuracy: {baseline_acc:.4f}")

    output_dir = Path(cfg["output_dir"])

    # Build the optimizer once so all runs share the same JIT-compiled train_step
    optimizer = build_optimizer(
        optimizer_name=cfg.get("optimizer", "adam"),
        lr=cfg["lr"],
        momentum=cfg.get("momentum", 0.9),
        weight_decay=cfg.get("weight_decay", 0.0),
    )

    # Determine rewind k values
    rewind_iterations = cfg.get("rewind_iterations", [0])
    if 0 not in rewind_iterations:
        rewind_iterations = [0, *rewind_iterations]

    # Run experiments for each k
    all_k_results: dict[int, dict] = {}
    full_history_k = set(cfg.get("full_history_rewind_iterations", rewind_iterations))
    random_reinit_k = set(cfg.get("random_reinit_rewind_iterations", [0]))
    sparse_eval_every_epochs = cfg.get("sparse_eval_every_epochs", cfg["epochs"])

    for k in rewind_iterations:
        key, k_key = jr.split(key)

        # Load the checkpoint for this k value
        k_path = baseline_dir / f"model_init_k{k}.eqx"
        if not k_path.exists():
            # Fall back to model_init.eqx for k=0
            if k == 0:
                k_path = baseline_dir / "model_init.eqx"
            else:
                print(f"  [skipping k={k}: {k_path} not found]")
                continue

        initial_params = load_checkpoint(k_path, skeleton)
        keep_full_history = k in full_history_k
        results = run_for_rewind_k(
            k,
            trained_model,
            initial_params,
            train_data,
            test_data,
            cfg,
            optimizer,
            k_key,
            eval_every_epochs=1 if keep_full_history else sparse_eval_every_epochs,
            include_random_reinit=k in random_reinit_k,
        )
        all_k_results[k] = results

        # Save per-k results
        k_dir = output_dir / f"rewind_k{k}"
        for r in results["one_shot"]:
            if keep_full_history:
                frac_dir = (
                    k_dir / "one_shot" / f"prune_{int(r['prune_fraction'] * 100)}"
                )
                save_metrics(frac_dir / "ticket_metrics.json", r["ticket_history"])
                if r["reinit_history"] is not None:
                    save_metrics(frac_dir / "reinit_metrics.json", r["reinit_history"])
        if keep_full_history:
            for r in results["iterative"]:
                save_metrics(
                    k_dir / "iterative" / f"round_{r['round']}_metrics.json",
                    r["history"],
                )

    # Build combined summary
    summary = {
        "baseline_accuracy": baseline_acc,
        "rewind_results": {},
    }
    for k, results in all_k_results.items():
        summary["rewind_results"][str(k)] = {
            "one_shot": [
                {
                    "prune_fraction": r["prune_fraction"],
                    "sparsity": r["sparsity"],
                    "ticket_accuracy": r["ticket_accuracy"],
                    "reinit_accuracy": r["reinit_accuracy"],
                }
                for r in results["one_shot"]
            ],
            "iterative": [
                {
                    "round": r["round"],
                    "sparsity": r["sparsity"],
                    "test_accuracy": r["test_accuracy"],
                }
                for r in results["iterative"]
            ],
        }

    # Backwards compat: also include k=0 results at top level
    if "0" in summary["rewind_results"]:
        summary["one_shot"] = summary["rewind_results"]["0"]["one_shot"]
        summary["iterative"] = summary["rewind_results"]["0"]["iterative"]

    save_metrics(output_dir / "summary.json", [summary])

    # Print summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Dense baseline: {baseline_acc:.4f}")

    for k, results in sorted(all_k_results.items()):
        print(f"\n--- Rewind k={k} ---")
        print("One-shot:")
        for r in results["one_shot"]:
            print(
                f"  {r['sparsity'] * 100:5.1f}% sparse | "
                f"ticket {r['ticket_accuracy']:.4f} | "
                f"reinit {r['reinit_accuracy']:.4f}"
            )
        print("Iterative:")
        for r in results["iterative"]:
            print(
                f"  Round {r['round']}: {r['sparsity'] * 100:5.1f}% sparse | "
                f"acc {r['test_accuracy']:.4f}"
            )


if __name__ == "__main__":
    main()
