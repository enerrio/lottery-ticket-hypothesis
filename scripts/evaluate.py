"""Run one-shot and iterative pruning experiments and save results.

Supports multiple rewind checkpoints (k values) for weight rewinding
comparisons. For each k, runs the full pruning suite and saves results to
a separate subdirectory.
"""

import argparse
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.random as jr
import optax
import yaml

from lth_jax.analysis.tickets import save_ticket
from lth_jax.data.cifar10 import load_cifar10
from lth_jax.data.mnist import load_mnist
from lth_jax.data.subsample import stratified_subsample
from lth_jax.models.convnet import ConvNet
from lth_jax.models.mlp import MLP
from lth_jax.pruning.iterative import iterative_prune
from lth_jax.pruning.magnitude import magnitude_prune
from lth_jax.pruning.masks import count_nonzero, create_full_mask
from lth_jax.pruning.one_shot import one_shot_prune, random_reinit_baseline
from lth_jax.pruning.rewind import rewind
from lth_jax.training.loops import evaluate, train
from lth_jax.training.optim import build_optimizer, init_opt_state
from lth_jax.utils.io import check_output_dir, load_checkpoint, save_metrics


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
    capture=None,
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

        if capture is not None:
            capture(result["mask"], fraction=frac)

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
    capture=None,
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
        on_round=(lambda n, mask: capture(mask, round_number=n)) if capture else None,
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
    original_init: eqx.Module | None = None,
) -> dict:
    """Run the full pruning suite for a single rewind checkpoint k."""
    print(f"\n{'#' * 60}")
    print(f"  REWIND k={k}")
    print(f"{'#' * 60}")

    key, os_key, it_key = jr.split(key, 3)

    capture = None
    if original_init is not None:
        capture = partial(
            save_ticket,
            initial=original_init,
            seed=cfg["seed"],
            rewind=k,
            directory=Path(cfg["output_dir"]) / f"rewind_k{k}" / "masks",
        )

    one_shot_results = run_one_shot(
        trained_model,
        initial_params,
        train_data,
        test_data,
        cfg,
        optimizer,
        os_key,
        capture=capture,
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
        capture=capture,
        eval_every_epochs=eval_every_epochs,
    )

    return {
        "one_shot": one_shot_results,
        "iterative": iterative_results,
    }


def run_data_efficiency(
    trained_model: eqx.Module,
    initial_params: eqx.Module,
    train_data: tuple,
    test_data: tuple,
    cfg: dict,
    optimizer: optax.GradientTransformation,
    key: jax.Array,
) -> list[dict]:
    """Test winning ticket generalization on reduced training data.

    For each data fraction, trains:
    - Dense model from θ_0
    - Winning tickets at specified sparsity levels (masks from trained model)

    All models are evaluated on the full test set.
    """
    data_fractions = cfg.get("data_fractions", [])
    sparsity_levels = cfg.get("data_efficiency_sparsities", [])
    eval_every = cfg.get("sparse_eval_every_epochs", cfg["epochs"])

    if not data_fractions or not sparsity_levels:
        return []

    # Get masks at each sparsity level via one-shot magnitude pruning
    masks = {}
    for target_sparsity in sparsity_levels:
        full_mask = create_full_mask(trained_model)
        mask = magnitude_prune(trained_model, full_mask, target_sparsity)
        active, total, actual_sparsity = count_nonzero(mask)
        masks[target_sparsity] = mask
        print(
            f"Data efficiency mask: target {target_sparsity * 100:.0f}% → "
            f"actual {actual_sparsity * 100:.1f}% sparse "
            f"({active:,}/{total:,} params)"
        )

    results = []

    for frac in data_fractions:
        print(f"\n{'=' * 60}")
        print(f"Data efficiency: {frac * 100:.0f}% of training data")
        print(f"{'=' * 60}")

        key, subsample_key = jr.split(key)
        x_sub, y_sub = stratified_subsample(
            train_data[0], train_data[1], frac, subsample_key
        )
        sub_train_data = (x_sub, y_sub)
        print(f"  Subsampled: {x_sub.shape[0]} examples")

        frac_result: dict = {"data_fraction": frac, "n_train": int(x_sub.shape[0])}

        # Dense baseline on subsampled data
        key, dense_key = jr.split(key)
        opt_state = init_opt_state(optimizer, initial_params)
        _, dense_history, _ = train(
            model=initial_params,
            optimizer=optimizer,
            opt_state=opt_state,
            train_data=sub_train_data,
            test_data=test_data,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            key=dense_key,
            eval_every_epochs=eval_every,
        )
        frac_result["dense_accuracy"] = dense_history[-1]["test_accuracy"]
        print(f"  Dense: {frac_result['dense_accuracy']:.4f}")

        # Winning tickets on subsampled data
        ticket_results = []
        for target_sparsity in sparsity_levels:
            key, ticket_key = jr.split(key)
            mask = masks[target_sparsity]
            rewound = rewind(trained_model, initial_params, mask)
            opt_state = init_opt_state(optimizer, rewound)
            _, ticket_history, _ = train(
                model=rewound,
                optimizer=optimizer,
                opt_state=opt_state,
                train_data=sub_train_data,
                test_data=test_data,
                epochs=cfg["epochs"],
                batch_size=cfg["batch_size"],
                key=ticket_key,
                mask=mask,
                eval_every_epochs=eval_every,
            )
            _, _, actual_sparsity = count_nonzero(mask)
            acc = ticket_history[-1]["test_accuracy"]
            ticket_results.append(
                {
                    "target_sparsity": target_sparsity,
                    "actual_sparsity": actual_sparsity,
                    "test_accuracy": acc,
                }
            )
            print(f"  Ticket ({actual_sparsity * 100:.1f}% sparse): {acc:.4f}")

        frac_result["tickets"] = ticket_results
        results.append(frac_result)

    return results


def _rewind_paths(baseline_dir: Path, iterations: list[int]) -> dict[int, Path]:
    """Check all requested checkpoints before starting any pruning runs."""
    paths = {}
    for k in dict.fromkeys([0, *iterations]):
        path = baseline_dir / f"model_init_k{k}.eqx"
        if k == 0 and not path.is_file():
            path = baseline_dir / "model_init.eqx"
        if not path.is_file():
            raise FileNotFoundError(f"Missing rewind checkpoint for k={k} at {path}")
        paths[k] = path
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_dir = Path(cfg["output_dir"])
    check_output_dir(output_dir)
    baseline_dir = Path(cfg["baseline_dir"])
    checkpoints = _rewind_paths(baseline_dir, cfg.get("rewind_iterations", [0]))
    print(f"Config: {cfg}")
    key = jr.key(cfg["seed"])

    # Load data
    data = _load_data(cfg)
    train_data = (data["x_train"], data["y_train"])
    test_data = (data["x_test"], data["y_test"])

    # Load baseline
    model_name = cfg.get("model", "mlp")
    skeleton = _model_factory(model_name, jr.key(0))
    trained_model = load_checkpoint(baseline_dir / "model_trained.eqx", skeleton)

    # Score the dense checkpoint with the same metric as the sparse runs,
    # even when using weights saved with the historical batch averaging.
    baseline_acc = evaluate(trained_model, *test_data)["accuracy"]
    print(f"Dense baseline accuracy: {baseline_acc:.4f}")

    # Build the optimizer once so all runs share the same JIT-compiled train_step
    optimizer = build_optimizer(
        optimizer_name=cfg.get("optimizer", "adam"),
        lr=cfg["lr"],
        momentum=cfg.get("momentum", 0.9),
        weight_decay=cfg.get("weight_decay", 0.0),
    )

    # Run experiments for each k
    all_k_results: dict[int, dict] = {}
    full_history_k = set(cfg.get("full_history_rewind_iterations", checkpoints))
    random_reinit_k = set(cfg.get("random_reinit_rewind_iterations", [0]))
    sparse_eval_every_epochs = cfg.get("sparse_eval_every_epochs", cfg["epochs"])

    original_init = (
        load_checkpoint(checkpoints[0], skeleton) if cfg.get("capture_masks") else None
    )
    for k, k_path in checkpoints.items():
        key, k_key = jr.split(key)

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
            original_init=original_init,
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

    # Data efficiency experiments (if configured)
    data_efficiency_results = []
    if cfg.get("data_fractions") and cfg.get("data_efficiency_sparsities"):
        # Use θ_0 for data efficiency experiments
        initial_params_k0 = load_checkpoint(checkpoints[0], skeleton)

        key, de_key = jr.split(key)
        data_efficiency_results = run_data_efficiency(
            trained_model=trained_model,
            initial_params=initial_params_k0,
            train_data=train_data,
            test_data=test_data,
            cfg=cfg,
            optimizer=optimizer,
            key=de_key,
        )

    # Build combined summary
    summary: dict = {
        "schema_version": 2,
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
                    "active": r["active"],
                    "total": r["total"],
                    "sparsity": r["sparsity"],
                    "test_accuracy": r["test_accuracy"],
                    "mask_similarity": r.get("mask_similarity"),
                }
                for r in results["iterative"]
            ],
        }

    # Backwards compat: also include k=0 results at top level
    if "0" in summary["rewind_results"]:
        summary["one_shot"] = summary["rewind_results"]["0"]["one_shot"]
        summary["iterative"] = summary["rewind_results"]["0"]["iterative"]

    if data_efficiency_results:
        summary["data_efficiency"] = data_efficiency_results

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
            sparsity = r["sparsity"] * 100
            line = f"  {sparsity:5.1f}% sparse | ticket {r['ticket_accuracy']:.4f}"
            if r["reinit_accuracy"] is not None:
                line += f" | reinit {r['reinit_accuracy']:.4f}"
            print(line)
        print("Iterative:")
        for r in results["iterative"]:
            print(
                f"  Round {r['round']}: {r['sparsity'] * 100:5.1f}% sparse | "
                f"acc {r['test_accuracy']:.4f}"
            )

    if data_efficiency_results:
        print("\n--- Data Efficiency ---")
        for r in data_efficiency_results:
            frac = r["data_fraction"]
            print(f"  {frac * 100:.0f}% data ({r['n_train']} examples):")
            print(f"    Dense: {r['dense_accuracy']:.4f}")
            for t in r["tickets"]:
                print(
                    f"    Ticket ({t['actual_sparsity'] * 100:.1f}% sparse): "
                    f"{t['test_accuracy']:.4f}"
                )


if __name__ == "__main__":
    main()
