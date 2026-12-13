import argparse
import time

import jax
import jax.random as jr

from lth_jax.config import Config
from lth_jax.data.cifar10 import load_cifar10
from lth_jax.data.mnist import load_mnist
from lth_jax.models.convnet import ConvNet
from lth_jax.models.mlp import MLP
from lth_jax.training.loops import train
from lth_jax.training.optim import create_optimizer_from_config
from lth_jax.utils.io import check_output_dir, save_checkpoint, save_metrics


def _load_data(cfg: Config) -> dict:
    if cfg.model == "mlp":
        return load_mnist(cfg.data_dir)
    else:
        return load_cifar10(cfg.data_dir)


def _create_model(cfg: Config, key: jax.Array):
    if cfg.model == "mlp":
        return MLP(key=key)
    else:
        return ConvNet(variant=cfg.model, key=key)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    check_output_dir(cfg.output_dir)
    print(f"Config: {cfg}")

    key = jr.key(cfg.seed)
    model_key, train_key = jr.split(key)

    # Load data
    print(f"Loading data from {cfg.data_dir}...")
    data = _load_data(cfg)
    print(
        f"Train: {data['x_train'].shape[0]:,} samples | "
        f"Test: {data['x_test'].shape[0]:,} samples"
    )

    # Create model and optimizer
    model = _create_model(cfg, model_key)
    optimizer, opt_state = create_optimizer_from_config(model, cfg)

    leaves = jax.tree.leaves(model)
    num_params = sum(leaf.size for leaf in leaves if hasattr(leaf, "size"))
    print(f"Model parameters: {num_params:,}")

    # Train
    print(f"Training for {cfg.epochs} epochs...")
    start = time.time()
    trained_model, history, checkpoints = train(
        model=model,
        optimizer=optimizer,
        opt_state=opt_state,
        train_data=(data["x_train"], data["y_train"]),
        test_data=(data["x_test"], data["y_test"]),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        key=train_key,
        rewind_iterations=cfg.rewind_iterations,
    )
    elapsed = time.time() - start
    print(f"Training complete in {elapsed / 60:.2f} minutes")

    # Save outputs
    print(f"Saving to {cfg.output_dir}...")
    save_checkpoint(f"{cfg.output_dir}/model_trained.eqx", trained_model)
    save_metrics(f"{cfg.output_dir}/metrics.json", history)

    # Save rewind checkpoints: model_init_k0.eqx, model_init_k500.eqx, etc.
    for k, ckpt in sorted(checkpoints.items()):
        save_checkpoint(f"{cfg.output_dir}/model_init_k{k}.eqx", ckpt.params)
        print(f"  saved checkpoint k={k}")

    # Backwards compat: also save model_init.eqx pointing to θ_0
    save_checkpoint(f"{cfg.output_dir}/model_init.eqx", checkpoints[0].params)

    final_acc = history[-1]["test_accuracy"]
    print(f"Final test accuracy: {final_acc:.4f}")


if __name__ == "__main__":
    main()
