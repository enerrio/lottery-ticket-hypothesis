import json
import sys
from pathlib import Path

import jax.random as jr
import plotly.graph_objects as go
import pytest
import yaml

from lth_jax.analysis.tickets import load_ticket
from lth_jax.pruning import iterative
from lth_jax.pruning.masks import count_nonzero
from lth_jax.utils.io import check_output_dir, save_metrics
from scripts import evaluate, make_plots, train


def test_experiment_summary_describes_trained_masks(tmp_path, monkeypatch):
    data = {
        "x_train": jr.normal(jr.key(1), (8, 784)),
        "y_train": jr.randint(jr.key(2), (8,), 0, 10),
        "x_test": jr.normal(jr.key(3), (5, 784)),
        "y_test": jr.randint(jr.key(4), (5,), 0, 10),
    }
    baseline = tmp_path / "baseline"
    results = tmp_path / "experiments"
    cfg: dict = {
        "seed": 42,
        "epochs": 1,
        "batch_size": 4,
        "lr": 0.001,
        "output_dir": str(baseline),
        "rewind_iterations": [0, 1],
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(path)])
    monkeypatch.setattr(train, "_load_data", lambda cfg: data)
    train.main()
    expected_acc = json.loads((baseline / "metrics.json").read_text())[-1][
        "test_accuracy"
    ]
    # Baseline comparisons must use the current evaluator, even for old checkpoints.
    save_metrics(baseline / "metrics.json", [{"test_accuracy": -1.0}])

    cfg.update(
        output_dir=str(results),
        baseline_dir=str(baseline),
        prune_fractions=[0.5],
        prune_fraction=0.2,
        rounds=2,
        capture_masks=True,
    )
    path.write_text(yaml.safe_dump(cfg))
    observed = []
    original = iterative.train

    def record_mask(**kwargs):
        observed.append(kwargs["mask"])
        return original(**kwargs)

    monkeypatch.setattr(iterative, "train", record_mask)
    monkeypatch.setattr(evaluate, "_load_data", lambda cfg: data)
    evaluate.main()
    summary = json.loads((results / "summary.json").read_text())[0]
    assert summary["schema_version"] == 2
    assert summary["baseline_accuracy"] == expected_acc
    assert summary["one_shot"][0]["reinit_accuracy"] is not None
    assert set(summary["rewind_results"]) == {"0", "1"}
    for k, run in summary["rewind_results"].items():
        folder = results / f"rewind_k{k}/masks"
        meta, ticket = load_ticket(folder / "prune_0.5.npz")
        assert meta["rewind"] == int(k)
        assert 1 - meta["active"] / meta["total"] == run["one_shot"][0]["sparsity"]
        first, second = run["iterative"]
        assert first["sparsity"] == 0
        assert first["mask_similarity"] is None
        assert second["sparsity"] == pytest.approx(0.2, abs=0.001)
        assert "layers[0].weight" in second["mask_similarity"]
        for row in run["iterative"]:
            mask = observed.pop(0)
            assert (row["active"], row["total"], row["sparsity"]) == count_nonzero(mask)
            meta, layers = load_ticket(folder / f"round_{row['round']}.npz")
            for i in (0, 2, 4):
                name = f"layers[{i}]"
                assert (layers[name].edges == mask.layers[i].weight).all()
                assert (layers[name].signs == ticket[name].signs).all()
            history = (
                results / f"rewind_k{k}/iterative/round_{row['round']}_metrics.json"
            )
            assert (
                row["test_accuracy"]
                == json.loads(history.read_text())[-1]["test_accuracy"]
            )
    assert not observed


def test_training_curves_use_numeric_round_order(tmp_path, monkeypatch):
    for number in (9, 10, 12):
        save_metrics(
            tmp_path / "iterative" / f"round_{number}_metrics.json",
            [{"epoch": 1, "test_accuracy": number / 100, "train_loss": 1.0}],
        )
    figures = []
    monkeypatch.setattr(go.Figure, "write_html", lambda fig, path: figures.append(fig))
    make_plots.plot_training_curves({}, tmp_path, tmp_path / "plots")
    accuracy = figures[0].data[1]
    assert accuracy.name == "Iterative (round 12)"
    assert list(accuracy.y) == [0.12]


def test_missing_rewind_fails_before_experiments(tmp_path):
    (tmp_path / "model_init.eqx").touch()
    with pytest.raises(FileNotFoundError, match="k=100"):
        evaluate._rewind_paths(tmp_path, [100])


def test_archive_is_protected():
    with pytest.raises(ValueError, match="blog-v1"):
        check_output_dir("runs/../outputs/mnist/mlp/plots")
    for path in Path("configs").rglob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        if "output_dir" in cfg:
            check_output_dir(cfg["output_dir"])
