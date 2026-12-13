"""Generate plots from experiment results."""

import argparse
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lth_jax.utils.io import check_output_dir


def load_json(path: Path) -> dict | list:
    with open(path) as f:
        return json.load(f)


def plot_accuracy_vs_sparsity(summary: dict, output_dir: Path) -> None:
    """The money plot: accuracy vs sparsity for all methods.

    Uses k=0 (θ_0 rewinding) results for backwards compatibility.
    """
    fig = go.Figure()

    baseline_acc = summary["baseline_accuracy"]

    # Dense baseline (horizontal line)
    fig.add_hline(
        y=baseline_acc,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Dense baseline ({baseline_acc:.4f})",
        annotation_position="top left",
    )

    # Get k=0 results (top-level or from rewind_results)
    if "one_shot" in summary:
        one_shot = summary["one_shot"]
        iterative = summary["iterative"]
    elif "rewind_results" in summary and "0" in summary["rewind_results"]:
        one_shot = summary["rewind_results"]["0"]["one_shot"]
        iterative = summary["rewind_results"]["0"]["iterative"]
    else:
        print("  No k=0 results found, skipping accuracy_vs_sparsity plot")
        return

    # One-shot winning tickets
    os_sparsities = [r["sparsity"] * 100 for r in one_shot]
    os_ticket_accs = [r["ticket_accuracy"] for r in one_shot]
    reinit_points = [
        (r["sparsity"] * 100, r["reinit_accuracy"])
        for r in one_shot
        if r["reinit_accuracy"] is not None
    ]

    fig.add_trace(
        go.Scatter(
            x=os_sparsities,
            y=os_ticket_accs,
            mode="lines+markers",
            name="One-shot (winning ticket)",
            marker=dict(size=10),
            line=dict(color="blue"),
        )
    )

    if reinit_points:
        fig.add_trace(
            go.Scatter(
                x=[x for x, _ in reinit_points],
                y=[y for _, y in reinit_points],
                mode="lines+markers",
                name="One-shot (random re-init)",
                marker=dict(size=10, symbol="x"),
                line=dict(color="red", dash="dot"),
            )
        )

    # Iterative winning tickets
    it_sparsities = [r["sparsity"] * 100 for r in iterative]
    it_accs = [r["test_accuracy"] for r in iterative]

    fig.add_trace(
        go.Scatter(
            x=it_sparsities,
            y=it_accs,
            mode="lines+markers",
            name="Iterative pruning",
            marker=dict(size=10, symbol="diamond"),
            line=dict(color="green"),
        )
    )

    fig.update_layout(
        title=dict(text="Lottery Ticket Hypothesis: Accuracy vs Sparsity", x=0.5),
        xaxis_title="Sparsity (%)",
        yaxis_title="Test Accuracy",
        legend=dict(x=0.01, y=0.01, bgcolor="rgba(255,255,255,0.8)"),
        template="plotly_white",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_dir / "accuracy_vs_sparsity.html"))
    print(f"Saved accuracy_vs_sparsity plot to {output_dir}")


def plot_training_curves(summary: dict, experiment_dir: Path, output_dir: Path) -> None:
    """Training curves (loss, accuracy, grad norm) for dense vs winning tickets."""
    fig = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=("Training Loss", "Test Accuracy", "Gradient Norm"),
    )

    # Dense baseline — sibling baseline/ dir
    baseline_dir = experiment_dir.parent / "baseline"
    if (baseline_dir / "metrics.json").exists():
        baseline_history = load_json(baseline_dir / "metrics.json")
        epochs = [r["epoch"] for r in baseline_history]
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[r["train_loss"] for r in baseline_history],
                name="Dense",
                legendgroup="Dense",
                line=dict(color="black", dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[r["test_accuracy"] for r in baseline_history],
                name="Dense",
                legendgroup="Dense",
                line=dict(color="black", dash="dash"),
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        if "grad_norm" in baseline_history[0]:
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["grad_norm"] for r in baseline_history],
                    name="Dense",
                    legendgroup="Dense",
                    line=dict(color="black", dash="dash"),
                    showlegend=False,
                ),
                row=3,
                col=1,
            )

    # One-shot tickets (from k=0 / rewind_k0 dir)
    os_dir = experiment_dir / "one_shot"
    if not os_dir.exists():
        os_dir = experiment_dir / "rewind_k0" / "one_shot"

    if os_dir.exists():
        colors = ["blue", "orange", "purple"]
        for i, frac_dir in enumerate(sorted(os_dir.iterdir())):
            ticket_path = frac_dir / "ticket_metrics.json"
            if not ticket_path.exists():
                continue
            history = load_json(ticket_path)
            pct = frac_dir.name.replace("prune_", "")
            epochs = [r["epoch"] for r in history]
            color = colors[i % len(colors)]
            trace_name = f"One-shot {pct}%"
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["train_loss"] for r in history],
                    name=trace_name,
                    legendgroup=trace_name,
                    line=dict(color=color),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["test_accuracy"] for r in history],
                    name=trace_name,
                    legendgroup=trace_name,
                    line=dict(color=color),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
            if "grad_norm" in history[0]:
                fig.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=[r["grad_norm"] for r in history],
                        name=trace_name,
                        legendgroup=trace_name,
                        line=dict(color=color),
                        showlegend=False,
                    ),
                    row=3,
                    col=1,
                )

    # Iterative (last round)
    iter_dir = experiment_dir / "iterative"
    if not iter_dir.exists():
        iter_dir = experiment_dir / "rewind_k0" / "iterative"

    if iter_dir.exists():
        round_files = {
            int(path.stem.split("_")[1]): path
            for path in iter_dir.glob("round_*_metrics.json")
        }
        if round_files:
            last_number = max(round_files)
            last_round = load_json(round_files[last_number])
            epochs = [r["epoch"] for r in last_round]
            trace_name = f"Iterative (round {last_number})"
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["train_loss"] for r in last_round],
                    name=trace_name,
                    legendgroup=trace_name,
                    line=dict(color="green"),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["test_accuracy"] for r in last_round],
                    name=trace_name,
                    legendgroup=trace_name,
                    line=dict(color="green"),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
            if "grad_norm" in last_round[0]:
                fig.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=[r["grad_norm"] for r in last_round],
                        name=trace_name,
                        legendgroup=trace_name,
                        line=dict(color="green"),
                        showlegend=False,
                    ),
                    row=3,
                    col=1,
                )

    fig.update_layout(
        title=dict(text="Training Curves: Dense vs Winning Tickets", x=0.5),
        template="plotly_white",
    )
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=2, col=1)
    fig.update_xaxes(title_text="Epoch", row=3, col=1)
    fig.update_yaxes(title_text="Loss", type="log", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy", row=2, col=1)
    fig.update_yaxes(title_text="Grad Norm", type="log", row=3, col=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_dir / "training_curves.html"))
    print(f"Saved training_curves plot to {output_dir}")


def plot_rewind_comparison(summary: dict, output_dir: Path) -> None:
    """Compare iterative pruning accuracy across rewind checkpoints (k values).

    For each k value, plots accuracy vs sparsity from iterative pruning.
    This is the key plot for evaluating weight rewinding.
    """
    rewind_results = summary.get("rewind_results", {})
    if len(rewind_results) < 2:
        print("  Only one k value found, skipping rewind comparison plot")
        return

    fig = go.Figure()

    baseline_acc = summary["baseline_accuracy"]
    fig.add_hline(
        y=baseline_acc,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Dense baseline ({baseline_acc:.4f})",
        annotation_position="top left",
    )

    colors = ["blue", "green", "orange", "red", "purple", "brown"]

    for i, (k_str, results) in enumerate(
        sorted(rewind_results.items(), key=lambda x: int(x[0]))
    ):
        k = int(k_str)
        iterative = results.get("iterative", [])
        if not iterative:
            continue

        sparsities = [r["sparsity"] * 100 for r in iterative]
        accs = [r["test_accuracy"] for r in iterative]
        label = "θ₀ (k=0)" if k == 0 else f"k={k}"
        color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter(
                x=sparsities,
                y=accs,
                mode="lines+markers",
                name=label,
                marker=dict(size=8),
                line=dict(color=color),
            )
        )

    fig.update_layout(
        title=dict(
            text="Weight Rewinding — Iterative Pruning by Rewind Point",
            x=0.5,
        ),
        xaxis_title="Sparsity (%)",
        yaxis_title="Test Accuracy",
        legend=dict(x=0.01, y=0.01, bgcolor="rgba(255,255,255,0.8)"),
        template="plotly_white",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_dir / "rewind_comparison.html"))
    print(f"Saved rewind_comparison plot to {output_dir}")


def plot_rewind_one_shot_comparison(summary: dict, output_dir: Path) -> None:
    """Compare one-shot pruning accuracy across rewind checkpoints.

    Shows ticket accuracy vs sparsity for each k, so you can see at which
    sparsity levels rewinding to a later iteration helps.
    """
    rewind_results = summary.get("rewind_results", {})
    if len(rewind_results) < 2:
        return

    # Check that one_shot data exists
    has_one_shot = any(len(r.get("one_shot", [])) > 0 for r in rewind_results.values())
    if not has_one_shot:
        return

    fig = go.Figure()

    baseline_acc = summary["baseline_accuracy"]
    fig.add_hline(
        y=baseline_acc,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Dense baseline ({baseline_acc:.4f})",
        annotation_position="top left",
    )

    colors = ["blue", "green", "orange", "red", "purple", "brown"]

    for i, (k_str, results) in enumerate(
        sorted(rewind_results.items(), key=lambda x: int(x[0]))
    ):
        k = int(k_str)
        one_shot = results.get("one_shot", [])
        if not one_shot:
            continue

        sparsities = [r["sparsity"] * 100 for r in one_shot]
        accs = [r["ticket_accuracy"] for r in one_shot]
        label = "θ₀ (k=0)" if k == 0 else f"k={k}"
        color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter(
                x=sparsities,
                y=accs,
                mode="lines+markers",
                name=label,
                marker=dict(size=8),
                line=dict(color=color),
            )
        )

    fig.update_layout(
        title=dict(
            text="Weight Rewinding — One-Shot Pruning by Rewind Point",
            x=0.5,
        ),
        xaxis_title="Sparsity (%)",
        yaxis_title="Test Accuracy",
        legend=dict(x=0.01, y=0.01, bgcolor="rgba(255,255,255,0.8)"),
        template="plotly_white",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_dir / "rewind_one_shot_comparison.html"))
    print(f"Saved rewind_one_shot_comparison plot to {output_dir}")


def plot_data_efficiency(summary: dict, output_dir: Path) -> None:
    """Test accuracy vs training data fraction for dense and winning tickets.

    Shows whether winning tickets generalize better from less data.
    """
    data_eff = summary.get("data_efficiency")
    if not data_eff:
        print("  No data efficiency results found, skipping plot")
        return

    fig = go.Figure()

    # Dense baseline on full data (horizontal reference)
    baseline_acc = summary["baseline_accuracy"]
    fig.add_hline(
        y=baseline_acc,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Dense baseline, full data ({baseline_acc:.4f})",
        annotation_position="top left",
    )

    fractions = [r["data_fraction"] for r in data_eff]
    fractions_pct = [f * 100 for f in fractions]

    # Dense on subsampled data
    dense_accs = [r["dense_accuracy"] for r in data_eff]
    fig.add_trace(
        go.Scatter(
            x=fractions_pct,
            y=dense_accs,
            mode="lines+markers",
            name="Dense",
            marker=dict(size=10),
            line=dict(color="black"),
        )
    )

    # Winning tickets
    n_tickets = len(data_eff[0]["tickets"])
    colors = ["blue", "green", "orange", "red", "purple"]
    for i in range(n_tickets):
        accs = [r["tickets"][i]["test_accuracy"] for r in data_eff]
        sparsity = data_eff[0]["tickets"][i]["actual_sparsity"]
        fig.add_trace(
            go.Scatter(
                x=fractions_pct,
                y=accs,
                mode="lines+markers",
                name=f"Ticket ({sparsity * 100:.0f}% sparse)",
                marker=dict(size=10),
                line=dict(color=colors[i % len(colors)]),
            )
        )

    fig.update_layout(
        title=dict(text="Data Efficiency: Accuracy vs Training Data Fraction", x=0.5),
        xaxis_title="Training Data (%)",
        yaxis_title="Test Accuracy",
        legend=dict(x=0.01, y=0.01, bgcolor="rgba(255,255,255,0.8)"),
        template="plotly_white",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_dir / "data_efficiency.html"))
    print(f"Saved data_efficiency plot to {output_dir}")


def plot_mask_similarity(summary: dict, output_dir: Path) -> None:
    """Weight magnitude rank correlation across iterative pruning rounds.

    Round 1 has no data (no previous round to compare to).
    Uses k=0 iterative results.
    """
    if "one_shot" in summary:
        iterative = summary.get("iterative", [])
    elif "rewind_results" in summary and "0" in summary["rewind_results"]:
        iterative = summary["rewind_results"]["0"].get("iterative", [])
    else:
        print("  No k=0 iterative results found, skipping mask_similarity plot")
        return

    # Filter to rounds that have mask_similarity data (round 1 will be None)
    rounds_with_data = [r for r in iterative if r.get("mask_similarity") is not None]
    if not rounds_with_data:
        print("  No mask similarity data found, skipping plot")
        return

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "Overall Weight Rank Correlation",
            "Per-Layer Weight Rank Correlation",
        ),
        vertical_spacing=0.15,
    )

    rounds = [r["round"] for r in rounds_with_data]
    overall_corrs = [r["mask_similarity"]["overall"] for r in rounds_with_data]

    fig.add_trace(
        go.Scatter(
            x=rounds,
            y=overall_corrs,
            mode="lines+markers",
            name="Overall",
            marker=dict(size=10),
            line=dict(color="blue", width=2),
        ),
        row=1,
        col=1,
    )

    # Per-layer breakdown (skip 'overall' key)
    layer_keys = [k for k in rounds_with_data[0]["mask_similarity"] if k != "overall"]
    weight_keys = [k for k in layer_keys if "weight" in k]

    colors = [
        "blue",
        "green",
        "orange",
        "red",
        "purple",
        "brown",
        "pink",
        "gray",
        "cyan",
        "magenta",
    ]
    for i, layer_key in enumerate(weight_keys):
        corrs = [r["mask_similarity"].get(layer_key) for r in rounds_with_data]
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=rounds,
                y=corrs,
                mode="lines+markers",
                name=layer_key,
                marker=dict(size=6),
                line=dict(color=color),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        title=dict(
            text="Weight Rank Stability Across Pruning Rounds",
            x=0.5,
        ),
        template="plotly_white",
    )
    fig.update_xaxes(title_text="Pruning Round", row=1, col=1)
    fig.update_xaxes(title_text="Pruning Round", row=2, col=1)
    fig.update_yaxes(title_text="Spearman Rank Correlation", row=1, col=1)
    fig.update_yaxes(title_text="Spearman Rank Correlation", row=2, col=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_dir / "mask_similarity.html"))
    print(f"Saved mask_similarity plot to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=str,
        default="runs/mnist/mlp/experiments",
        help="Directory with experiment results (containing summary.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/mnist/mlp/plots",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    check_output_dir(output_dir)

    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        parser.error(f"No summary at {summary_path}. Run scripts/evaluate.py first.")

    summary_data = load_json(summary_path)
    # summary.json is a list with one dict
    summary = summary_data[0] if isinstance(summary_data, list) else summary_data
    if summary.get("schema_version") != 2:
        parser.error("Expected a v2 summary. Use blog-v1 for archived experiments.")

    plot_accuracy_vs_sparsity(summary, output_dir)
    plot_training_curves(summary, results_dir, output_dir)
    plot_rewind_comparison(summary, output_dir)
    plot_rewind_one_shot_comparison(summary, output_dir)
    plot_mask_similarity(summary, output_dir)
    plot_data_efficiency(summary, output_dir)
    print("Done!")


if __name__ == "__main__":
    main()
