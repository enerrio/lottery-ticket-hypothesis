"""Generate plots from experiment results."""

import argparse
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def load_json(path: Path) -> dict | list:
    with open(path) as f:
        return json.load(f)


def plot_accuracy_vs_sparsity(summary: dict, output_dir: Path) -> None:
    """The money plot: accuracy vs sparsity for all methods."""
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

    # One-shot winning tickets
    os_sparsities = [r["sparsity"] * 100 for r in summary["one_shot"]]
    os_ticket_accs = [r["ticket_accuracy"] for r in summary["one_shot"]]
    os_reinit_accs = [r["reinit_accuracy"] for r in summary["one_shot"]]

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

    fig.add_trace(
        go.Scatter(
            x=os_sparsities,
            y=os_reinit_accs,
            mode="lines+markers",
            name="One-shot (random re-init)",
            marker=dict(size=10, symbol="x"),
            line=dict(color="red", dash="dot"),
        )
    )

    # Iterative winning tickets
    it_sparsities = [r["sparsity"] * 100 for r in summary["iterative"]]
    it_accs = [r["test_accuracy"] for r in summary["iterative"]]

    fig.add_trace(
        go.Scatter(
            x=it_sparsities,
            y=it_accs,
            mode="lines+markers",
            name="Iterative (winning ticket)",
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
    """Training curves (loss and accuracy) for dense vs winning tickets."""
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("Training Loss", "Test Accuracy"),
    )

    # Dense baseline
    baseline_dir = experiment_dir.parent / "mnist_mlp"
    if (baseline_dir / "metrics.json").exists():
        baseline_history = load_json(baseline_dir / "metrics.json")
        epochs = [r["epoch"] for r in baseline_history]
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[r["train_loss"] for r in baseline_history],
                name="Dense",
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
                line=dict(color="black", dash="dash"),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    # One-shot tickets
    os_dir = experiment_dir / "one_shot"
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
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["train_loss"] for r in history],
                    name=f"One-shot {pct}%",
                    line=dict(color=color),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["test_accuracy"] for r in history],
                    name=f"One-shot {pct}%",
                    line=dict(color=color),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

    # Iterative (last round)
    iter_dir = experiment_dir / "iterative"
    if iter_dir.exists():
        round_files = sorted(iter_dir.glob("round_*_metrics.json"))
        if round_files:
            last_round = load_json(round_files[-1])
            total_rounds = len(round_files)
            epochs = [r["epoch"] for r in last_round]
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["train_loss"] for r in last_round],
                    name=f"Iterative (round {total_rounds}/{total_rounds})",
                    line=dict(color="green"),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=[r["test_accuracy"] for r in last_round],
                    name=f"Iterative (round {total_rounds}/{total_rounds})",
                    line=dict(color="green"),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

    fig.update_layout(
        title=dict(text="Training Curves: Dense vs Winning Tickets", x=0.5),
        template="plotly_white",
    )
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=2, col=1)
    fig.update_yaxes(title_text="Loss", type="log", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy", row=2, col=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_dir / "training_curves.html"))
    print(f"Saved training_curves plot to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=str,
        default="outputs/experiments",
        help="Directory with experiment results (containing summary.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/plots",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)

    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        print(f"No summary.json found at {summary_path}")
        print("Run scripts/evaluate.py first.")
        return

    summary_data = load_json(summary_path)
    # summary.json is a list with one dict
    summary = summary_data[0] if isinstance(summary_data, list) else summary_data

    plot_accuracy_vs_sparsity(summary, output_dir)
    plot_training_curves(summary, results_dir, output_dir)
    print("Done!")


if __name__ == "__main__":
    main()
