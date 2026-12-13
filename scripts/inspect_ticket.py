"""Compare trained masks or generate a matched shuffle, offline."""

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lth_jax.analysis.tickets import load_ticket, shuffle
from lth_jax.utils.io import check_output_dir


def describe(meta):
    stage = (
        f"round {meta['round']}"
        if meta["method"] == "iterative"
        else f"one-shot {meta['fraction']:.1%}"
    )
    return f"{stage} · seed {meta['seed']} · rewind {meta['rewind']}"


def compare(first: Path, second: Path | None, seed: int):
    meta, left = load_ticket(first)
    if second is None:
        right = shuffle(left, seed)
        other = {"shuffle_seed": seed}
        label = f"Shuffled edges · seed {seed}"
    else:
        other, right = load_ticket(second)
        label = describe(other)
    if left.keys() != right.keys() or any(
        left[p].edges.shape != right[p].edges.shape for p in left
    ):
        raise ValueError("Compare masks with matching layer paths and weight shapes")

    labels = [f"A · {describe(meta)}", f"B · {label}"]
    stats = [
        {p: layer.measures() for p, layer in layers.items()} for layers in (left, right)
    ]
    titles = []
    for p in left:
        for name, values in zip(labels, stats, strict=True):
            m = values[p]
            titles.append(
                f"<b>{p}</b> · {name}<br>{m['edges']:,} edges · "
                f"{m['biases']:,} biases · {m['positive']:,} + / "
                f"{m['negative']:,} − / {m['zero']:,} zero"
            )
        titles.extend(["Fan-in by output", "Fan-out by input"])
    fig = make_subplots(
        rows=2 * len(left),
        cols=2,
        subplot_titles=titles,
        row_heights=[320, 160] * len(left),
        vertical_spacing=0.19 / len(left),
    )
    for i, p in enumerate(left):
        row = 2 * i + 1
        for col, layers in enumerate((left, right), 1):
            layer = layers[p]
            z = np.where(layer.matrix, layer.signs.reshape(layer.matrix.shape) + 2, 0)
            fig.add_trace(
                go.Heatmap(
                    z=z,
                    zmin=0,
                    zmax=3,
                    colorscale=["#eef2f6", "#c24b17", "#6446a4", "#00776e"],
                    showscale=False,
                    hovertemplate="Input %{x} → output %{y}"
                    "<br>State %{z}<extra></extra>",
                ),
                row=row,
                col=col,
            )
            fig.update_yaxes(autorange="reversed", row=row, col=col)
        for col, key in enumerate(("fan_in", "fan_out"), 1):
            for j, values in enumerate(stats):
                fig.add_trace(
                    go.Scatter(
                        y=values[p][key],
                        mode="markers",
                        name=labels[j],
                        legendgroup=str(j),
                        showlegend=i == 0 and col == 1,
                        marker=dict(
                            color=["#163d70", "#cc6a17"][j],
                            size=6,
                            symbol=["circle", "diamond-open"][j],
                        ),
                        hovertemplate="Unit %{x} · %{y} edges"
                        "<extra>%{fullData.name}</extra>",
                    ),
                    row=row + 1,
                    col=col,
                )
            fig.update_yaxes(rangemode="tozero", row=row + 1, col=col)
    fig.update_annotations(font_size=13)
    fig.update_layout(
        template="plotly_white",
        height=760 * len(left) + 140,
        margin=dict(t=165, b=80),
        legend=dict(
            orientation="h",
            y=1 + 47 / (760 * len(left) - 105),
            yanchor="bottom",
            yref="paper",
            x=0,
            font_size=12,
        ),
        title=dict(
            text="<b>Surviving connections</b> · rows are outputs, columns are inputs"
            "<br><sup>Initial sign · grey 0 pruned · orange 1 negative · "
            "violet 2 zero · teal 3 positive</sup>",
            y=1,
            yanchor="top",
            pad_t=12,
        ),
    )
    return fig, dict(a=meta, b=other, layers_a=stats[0], layers_b=stats[1])


def pixel_map(report, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    arrays = [
        np.array(report[k]["layers[0]"]["fan_out"]).reshape(28, 28)
        for k in ("layers_a", "layers_b")
    ]
    control = "shuffled mask" if "shuffle_seed" in report["b"] else "second mask"
    for ax, arr, label in zip(
        axes, arrays, ["A · magnitude mask", f"B · {control}"], strict=True
    ):
        im = ax.imshow(
            arr, vmin=0, vmax=np.max(arrays), cmap="viridis", interpolation="nearest"
        )
        ax.set_title(f"{label}  /  SD {arr.std():.1f}")
        ax.set_axis_off()
    fig.colorbar(im, ax=axes, shrink=0.8, label="Surviving edges")
    fig.suptitle("LeNet  ·  Fan-out per MNIST pixel", fontsize=16)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path)
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--compare", type=Path)
    control.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    check_output_dir(out)
    fig, report = compare(args.mask, args.compare, args.shuffle_seed)
    out.mkdir(parents=True, exist_ok=True)
    fig.write_html(out / "ticket.html")
    (out / "degrees.json").write_text(json.dumps(report) + "\n")
    if len(report["layers_a"].get("layers[0]", {}).get("fan_out", [])) == 784:
        pixel_map(report, out / "pixels.png")


if __name__ == "__main__":
    main()
