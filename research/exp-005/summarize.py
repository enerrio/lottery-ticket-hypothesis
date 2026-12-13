"""Summarize the sibling candidate table, preserving seed-level pairing."""

from pathlib import Path

import numpy as np


def ranks(values):
    # Average zero-based ranks for ties.
    diff = values[:, :, None] - values[:, None, :]
    return (diff > 0).sum(2) + ((diff == 0).sum(2) - 1) / 2


def main():
    rows = np.genfromtxt(
        Path(__file__).with_name("results.csv"), delimiter=",", names=True
    ).reshape(16, 16)
    assert np.all(rows["seed"] == np.arange(301, 317)[:, None])
    assert np.all(rows["draw"] == np.arange(16))
    assert np.all(np.ptp(rows["initial"], axis=1) == 0)
    outcome = rows["improvement"]
    random = outcome.mean(1)
    print("method,mean_rho,positive,mean_improvement,mean_accuracy,above_random")
    print("random,,,", random.mean(), ",", rows["accuracy"].mean(), ",", sep="")
    for method in ("score", "gain", "magnitude", "stability", "initial"):
        values = rows[method]
        selected = rows[np.arange(len(rows)), values.argmax(1)]
        rho = [
            np.corrcoef(x, y)[0, 1]
            for x, y in zip(ranks(values), ranks(outcome))
            if np.ptp(x)
        ]
        print(
            method,
            np.mean(rho) if rho else "",
            sum(r > 0 for r in rho) if rho else "",
            selected["improvement"].mean(),
            selected["accuracy"].mean(),
            (selected["improvement"] > random).sum(),
            sep=",",
        )


if __name__ == "__main__":
    main()
