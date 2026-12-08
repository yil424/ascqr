"""Fit once with explicit calibration and optionally save a plot."""

import argparse

import numpy as np

from ascqr import ASCQR, plot_intervals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="PATH", help="Save a plot using the optional plotting extra")
    args = parser.parse_args()
    rng = np.random.default_rng(12)
    X = rng.uniform(0, 1, (480, 1))
    x = X[:, 0]
    y = np.sin(2 * np.pi * x) + (0.25 + 1.5 * x) * rng.standard_normal(len(x))
    model = ASCQR(random_state=42).fit(X[:200], y[:200], X_cal=X[200:340], y_cal=y[200:340])
    print("Selected weight", model.lambda_)
    print(model.evaluate(X[340:], y[340:]))
    if args.plot:
        ax = plot_intervals(model.predict_interval(X[340:]), y[340:], sort=True, title="Synthetic intervals")
        ax.figure.savefig(args.plot, bbox_inches="tight")


if __name__ == "__main__":
    main()
