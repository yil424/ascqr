"""A small Matplotlib visualization for prediction intervals."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from .metrics import as_bounds, observed_vector

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def plot_intervals(
    intervals: pd.DataFrame | ArrayLike, y_true: ArrayLike | None = None, *, sort: bool = False,
    title: str | None = None, ax: "Axes | None" = None, color: str = "#24659a",
    alpha: float = 0.20, show: bool = False,
) -> "Axes":
    """Plot interval bounds in row order or by midpoint of finite nonempty bands.

    Empty sets and infinite endpoints are masked. Observations follow the same
    ordering as the intervals. When supplied, `ax` is reused.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plot_intervals requires Matplotlib; install the package with the 'plotting' extra") from exc

    bounds = as_bounds(intervals)
    observations = None if y_true is None else observed_vector(y_true, len(bounds))
    if sort:
        finite = np.isfinite(bounds).all(axis=1) & (bounds[:, 0] <= bounds[:, 1])
        midpoint = np.full(len(bounds), np.inf)
        midpoint[finite] = bounds[finite, 0] / 2 + bounds[finite, 1] / 2
        order = np.argsort(midpoint, kind="stable")
        bounds = bounds[order]
        if observations is not None:
            observations = observations[order]
    if ax is None:
        _, ax = plt.subplots()
    rows = np.arange(len(bounds))
    valid = bounds[:, 0] <= bounds[:, 1]
    lower, upper = (np.where(valid & np.isfinite(column), column, np.nan) for column in bounds.T)
    ax.fill_between(rows, lower, upper, color=color, alpha=alpha, label="Prediction interval")
    ax.plot(rows, lower, color=color, linewidth=1)
    ax.plot(rows, upper, color=color, linewidth=1)
    if observations is not None:
        ax.scatter(rows, observations, s=12, color="#222222", alpha=0.7, label="Observed")
    ax.set(xlabel="Observation" if not sort else "Observation (sorted by interval midpoint)", ylabel="Response")
    if title is not None:
        ax.set_title(title)
    ax.legend(frameon=False)
    if show:
        plt.show()
    return ax
