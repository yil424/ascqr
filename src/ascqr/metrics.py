"""Coverage, width, and Winkler score for prediction sets."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd

from .calibration import interval_width, miscoverage, validate_coverage


def as_bounds(intervals: pd.DataFrame | ArrayLike) -> NDArray:
    if isinstance(intervals, pd.DataFrame):
        if list(intervals.columns).count("lower") != 1 or list(intervals.columns).count("upper") != 1:
            raise ValueError("intervals must have exactly one 'lower' and one 'upper' column")
        intervals = intervals[["lower", "upper"]]
    try:
        bounds = np.asarray(intervals, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("interval bounds must be numeric") from exc
    if bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds):
        raise ValueError("intervals must contain one or more rows of lower and upper bounds")
    if np.isnan(bounds).any() or np.isposinf(bounds[:, 0]).any() or np.isneginf(bounds[:, 1]).any():
        raise ValueError("bounds cannot be NaN, +inf on the lower side, or -inf on the upper side")
    return bounds


def observed_vector(y_true: ArrayLike, size: int, *, name: str = "y_true") -> NDArray:
    try:
        y = np.asarray(y_true, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.shape != (size,) or not np.isfinite(y).all():
        raise ValueError(f"{name} must contain {size} finite numeric responses")
    return y


def endpoint_scores(y: NDArray, bounds: NDArray, coverage: float) -> NDArray:
    """Phase 4 endpoint loss, equal to Winkler on finite ordered intervals."""
    lower, upper = bounds.T
    half_alpha = miscoverage(coverage) / 2
    lower_loss = np.where(y >= lower, (y - lower) * half_alpha, (lower - y) * (1 - half_alpha))
    upper_loss = np.where(y >= upper, (y - upper) * (1 - half_alpha), (upper - y) * half_alpha)
    return (lower_loss + upper_loss) / half_alpha


def evaluate_intervals(
    y_true: ArrayLike, intervals: pd.DataFrame | ArrayLike, *, coverage: float = 0.90,
) -> dict[str, float | int]:
    """Evaluate in row order. Empty sets miss, have width zero, and make mean score undefined.

    Unbounded sets have infinite width and score. If any set is empty, the
    ordinary mean Winkler score is NaN, even when another set is unbounded.
    """
    validate_coverage(coverage)
    bounds = as_bounds(intervals)
    y = observed_vector(y_true, len(bounds))
    lower, upper = bounds.T
    empty = lower > upper
    unbounded = np.isinf(bounds).any(axis=1)
    empirical = float(np.mean((lower <= y) & (y <= upper)))
    if empty.any():
        score = np.nan
    elif unbounded.any():
        score = np.inf
    else:
        score = float(endpoint_scores(y, bounds, coverage).mean())
    return {
        "empirical_coverage": empirical,
        "mean_width": float(interval_width(bounds).mean()),
        "mean_interval_score": score,
        "coverage_error": abs(empirical - coverage),
        "n_samples": len(bounds),
        "n_empty_intervals": int(empty.sum()),
        "n_unbounded_intervals": int(unbounded.sum()),
    }
