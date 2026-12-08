"""Proper-training-only quantile fitting and adaptive weight selection."""

from collections.abc import Callable, Sequence
from numbers import Real

import numpy as np
from numpy.typing import NDArray
from quantile_forest import RandomForestQuantileRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .calibration import (conformal_quantile, conformal_rank, interval_width, invert,
                          normalized_scores, positive_width, shrinkage_scale)
from .metrics import endpoint_scores


def validate_weight(value: float) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("shrinkage weights must be finite numbers in [0, 1]")


def candidate_weights(grid: Sequence[float]) -> tuple[float, ...]:
    try:
        values = tuple(grid)
    except TypeError as exc:
        raise ValueError("lambda_grid must be a nonempty sequence of shrinkage weights") from exc
    if not values:
        raise ValueError("lambda_grid must be a nonempty sequence of shrinkage weights")
    for weight in values:
        validate_weight(weight)
    return tuple(sorted(set(map(float, values))))


def fit_scaling(x: NDArray, y: NDArray, scale: bool) -> tuple[StandardScaler | None, float]:
    if not scale:
        return None, 1.0
    response_scale = float(np.abs(y).mean())
    if not np.isfinite(response_scale):
        raise ValueError("mean absolute training response is too large to scale safely")
    return StandardScaler().fit(x), response_scale or 1.0


def apply_scaling(x: NDArray, scaler: StandardScaler | None) -> NDArray:
    return x if scaler is None else scaler.transform(x)


def predict_quantiles(model: RandomForestQuantileRegressor, x: NDArray, levels: Sequence[float]) -> NDArray:
    return model.predict(x, quantiles=list(levels), interpolation="linear", weighted_leaves=True)


def quantile_bounds(model: RandomForestQuantileRegressor, x: NDArray, levels: Sequence[float]) -> NDArray:
    return np.sort(predict_quantiles(model, x, levels), axis=1)


def tune_levels(
    forest: RandomForestQuantileRegressor, x: NDArray, y: NDArray,
    levels: tuple[float, float], coverage: float, *, validation_fraction: float,
    random_state: int | None, max_shift: float, n_pairs: int, coverage_factor: float,
) -> tuple[float, float]:
    """The original nested quantile-pair search on a training-only holdout."""
    if not isinstance(n_pairs, (int, np.integer)) or isinstance(n_pairs, bool) or n_pairs < 1:
        raise ValueError("quantile_tuning n_pairs must be a positive integer")
    if not 0 <= max_shift < (levels[1] - levels[0]) / 2 or not 0 < coverage_factor <= 1:
        raise ValueError("quantile_tuning requires ordered candidate levels and a coverage_factor in (0, 1]")
    x_fit, x_val, y_fit, y_val = train_test_split(x, y, test_size=validation_fraction, random_state=random_state)
    forest.fit(x_fit, y_fit)
    shifts = np.linspace(0, max_shift, n_pairs)
    lows, highs = levels[0] + shifts, levels[1] - shifts
    predictions = predict_quantiles(forest, x_val, np.r_[lows, highs])
    best, best_width = levels, np.inf
    for i, (low, high) in enumerate(zip(lows, highs)):
        bounds = np.sort(predictions[:, [i, i + n_pairs]], axis=1)
        covered = (bounds[:, 0] <= y_val) & (y_val <= bounds[:, 1])
        width = interval_width(bounds).mean()
        if covered.mean() < coverage * coverage_factor or width >= best_width:
            break
        best, best_width = (float(low), float(high)), width
    return best


def select_shrinkage(
    x: NDArray, y: NDArray, *, coverage: float, weights: tuple[float, ...], repeats: int,
    random_state: int | None, scale: bool,
    fit_quantiles: Callable[[NDArray, NDArray], tuple[RandomForestQuantileRegressor, tuple[float, float]]],
) -> tuple[float, dict[float, float]]:
    n_fit, n_cal = len(y) // 2, len(y) // 3
    if not n_cal or conformal_rank(n_cal, coverage) > n_cal:
        raise ValueError(
            f"AS-CQR needs enough proper-training data for a finite internal calibration threshold. "
            f"The internal calibration subset has {n_cal} rows at coverage={coverage:g}. "
            "Provide more proper-training rows or request lower coverage."
        )
    rng = np.random.default_rng(random_state)
    scores = []
    for _ in range(repeats):
        fit, cal, val = np.split(rng.permutation(len(y)), [n_fit, n_fit + n_cal])
        scaler, response_scale = fit_scaling(x[fit], y[fit], scale)
        x_fold, y_fold = apply_scaling(x, scaler), y / response_scale
        forest, levels = fit_quantiles(x_fold[fit], y_fold[fit])
        fit_bounds, cal_bounds, val_bounds = (
            quantile_bounds(forest, x_fold[rows], levels) for rows in (fit, cal, val)
        )
        width_mean = float(positive_width(fit_bounds).mean())
        fold_scores = []
        for weight in weights:
            scores_cal = normalized_scores(y_fold[cal], cal_bounds, width_mean, weight)
            threshold = conformal_quantile(scores_cal, coverage)
            interval = invert(val_bounds, threshold * shrinkage_scale(val_bounds, width_mean, weight))
            # Retain Phase 4's endpoint loss even when a validation set is empty.
            fold_scores.append(endpoint_scores(y_fold[val], interval, coverage).mean() * response_scale)
        scores.append(fold_scores)
    mean_scores = np.mean(scores, axis=0)
    if not np.isfinite(mean_scores).all():
        raise ValueError("AS-CQR encountered a nonfinite validation score; check the response scale")
    tied = np.isclose(mean_scores, mean_scores.min(), atol=1e-12, rtol=1e-10)
    return weights[np.flatnonzero(tied)[0]], dict(zip(weights, map(float, mean_scores)))
