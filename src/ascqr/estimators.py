"""Fit once and predict intervals for any supported conformal method."""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd
from quantile_forest import RandomForestQuantileRegressor
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_array, check_is_fitted

from .calibration import (DEFAULT_GRID, conformal_quantile, interval_width, invert, miscoverage,
                          normalized_scores, positive_width, shrinkage_scale, validate_coverage)
from .metrics import evaluate_intervals, observed_vector
from .selection import (apply_scaling, candidate_weights, fit_scaling, quantile_bounds, select_shrinkage,
                        tune_levels, validate_weight)

METHODS = ("qr", "scp", "cqr", "cqr-r", "sa-cqr", "as-cqr")
Features = ArrayLike | pd.DataFrame
TuningOptions = Mapping[str, float | int | None]


def features(X: Features, name: str, n_features: int, columns: pd.Index | None) -> NDArray:
    if columns is not None and isinstance(X, pd.DataFrame) and not columns.equals(X.columns):
        raise ValueError(f"{name} must have the same feature columns, in the same order, as X_train")
    array = check_array(X, dtype=float, input_name=name)
    if array.shape[1] != n_features:
        raise ValueError(f"{name} must contain {n_features} features, as in X_train")
    return array


class ConformalRegressor(BaseEstimator):
    """Forest prediction intervals with automatic or explicit split calibration.

    See the README for the six methods, common parameters, and training-only
    `scale`, `forest_random_state`, and `quantile_tuning` reproduction options.
    """

    def __init__(
        self, *, method: str = "as-cqr", coverage: float = 0.90, calibration_size: int | float = 0.5,
        shrinkage: float = 0.5, lambda_grid: Sequence[float] = DEFAULT_GRID, n_selection_splits: int = 3,
        n_estimators: int = 100, min_samples_leaf: int = 5, random_state: int | None = None,
        n_jobs: int | None = None, scale: bool = False, forest_random_state: int | None = None,
        quantile_tuning: TuningOptions | None = None,
    ) -> None:
        self.method = method
        self.coverage = coverage
        self.calibration_size = calibration_size
        self.shrinkage = shrinkage
        self.lambda_grid = lambda_grid
        self.n_selection_splits = n_selection_splits
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.scale = scale
        self.forest_random_state = forest_random_state
        self.quantile_tuning = quantile_tuning

    def fit(
        self, X_train: Features, y_train: ArrayLike, *, X_cal: Features | None = None,
        y_cal: ArrayLike | None = None,
    ) -> "ConformalRegressor":
        """Fit on proper training, then calibrate on a disjoint sample when applicable."""
        method = self.method
        if not isinstance(method, str) or method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        validate_coverage(self.coverage)
        if (X_cal is None) != (y_cal is None):
            raise ValueError("provide X_cal and y_cal together")
        x = check_array(X_train, dtype=float, input_name="X_train")
        y = observed_vector(y_train, len(x), name="y_train")
        columns = X_train.columns.copy() if isinstance(X_train, pd.DataFrame) else None
        if X_cal is not None:
            x_cal = features(X_cal, "X_cal", x.shape[1], columns)
            y_cal = observed_vector(y_cal, len(x_cal), name="y_cal")
        elif method != "qr":
            try:
                x, x_cal, y, y_cal = train_test_split(x, y, test_size=self.calibration_size,
                                                      random_state=self.random_state)
            except ValueError as exc:
                raise ValueError(f"cannot split X_train with calibration_size={self.calibration_size!r}: {exc}") from exc

        forest_seed = self.forest_random_state if self.forest_random_state is not None else self.random_state
        params = dict(n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf, max_features=1.0,
                      random_state=forest_seed, n_jobs=self.n_jobs)
        alpha = miscoverage(self.coverage)
        nominal = (alpha / 2, 1 - alpha / 2)

        def fit_quantiles(x_fit: NDArray, y_fit: NDArray) -> tuple[RandomForestQuantileRegressor, tuple[float, float]]:
            model = RandomForestQuantileRegressor(**params, max_samples_leaf=None)
            levels = nominal
            if self.quantile_tuning is not None and method != "qr":
                try:
                    levels = tune_levels(model, x_fit, y_fit, nominal, self.coverage, **self.quantile_tuning)
                except TypeError as exc:
                    raise ValueError("quantile_tuning requires validation_fraction, random_state, max_shift, "
                                     "n_pairs, and coverage_factor") from exc
            return model.fit(x_fit, y_fit), levels

        weight, threshold, selection_scores, width_mean = None, None, None, None
        if method == "as-cqr":
            if (not isinstance(self.n_selection_splits, (int, np.integer)) or
                    isinstance(self.n_selection_splits, (bool, np.bool_)) or self.n_selection_splits < 1):
                raise ValueError("n_selection_splits must be a positive integer")
            weight, selection_scores = select_shrinkage(
                x, y, coverage=self.coverage, weights=candidate_weights(self.lambda_grid),
                repeats=self.n_selection_splits, random_state=self.random_state,
                scale=self.scale, fit_quantiles=fit_quantiles,
            )
        elif method == "sa-cqr":
            validate_weight(self.shrinkage)
            weight = float(self.shrinkage)
        elif method in ("cqr", "cqr-r"):
            weight = float(method == "cqr-r")

        scaler, response_scale = fit_scaling(x, y, self.scale)
        x_fit, y_fit = apply_scaling(x, scaler), y / response_scale
        levels = None
        if method == "scp":
            model = RandomForestRegressor(**params).fit(x_fit, y_fit)
            center = model.predict(apply_scaling(x_cal, scaler))
            threshold = conformal_quantile(np.abs(y_cal / response_scale - center), self.coverage)
        else:
            model, levels = fit_quantiles(x_fit, y_fit)
            if method != "qr":
                width_mean = float(positive_width(quantile_bounds(model, x_fit, levels)).mean())
                cal_bounds = quantile_bounds(model, apply_scaling(x_cal, scaler), levels)
                scores = normalized_scores(y_cal / response_scale, cal_bounds, width_mean, weight)
                threshold = conformal_quantile(scores, self.coverage)

        self.model_, self.method_, self.coverage_ = model, method, float(self.coverage)
        self.lambda_, self.calibration_quantile_, self.selection_scores_ = weight, threshold, selection_scores
        self.n_training_, self.n_calibration_ = len(x), 0 if method == "qr" else len(x_cal)
        self.quantile_levels_, self.width_mean_, self.response_scale_ = levels, width_mean, response_scale
        self.n_features_in_, self._columns_, self._scaler_ = x.shape[1], columns, scaler
        if columns is not None and all(isinstance(col, str) for col in columns):
            self.feature_names_in_ = np.asarray(columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def predict_interval(self, X_test: Features) -> pd.DataFrame:
        """Return lower, upper, and set width in the original response units."""
        check_is_fitted(self, "model_")
        x = apply_scaling(features(X_test, "X_test", self.n_features_in_, self._columns_), self._scaler_)
        if self.method_ == "scp":
            center = self.model_.predict(x)
            bounds = invert(np.column_stack((center, center)), self.calibration_quantile_)
        else:
            bounds = quantile_bounds(self.model_, x, self.quantile_levels_)
            if self.method_ != "qr":
                correction = self.calibration_quantile_ * shrinkage_scale(bounds, self.width_mean_, self.lambda_)
                bounds = invert(bounds, correction)
        bounds = bounds * self.response_scale_
        index = X_test.index if isinstance(X_test, pd.DataFrame) else None
        return pd.DataFrame({"lower": bounds[:, 0], "upper": bounds[:, 1],
                             "width": interval_width(bounds)}, index=index)

    def evaluate(self, X_test: Features, y_test: ArrayLike) -> dict[str, float | int]:
        """Predict and evaluate intervals using the fitted target coverage."""
        intervals = self.predict_interval(X_test)
        return evaluate_intervals(y_test, intervals, coverage=self.coverage_)


class ASCQR(ConformalRegressor):
    """Adaptive shrinkage CQR with a training-only shrinkage weight selector."""

    def __init__(
        self, *, coverage: float = 0.90, calibration_size: int | float = 0.5,
        lambda_grid: Sequence[float] = DEFAULT_GRID, n_selection_splits: int = 3,
        n_estimators: int = 100, min_samples_leaf: int = 5, random_state: int | None = None,
        n_jobs: int | None = None, scale: bool = False, forest_random_state: int | None = None,
        quantile_tuning: TuningOptions | None = None,
    ) -> None:
        super().__init__(method="as-cqr", coverage=coverage, calibration_size=calibration_size,
                         lambda_grid=lambda_grid, n_selection_splits=n_selection_splits,
                         n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, random_state=random_state,
                         n_jobs=n_jobs, scale=scale, forest_random_state=forest_random_state,
                         quantile_tuning=quantile_tuning)
