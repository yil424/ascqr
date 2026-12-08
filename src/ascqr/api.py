"""The one-line interval API."""

from collections.abc import Sequence

from numpy.typing import ArrayLike
import pandas as pd

from .calibration import DEFAULT_GRID
from .estimators import ConformalRegressor, Features


def conformal_interval(
    X_train: Features, y_train: ArrayLike, X_test: Features, *, method: str = "as-cqr",
    coverage: float = 0.90, calibration_size: int | float = 0.5, shrinkage: float = 0.5,
    lambda_grid: Sequence[float] = DEFAULT_GRID, n_selection_splits: int = 3,
    n_estimators: int = 100, min_samples_leaf: int = 5, random_state: int | None = None,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Fit a forest, calibrate prediction intervals, and preserve the pandas test index."""
    model = ConformalRegressor(
        method=method, coverage=coverage, calibration_size=calibration_size, shrinkage=shrinkage,
        lambda_grid=lambda_grid, n_selection_splits=n_selection_splits, n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=n_jobs,
    )
    return model.fit(X_train, y_train).predict_interval(X_test)
