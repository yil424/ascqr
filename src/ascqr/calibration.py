"""Finite-sample calibration and inversion of signed CQR scores."""

from decimal import Decimal, ROUND_CEILING
from numbers import Real
import warnings

import numpy as np
from numpy.typing import NDArray

EPSILON = 1e-8
DEFAULT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def validate_coverage(coverage: float) -> None:
    if isinstance(coverage, (bool, np.bool_)) or not isinstance(coverage, Real) or not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between 0 and 1")


def miscoverage(coverage: float) -> float:
    return float(1 - Decimal(str(coverage)))


def conformal_rank(size: int, coverage: float) -> int:
    # Decimal preserves exact integer boundaries for inputs such as coverage=0.9.
    return int(((size + 1) * Decimal(str(coverage))).to_integral_value(ROUND_CEILING))


def conformal_quantile(scores: NDArray, coverage: float) -> float:
    validate_coverage(coverage)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("calibration scores must be a finite, nonempty vector")
    rank = conformal_rank(scores.size, coverage)
    if rank > scores.size:
        warnings.warn(
            f"With {scores.size} calibration observations, coverage={coverage:g} requires "
            f"rank {rank}. The conformal prediction intervals are unbounded.",
            UserWarning, stacklevel=3,
        )
        return np.inf
    return float(np.partition(scores, rank - 1)[rank - 1])


def interval_width(bounds: NDArray) -> NDArray:
    return np.maximum(bounds[:, 1] - bounds[:, 0], 0)


def positive_width(bounds: NDArray) -> NDArray:
    return np.maximum(interval_width(bounds), EPSILON)


def shrinkage_scale(bounds: NDArray, width_mean: float, weight: float) -> NDArray:
    return (1 - weight) * width_mean + weight * positive_width(bounds)


def normalized_scores(y: NDArray, bounds: NDArray, width_mean: float, weight: float) -> NDArray:
    signed = np.maximum(bounds[:, 0] - y, y - bounds[:, 1])
    return signed / shrinkage_scale(bounds, width_mean, weight)


def invert(bounds: NDArray, correction: NDArray | float) -> NDArray:
    # Preserve reversed endpoints when the score sublevel set is empty.
    return np.column_stack((bounds[:, 0] - correction, bounds[:, 1] + correction))
