from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from ascqr import evaluate_intervals, plot_intervals
from ascqr.calibration import conformal_quantile, invert, normalized_scores, positive_width


def test_calibration_uses_exact_rank_and_signed_scores():
    assert conformal_quantile(np.arange(1, 20)[::-1], .90) == 18
    assert conformal_quantile(np.arange(9), .30) == 2
    bounds = np.tile([0.0, 4.0], (19, 1))
    score = normalized_scores(np.full(19, 2.0), bounds, 4, 0.5)
    assert conformal_quantile(score, .9) < 0
    assert positive_width(np.array([[3., 3.]]))[0] > 0
    with pytest.raises(ValueError, match="nonempty"):
        conformal_quantile([], .9)


def test_winkler_and_closed_interval_coverage():
    result = evaluate_intervals([0, 1, 3, 5], np.tile([1, 3], (4, 1)))
    assert result == dict(empirical_coverage=0.5, mean_width=2.0, mean_interval_score=17.0,
                          coverage_error=0.4, n_samples=4, n_empty_intervals=0, n_unbounded_intervals=0)


def test_empty_bounds_stay_reversed_and_make_winkler_undefined():
    bounds = invert(np.array([[0., 1.], [0., 4.]]), -2)
    np.testing.assert_array_equal(bounds, [[2, -1], [2, 2]])
    result = evaluate_intervals([.5, 2], bounds)
    assert result["empirical_coverage"] == .5
    assert result["mean_width"] == 0
    assert result["n_empty_intervals"] == 1
    assert np.isnan(result["mean_interval_score"])


def test_unbounded_width_and_score_and_index_order():
    bounds = pd.DataFrame({"width": [0, 0], "lower": [-np.inf, 0], "upper": [np.inf, np.inf]}, index=[9, 3])
    summary = evaluate_intervals(pd.Series([-3, -4], index=[2, 1]), bounds)
    assert summary["n_unbounded_intervals"] == 2
    assert summary["empirical_coverage"] == .5
    assert summary["mean_width"] == summary["mean_interval_score"] == np.inf


@pytest.mark.parametrize("intervals", [[[0, np.nan]], [[np.inf, np.inf]], [[0, -np.inf]],
                                       pd.DataFrame({"bad": [0], "upper": [2]})])
def test_malformed_bounds_are_rejected(intervals):
    with pytest.raises(ValueError, match="bounds|columns|column"):
        evaluate_intervals([0], intervals)


def test_plot_sorts_observations_and_reuses_axes_without_showing():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    with patch.object(plt, "show") as show:
        returned = plot_intervals([[2., 4.], [-1., 1.], [2., 1.]], [3., 0., 2.],
                                  sort=True, title="Test interval", ax=ax)
        show.assert_not_called()
    assert returned is ax and ax.get_title() == "Test interval"
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [-1, 2, np.nan], equal_nan=True)
    np.testing.assert_array_equal(ax.collections[1].get_offsets()[:, 1], [0, 3, 2])
    plt.close(fig)
