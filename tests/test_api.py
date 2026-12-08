from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from ascqr import ASCQR, ConformalRegressor, conformal_interval


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(138, 2))
    y = np.sin(x[:, 0]) + (1 + np.abs(x[:, 1])) * rng.standard_normal(len(x))
    return x[:120], y[:120], x[120:], y[120:]


@pytest.mark.parametrize("method", ["qr", "scp", "cqr", "cqr-r", "sa-cqr", "as-cqr"])
def test_one_line_methods(method, sample):
    x, y, test, _ = sample
    result = conformal_interval(x, y, test, method=method, random_state=42, n_estimators=8)
    assert result.shape == (len(test), 3)
    assert list(result.columns) == ["lower", "upper", "width"]
    assert np.isfinite(result).all().all()
    np.testing.assert_allclose(result.width, np.maximum(result.upper - result.lower, 0))


def test_index_reproducibility_and_equivalent_api(sample):
    x, y, test, y_test = sample
    X = pd.DataFrame(x, columns=["a", "b"])
    Y = pd.Series(y)
    index = pd.Index([f"row {i // 2}" for i in range(len(test))], name="case")
    test = pd.DataFrame(test, columns=X.columns, index=index)
    kwargs = dict(random_state=42, n_estimators=8, coverage=0.95)
    model = ASCQR(**kwargs).fit(X, Y)
    first = model.predict_interval(test)
    with patch.object(type(model.model_), "fit", side_effect=AssertionError("prediction attempted to refit")):
        pd.testing.assert_frame_equal(first, model.predict_interval(test))
        assert model.evaluate(test, y_test)["n_samples"] == len(test)
    pd.testing.assert_index_equal(first.index, index)
    pd.testing.assert_frame_equal(first, conformal_interval(X, Y, test, **kwargs))
    again = ASCQR(**kwargs).fit(X, Y)
    assert again.lambda_ == model.lambda_
    assert again.selection_scores_ == model.selection_scores_
    pd.testing.assert_frame_equal(again.predict_interval(test), first)
    assert (model.n_training_, model.n_calibration_, model.coverage_) == (60, 60, .95)


@pytest.mark.parametrize("estimator", [ASCQR(random_state=2), ConformalRegressor(method="cqr")])
def test_scikit_learn_parameters_and_clone(estimator):
    estimator.set_params(n_estimators=12)
    duplicate = clone(estimator)
    assert type(duplicate) is type(estimator)
    assert duplicate.get_params() == estimator.get_params()
    with pytest.raises(NotFittedError):
        duplicate.predict_interval([[0, 1]])


def test_explicit_calibration_and_fit_invariance(sample):
    x, y, test, _ = sample
    attrs = dict(random_state=10, forest_random_state=3, n_estimators=8, scale=True,
                 lambda_grid=(0, 0.25, 1))
    a = ASCQR(**attrs, calibration_size=0.1).fit(x[:80], y[:80], X_cal=x[80:], y_cal=y[80:])
    b = ASCQR(**attrs, calibration_size=1).fit(x[:80], y[:80], X_cal=x[80:] + 8, y_cal=y[80:] + 100)
    assert a.n_training_ == b.n_training_ == 80
    assert a.n_calibration_ == b.n_calibration_ == 40
    assert a.lambda_ == b.lambda_ and a.selection_scores_ == b.selection_scores_
    assert set(a.selection_scores_) == {0, .25, 1}
    assert a.calibration_quantile_ != b.calibration_quantile_
    np.testing.assert_array_equal(a._scaler_.mean_, b._scaler_.mean_)
    np.testing.assert_array_equal(a.model_.apply(a._scaler_.transform(test)), b.model_.apply(b._scaler_.transform(test)))
    np.testing.assert_array_equal(a.model_.predict(a._scaler_.transform(test)), b.model_.predict(b._scaler_.transform(test)))
    assert a.width_mean_ == b.width_mean_


@pytest.mark.parametrize("weight,reference", [(0, "cqr"), (1, "cqr-r")])
def test_fixed_endpoints_equal_corresponding_cqr(sample, weight, reference):
    x, y, test, _ = sample
    common = dict(n_estimators=8, random_state=10)
    fixed = ConformalRegressor(method="sa-cqr", shrinkage=weight, **common).fit(x, y)
    baseline = ConformalRegressor(method=reference, **common).fit(x, y)
    assert fixed.lambda_ == baseline.lambda_ == weight
    assert fixed.calibration_quantile_ == baseline.calibration_quantile_
    pd.testing.assert_frame_equal(fixed.predict_interval(test), baseline.predict_interval(test))


def test_adaptive_ties_favor_smaller_lambda(sample):
    x, _, _, _ = sample
    model = ASCQR(random_state=4, n_estimators=5, lambda_grid=(1, 0.5, 0.25)).fit(x, np.zeros(len(x)))
    assert model.lambda_ == 0.25
    assert model.selection_scores_ == {0.25: 0.0, 0.5: 0.0, 1: 0.0}


@pytest.mark.parametrize("kwargs,message", [
    ({"coverage": 1}, "coverage"), ({"coverage": np.nan}, "coverage"),
    ({"method": "invalid"}, "method"), ({"calibration_size": 2.0}, "calibration_size"),
    ({"lambda_grid": []}, "lambda_grid"), ({"lambda_grid": [.5, 2]}, "shrinkage weights"),
    ({"n_selection_splits": 0}, "n_selection_splits"), ({"method": "sa-cqr", "shrinkage": -1}, "shrinkage weights"),
])
def test_invalid_parameters(sample, kwargs, message):
    x, y, _, _ = sample
    with pytest.raises(ValueError, match=message):
        ConformalRegressor(**kwargs).fit(x, y)


def test_invalid_training_and_prediction_inputs(sample):
    x, y, test, _ = sample
    model = ConformalRegressor(method="cqr", n_estimators=5)
    with pytest.raises(ValueError, match="provide X_cal and y_cal together"):
        model.fit(x, y, X_cal=test)
    with pytest.raises(ValueError, match="y_train"):
        model.fit(x, y[:-1])
    with pytest.raises(ValueError, match="2D"):
        model.fit(x.ravel(), y)
    model.fit(pd.DataFrame(x, columns=["a", "b"]), y)
    with pytest.raises(ValueError, match="same feature columns"):
        model.predict_interval(pd.DataFrame(test, columns=["b", "a"]))
    with pytest.raises(ValueError, match="2 features"):
        model.predict_interval(test[:, :1])
    with pytest.raises(ValueError, match="infinity"):
        model.predict_interval([[np.inf, 1]])


def test_failed_refit_preserves_fitted_prediction(sample):
    x, y, test, _ = sample
    model = ConformalRegressor(method="cqr", n_estimators=5, random_state=4).fit(x, y)
    intervals = model.predict_interval(test)
    model.set_params(coverage=1)
    with pytest.raises(ValueError, match="coverage"):
        model.fit(x, y)
    pd.testing.assert_frame_equal(model.predict_interval(test), intervals)


def test_validation_sample_must_allow_finite_rank(sample):
    x, y, _, _ = sample
    with pytest.raises(ValueError, match="internal calibration subset has 20 rows at coverage=0.99"):
        ASCQR(coverage=0.99).fit(x, y)
    with pytest.raises(ValueError, match="internal calibration"):
        ASCQR().fit(x[:40], y[:40])


@pytest.mark.parametrize("method", ["scp", "cqr", "as-cqr"])
def test_infinite_outer_rank_returns_full_real_line(method, sample):
    x, y, test, _ = sample
    model = ConformalRegressor(method=method, coverage=.95, n_estimators=5, random_state=2)
    with pytest.warns(UserWarning, match="unbounded"):
        model.fit(x[:100], y[:100], X_cal=x[100:110], y_cal=y[100:110])
    assert model.calibration_quantile_ == np.inf
    result = model.predict_interval(test)
    assert (result.lower == -np.inf).all() and (result.upper == np.inf).all()
    assert (result.width == np.inf).all()
