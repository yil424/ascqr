"""Opt-in against a checkout, auto-detected when cqr_project is the sibling."""

from importlib import import_module
import os
from pathlib import Path

import numpy as np
import pytest

from ascqr import ASCQR


@pytest.mark.parametrize("scenario,seed,forest_seed,trees,leaf,tuning,scale", [
    ("paper", 3, 0, 100, 40, (.10, 0, .10, 4, .90), False),
    ("concrete", 9, 1, 1000, 1, (.05, 1, .30, 10, .85), True),
])
def test_phase4_equivalence(monkeypatch, scenario, seed, forest_seed, trees, leaf, tuning, scale):
    sibling = Path(__file__).resolve().parents[2] / "cqr_project"
    source = Path(os.environ.get("ASCQR_RESEARCH_DIR", sibling)).resolve()
    if not (source / "run_experiments.py").is_file():
        pytest.skip("Phase 4 equivalence requires the sibling cqr_project or ASCQR_RESEARCH_DIR")
    monkeypatch.syspath_prepend(str(source))
    datasets = import_module("src.datasets")
    methods = import_module("src.methods")
    experiment = import_module("run_experiments")
    concrete = datasets.load_concrete() if scale else None
    x, y, train, cal, test = datasets.make_split(scenario, seed, concrete)
    split, scores, reference_selection, fitted_train, example = experiment.run_one(
        scenario, seed, concrete, adaptive=True,
    )
    reference_bounds = example[2]["AS-CQR"]
    expected_weight, expected_validation, _ = reference_selection
    x_scaled, y_scaled, _ = datasets.scale_from_training(scenario, x, y, train)
    forest, levels = methods.fit_quantile_forest(scenario, x_scaled[train], y_scaled[train])
    cal_bounds = methods.ordered_quantiles(methods.predict_quantiles(forest, x_scaled[cal], levels))
    width_mean = methods.mean_fitted_width(fitted_train)
    e = np.maximum(cal_bounds[:, 0] - y_scaled[cal], y_scaled[cal] - cal_bounds[:, 1])
    scale_cal = (1 - expected_weight) * width_mean + expected_weight * np.maximum(
        cal_bounds[:, 1] - cal_bounds[:, 0], methods.EPSILON,
    )
    threshold = methods.conformal_quantile(e / scale_cal)

    tuning = dict(zip(("validation_fraction", "random_state", "max_shift", "n_pairs", "coverage_factor"), tuning))
    model = ASCQR(random_state=seed, forest_random_state=forest_seed, n_estimators=trees, min_samples_leaf=leaf,
                  quantile_tuning=tuning, scale=scale, n_jobs=2).fit(x[train], y[train], X_cal=x[cal], y_cal=y[cal])
    assert model.lambda_ == expected_weight
    assert model.quantile_levels_ == levels
    assert model.calibration_quantile_ == pytest.approx(threshold, rel=1e-10, abs=1e-12)
    np.testing.assert_allclose(list(model.selection_scores_.values()), expected_validation, rtol=1e-10, atol=1e-12)
    response_scale = split["response_scale"]
    bounds = model.predict_interval(x[test])[["lower", "upper"]].to_numpy() / response_scale
    np.testing.assert_allclose(bounds, reference_bounds, rtol=1e-10, atol=1e-12)
    metrics = model.evaluate(x[test], y[test])
    assert metrics["empirical_coverage"] == pytest.approx(scores["AS-CQR"]["coverage"], abs=1e-12)
    for quantity in ("width", "interval_score"):
        assert metrics[f"mean_{quantity}"] / response_scale == pytest.approx(
            scores["AS-CQR"][quantity], rel=1e-10, abs=1e-12,
        )
    print(f"{scenario} seed {seed}: lambda={model.lambda_:g}, threshold={model.calibration_quantile_:.12g}, "
          f"max absolute endpoint difference={np.max(np.abs(bounds-reference_bounds)):.3g}")
