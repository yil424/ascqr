# ascqr

`ascqr` fits random-forest prediction intervals for numeric regression. Its default, Adaptive Shrinkage Conformalized Quantile Regression (AS-CQR), selects a shrinkage weight on proper-training data and applies split conformal calibration on a separate sample. The package also implements five comparison methods from the accompanying course project.

## Installation

Version `0.1.0` supports Python 3.12. Install from this directory after creating or activating a Python 3.12 virtual environment.

```sh
python -m pip install -e .
```

Add `.[plotting]` for Matplotlib or `.[development]` for the test and release tools. A local wheel can also be installed with `python -m pip install dist/ascqr-0.1.0-py3-none-any.whl`. Installation by package name on PyPI is a future release step.

## Quick start

```python
from ascqr import conformal_interval

intervals = conformal_interval(X_train, y_train, X_test)
```

Use NumPy arrays or pandas DataFrames for the two-dimensional feature matrices. Responses can be arrays, Series, or single-column DataFrames. All features and responses must be numeric and finite. The result has `lower`, `upper`, and `width` columns and preserves a DataFrame test index. DataFrame prediction and calibration columns must match the training columns in order. When mixing arrays and frames, columns are matched by position.

This complete example uses scikit-learn's Diabetes data. The demonstration is separate from the original research experiments.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from ascqr import conformal_interval, evaluate_intervals

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
intervals = conformal_interval(X_train, y_train, X_test, coverage=0.90, random_state=42)
metrics = evaluate_intervals(y_test, intervals, coverage=0.90)
print(intervals.head().to_string(float_format=lambda value: f"{value:.3f}"))
print({name: round(value, 6) if isinstance(value, float) else value
       for name, value in metrics.items()})
```

Output on Python 3.12 with NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, and quantile-forest 1.5.0:

```text
      lower   upper   width
287  58.519 233.481 174.962
211  37.375 302.625 265.250
72   58.311 249.689 191.378
321 135.415 318.585 183.170
73   54.714 214.286 159.572
{'empirical_coverage': 0.932584, 'mean_width': 189.591505, 'mean_interval_score': 210.432252, 'coverage_error': 0.032584, 'n_samples': 89, 'n_empty_intervals': 0, 'n_unbounded_intervals': 0}
```

## Supported methods

| `method` | Method | Calibration |
| --- | --- | --- |
| `qr` | Quantile regression forest | Uncalibrated nominal quantiles. No distribution-free marginal coverage guarantee. |
| `scp` | Split conformal prediction | Absolute residuals around a mean forest. |
| `cqr` | Conformalized quantile regression | Signed errors with a constant correction, equivalent to `shrinkage=0`. |
| `cqr-r` | Width-normalized CQR | Signed errors normalized by local fitted width, equivalent to `shrinkage=1`. |
| `sa-cqr` | Fixed shrinkage CQR | Signed errors normalized by a fixed blend of global and local widths. |
| `as-cqr` | Adaptive shrinkage CQR | Minimizes internal validation interval score over candidate weights. The default. |

## Estimator API

```python
from ascqr import ASCQR, ConformalRegressor

model = ASCQR(random_state=42).fit(X_train, y_train)
intervals = model.predict_interval(X_test)
print(model.lambda_, model.selection_scores_)

cqr = ConformalRegressor(method="cqr", random_state=42).fit(X_train, y_train)
print(cqr.evaluate(X_test, y_test))
```

Both classes support scikit-learn's `get_params`, `set_params`, and `clone`. Interval prediction uses `predict_interval`. Repeated prediction uses the stored forest and threshold.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `coverage` | `0.90` | Target marginal coverage with `0 < coverage < 1`. |
| `calibration_size` | `0.5` | Fraction or integer count reserved for calibration in an automatic split. QR uses the supplied fit data. |
| `shrinkage` | `0.5` | Weight for `sa-cqr`. |
| `lambda_grid` | `(0, 0.25, 0.5, 0.75, 1)` | Candidate weights for `as-cqr`, within `[0, 1]`. |
| `n_selection_splits` | `3` | Number of proper-training partitions for adaptive selection. |
| `n_estimators` | `100` | Trees per forest. |
| `min_samples_leaf` | `5` | Minimum leaf size. |
| `random_state` | `None` | Integer seed for splitting and forest fits. Set it for reproducibility. |
| `n_jobs` | `None` | Passed to the forest. |

The fitted attributes include `lambda_` and `selection_scores_` (a weight-to-score dictionary for AS-CQR), `calibration_quantile_`, `n_training_`, `n_calibration_`, and `coverage_`. Attributes without a corresponding quantity use `None`, and QR has zero calibration rows. CQR-family thresholds are in normalized-score units. For standard CQR, the signed additive correction is `calibration_quantile_ * width_mean_`. SCP thresholds are in model response units. Predicted intervals are always returned in the input response units. Optional fitting controls are described in the [research equivalence instructions](docs/methodology.md#phase-4-equivalence).

## Explicit calibration data

```python
model = ASCQR(random_state=42)
model.fit(X_fit, y_fit, X_cal=X_cal, y_cal=y_cal)
intervals = model.predict_interval(X_test)
```

Provide both calibration arguments. The fit rows are the complete proper-training sample. Use held-out calibration observations that are exchangeable with the test observations and that were excluded from model development and weight selection. When supplying preprocessed features, estimate preprocessing using the appropriate fitting rows.

## Evaluation and visualization

```python
from ascqr import evaluate_intervals, plot_intervals

metrics = evaluate_intervals(y_test, intervals, coverage=0.90)
ax = plot_intervals(intervals, y_true=y_test, sort=True, title="Prediction intervals")
```

The evaluator pairs observations and intervals in row order and reports empirical coverage, mean set width, mean Winkler score, absolute coverage error, and counts. Finite reversed endpoints represent an empty set with zero width and no coverage. A mean ordinary Winkler score with any empty set is `NaN`. Unbounded sets contribute infinite width and, when every set is nonempty, infinite score. Coverage still reflects actual membership. Invalid infinite endpoints and `NaN` bounds raise an error.

Plotting sorts by midpoint when requested, reorders the observations with the bounds, and masks empty sets and infinite endpoints. It returns an Axes and displays the plot when `show=True`. Install `.[plotting]` first. The [synthetic example](examples/synthetic_example.py) demonstrates explicit calibration and saving a figure.

## Methodology

CQR uses a signed error from two fitted quantiles. Shrinkage blends the local fitted width with its proper-training mean before dividing the signed score by that scale. The adaptive method estimates validation scores on three proper-training partitions by default. Each partition uses about one half for temporary fitting, one third for internal calibration, and the rest for validation. Numerical ties favor smaller weights. The final forest uses all proper-training rows. See the [algorithm and score definitions](docs/methodology.md).

## Theoretical coverage guarantee

For the conformal methods, exchangeability of calibration and a future test pair conditional on training information gives finite-sample marginal coverage of at least the target. The order statistic uses `ceil((m + 1) * coverage)` with `m` calibration scores. If this rank exceeds `m`, the package warns and returns the full real line. The bound concerns marginal probability for a fresh pair. An individual test set can have empirical coverage above or below the target. [Rank argument](docs/methodology.md#coverage).

## Existing experimental findings

In the Phase 4 course project, AS-CQR selected zero shrinkage on 18 of 20 Concrete splits. It reduced mean width by 5.4% relative to fixed SA-CQR and 10.9% relative to CQR-r at similar marginal coverage, while largely recovering standard CQR performance. The two simulations gave no clear advantage over standard CQR. Those findings use the original research settings and are separate from the Diabetes demonstration.

## Limitations

Adaptive selection needs enough proper-training rows to obtain finite internal thresholds. At 90% coverage the default partition needs at least 27 proper-training rows. At 95% it needs at least 57. The final calibration requirement is separate. Small validation samples can make the selected weight sensitive to the partition. The coverage guarantee depends on exchangeability and gives no subgroup or conditional guarantee. Width and interval score depend on the dataset, fitted model, and selected weight. Cross-platform numerical identity and full scikit-learn estimator compliance are outside the verified scope. Tests ran on Python 3.12 on macOS arm64, including the declared dependency floors.

## Citation

Cite Yi Liu, *ascqr: Adaptive Shrinkage Conformalized Quantile Regression*, version 0.1.0. [Citation metadata](CITATION.cff). The [methodology references](docs/methodology.md#references) credit the original CQR and CQR-r papers.

## License

MIT, with upstream CQR attribution and the original license notice included in both distributions. [Package license](LICENSE) · [Upstream notice](NOTICE).

## Development and release

Install `.[development]` to run `python -m pytest`. The two Phase 4 equivalence tests use the sibling `cqr_project` or the path set in `ASCQR_RESEARCH_DIR`. The wheel and normal API use independent package code and dependencies. [Manual build, GitHub, and PyPI release steps](docs/release.md).
