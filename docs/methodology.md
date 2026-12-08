# Methodology

Let the target coverage be `c` and the nominal quantile levels be `(1-c)/2` and `1-(1-c)/2`. A quantile random forest estimates the endpoints and sorts the fitted pair before calibration. SCP instead calibrates the absolute residual of a mean random forest. For CQR the signed error is:

```text
E(x, y) = max(q_lower(x) - y, y - q_upper(x))
w(x) = max(q_upper(x) - q_lower(x), 1e-8)
s_lambda(x) = (1 - lambda) * mean_training_width + lambda * w(x)
score_lambda(x, y) = E(x, y) / s_lambda(x)
```

The training width mean is computed from floored widths on proper-training rows. Calibration takes the `ceil((m + 1) * c)`-th smallest score among `m` calibration observations, using `+inf` when the requested rank is `m + 1`. Inversion gives `[q_lower(x) - Q*s_lambda(x), q_upper(x) + Q*s_lambda(x)]`. Negative scores and corrections are retained. A reversed calibrated pair represents the empty set. At `lambda=0`, the constant scale cancels from the correction and recovers CQR. At `lambda=1`, the width floor gives the implemented version of CQR-r. Fixed SA-CQR defaults to `lambda=0.5`.

## Adaptive selection

For each of three seeded internal partitions by default, allocate the floor of half of the proper-training rows to temporary fitting, the floor of a third to internal calibration, and the remainder to validation. Fit the forest and compute the width mean on the temporary fit sample. Calibrate each weight on the internal calibration set and evaluate on the separate validation set. Minimize mean validation score across partitions, using the smaller weight when scores coincide within `rtol=1e-10, atol=1e-12`. Refit the forest on all proper-training rows, compute the full fitted width mean, and apply final calibration with the selected weight fixed. Freezing a weight requires no data from the outer calibration or test sets.

For ordered finite endpoints, the validation loss is the ordinary Winkler score, equal to the sum of the lower and upper endpoint pinball losses multiplied by `2/(1-c)`. Phase 4 uses that endpoint-loss expression for crossed calibrated endpoints too, so internal selection retains it for empty sets. Public evaluation reports the ordinary score as undefined (`NaN`) when any evaluated interval is empty. This distinction preserves the validated selector while keeping the public Winkler metric interpretable.

## Coverage

Conditional on all proper-training observations and independent fitting randomness, the selected weight, fitted quantile functions, and positive scaling function are fixed. If the `m` calibration pairs and a new test pair are exchangeable conditional on that information, their scores are exchangeable under the common fixed score function. The test rank among `m + 1` scores with random tie-breaking is uniform. A rank at most `ceil((m + 1) * c)` implies that the test score is at most the threshold, and ties can increase coverage. By positivity of the scale this is exactly interval membership, giving marginal coverage at least `c`. The unbounded threshold includes every finite response. QR skips calibration and has no such guarantee. The rank argument gives no ordering of expected widths or scores across methods.

## Phase 4 equivalence

The public defaults use nominal quantiles. The test reproduces two original AS-CQR splits with these estimator settings and the original explicit outer calibration sets. Both use `coverage=0.90`, `n_selection_splits=3`, the default five weights, and `n_jobs=2`.

| Setting | `random_state` | `forest_random_state` | Trees | Leaf minimum | `scale` |
| --- | ---: | ---: | ---: | ---: | --- |
| Appendix B simulation, seed 3 | 3 | 0 | 100 | 40 | `False` |
| Concrete, seed 9 | 9 | 1 | 1,000 | 1 | `True` |

Pass `quantile_tuning=dict(validation_fraction=0.10, random_state=0, max_shift=0.10, n_pairs=4, coverage_factor=0.90)` for Appendix B or `quantile_tuning=dict(validation_fraction=0.05, random_state=1, max_shift=0.30, n_pairs=10, coverage_factor=0.85)` for Concrete. This optional holdout search follows the original CQR repository's nested quantile grid. It stops when the next candidate fails the training holdout coverage floor or fails to reduce width. When `forest_random_state` is omitted it inherits `random_state`. With `scale=True`, feature standardization and mean-absolute-response scaling are learned from each relevant fit subset, including during adaptation, and outputs are restored to original response units. The equivalence check divides Concrete widths, endpoints, and interval scores by the response scaling divisor for comparison with the research's normalized units.

```sh
ASCQR_RESEARCH_DIR=/path/to/cqr_project PYTHONDONTWRITEBYTECODE=1 \
  python -m pytest -s tests/test_research_equivalence.py
```

With the sibling `cqr_project`, the path override is optional. These tests check the chosen weight, validation scores, calibration threshold, quantile levels, test bounds, coverage, mean width, and score. The research data are accessed only by the equivalence tests.

## References

- Romano, Patterson, and Candès (2019). *Conformalized Quantile Regression*. [NeurIPS paper](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html) · [Reference implementation](https://github.com/yromano/cqr).
- Sesia and Candès (2020). *A comparison of some conformal quantile regression methods*. [Stat](https://doi.org/10.1002/sta4.261).
- Meinshausen (2006). *Quantile Regression Forests*. [JMLR](https://www.jmlr.org/papers/v7/meinshausen06a.html).
- Winkler (1972). *A Decision-Theoretic Approach to Interval Estimation*. [JASA](https://doi.org/10.1080/01621459.1972.10481224).
