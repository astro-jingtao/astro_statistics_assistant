# Verified Sharp Edges

Behaviors confirmed against the current code (with regression tests
where noted). Check here before debugging library internals; if a
surprise is not listed, verify against the module docstring and tests
before assuming a bug.

## `get_RF_importance` return shapes

Both `importance_type` values return `feature_importance` as a plain
ndarray `(n_features,)` (`feature_importances_` for `'gini'`,
`importances_mean` for `'permutation'`). The full permutation
**Bunch** (`importances_mean`, `importances_std`, `importances` of
shape `(n_features, n_repeats)`) is only the trailing element of the
`return_more=True` tuple, and is `None` for `'gini'`.
`get_RF_importance_bootstrap` therefore stacks plain arrays either
way.

## `Bcorner.corner` with 1-D samples and a provided figure

`corner(x_1d, fig=existing_fig)` raises
`AttributeError: 'numpy.ndarray' object has no attribute 'hist'`.
One-dimensional samples plot fine into a **new** figure; the failure
is specific to passing `fig=` (axes-shape assumption mismatch inside
the vendored code). Overlay 1-D posteriors by plotting into the axes
yourself, or use 2-D samples.

## LOESS periodic mode requires coordinates in `[0, boxsize)`

`LOESS2D(..., boxsize=b)` delegates the periodic requirement to
scipy's KDTree: coordinates outside `[0, b)` raise
`ValueError` from scipy. Normalization keeps only its scale part in
this mode (each axis divided by its q84-q17 spread, x additionally by
`xy_ratio`; the median shift is dropped so coordinates stay in
`[0, b)`), so axes with different quantile spreads get automatically
rebalanced even under periodicity — neighbour choices differ from raw
coordinates when the spreads differ. Phase-like inputs in
[0, 1) or [0, 2π) are the intended use.

## Degenerate coordinate axes are zeroed, not errors

A coordinate column with no spread (quantiles 17% and 84% coincide)
contributes zero distance in `LOESS2D` — smoothing runs on the other
axis. This is defined behavior, not silent corruption; keep it in mind
when one axis is constant by construction.

## Contour tools vs out-of-range levels

`ContourChecker` / `find_contour_outliers` treat a level outside the
data range as "no contour": a warning is logged (logger
`asa.outlier_finder`) and every point is reported outside. Not an error
condition — check the logged contour level value when a result is
all-outside; an empty histogram (no samples inside the range) raises
`ValueError`.

## `Dataset` name expressions are live

`x_err`, `x_snr`, `log10@x` resolve on access. Two consequences:
- code unaware of the convention may shadow a real column
  (`x_err` as a plain column is fine, but then it IS the error source);
- subsample strings evaluate names through the same resolver, so
  inequalities can reference derived quantities.

## Statistical functions return dicts

Unpacking positionally (`a, b = get_OLS(...)`) works only while the
key order is untouched. Use descriptive keys — they are the API.

## Optional parameters are keyword-only

Functions with more than five parameters (and every plot function)
take only their data arguments positionally; everything from the
first optional parameter on must be passed by keyword:
`get_ODR_nd(X, y, X_err=..., y_err=...)`, `sigma_clip(x, n_sigma=...)`,
`get_MI(x, y, k=...)`, `get_LDA_projection(x, y, n_components=...)`,
`LOESS2D(x, y, val, n_nbr, w=...)`, `get_subplots(nrows, ncols,
squeeze=...)`. A positional optional argument raises `TypeError`;
the message names the parameter. `Dataset(data, names, labels)` keeps
its first three arguments positional.

## pandas flat-list semantics (fixed, but worth knowing)

`BasicDataset.add_row([1, 2, 3])` appends one row (normalized via
`np.atleast_2d` since the fix); raw
`pd.DataFrame([1, 2, 3], columns=[...])` outside asa still means
"three rows of one column". When bypassing the dataset layer with
pandas, apply the same normalization.
