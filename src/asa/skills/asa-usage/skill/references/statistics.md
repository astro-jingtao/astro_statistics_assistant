# Statistics Recipes

## Binned statistics (`asa.binning_methods`)

- `bin_1d(x, y, x_statistic=..., y_statistic=...)` /
  `bin_2d(x, y, z, ...)` — statistics per bin; statistic names are
  strings: `'mean'`, `'median'`, `'std'`, `'std_mean'`,
  `'std_median'`, `'q:0.XX'` for quantiles. Lists of statistics are
  accepted, e.g.
  `bin_1d(x, y, x_statistic=['mean'], y_statistic=['median', 'q:0.16', 'q:0.84'])`.
- `binned_statistic_robust(x, values, statistic='mean', bins=10,
  range=None)` — the scipy-style primitive under them; bad values land
  in binnumber `-1` instead of poisoning their bin.
- `get_epdf(x, ...)` / `get_epdf_func(x, ...)` — empirical PDF with
  Poisson confidence intervals; the `_func` variant returns a callable.
- `get_stat_method(name)` — the name→callable registry behind the
  statistic strings (its callables take `w` by keyword).
- `bin_2d` leaves bins with at most one sample NaN (`min_data=1`, like
  `bin_1d`); `plot_heatmap` follows.
- `density_2d(x, y, bins=, range=, weights=, kde_smooth=, smooth=)` —
  the 2-D density on a bin grid: `(H, x_edges, y_edges)`, the histogram,
  a gaussian_kde evaluated at the bin centers, or a Gaussian-smoothed
  histogram; non-finite samples are dropped.
- `contour_levels(H, levels=5)` — density thresholds whose contours
  enclose given mass fractions of `H` (an int = number of Gaussian sigma
  contours, `contour_mass_fractions(n)`); `plot_contour` and
  `find_contour_outliers` are built on it. A field without mass raises
  `ValueError`.

## Weighted statistics (`asa.weighted_statistic`)

`mean` · `median` · `std` · `std_mean` · `std_median` · `std_std` ·
`quantile` — every parameter after `x` is keyword-only: per-point weights
`w=` (broadcast against `x`), `axis=` (default None = the whole array; an
int reduces along it, one result per slice), `ddof=` for `std`, `std_mean`
and `std_std` (default 0). `quantile(x, w=, q=0.5, N_min=2, axis=)` takes a
scalar or a sequence of levels `q`, returns an ndarray of `q`'s shape (plus
the slice shape with `axis`), drops samples with a non-finite value or
weight and gives NaN to a slice with fewer than `N_min` samples. Weights are
reliability weights for `std` / `std_mean` / `std_std` (effective sample
size `get_effect_sample_size(w) = (sum w)**2 / sum(w**2)`);
`std_std` is `s / 2 * sqrt(2 / (N_eff - ddof))`; `std_median` fits a kernel
density per slice with a Silverman bandwidth computed from the data's own
scale (`bandwidth=` accepts a float or `'silverman'` / `'scott'`).
`median(x, w=)` is the weighted median (a single clean sample is its own
median). `asa.utils.broadcast_arrays` aligns shapes beforehand when you
need the broadcast weights yourself.

## Robust statistics (`asa.robust_statistic`)

`sigma_clip(x, ...)` — iterative clipping, weights-aware, with a
quantile-based spread option.

## Correlation & information (`asa.correlation_methods`)

- `get_correlation_coefficients(x, y)` — dict with `spearmanr`,
  `pearsonr`, `kendalltau` entries (each a scipy result object).
- `get_MI(x, y, k=5, ...)` — KSG mutual-information estimator
  (cross-validated against the analytic Gaussian value);
  `is_qt=True` adds quantile-transform preprocessing, `robust=True`
  scales parameters by differential evolution.
- `get_RF_importance(x, y, problem_type, importance_type='gini', ...)`
  — random-forest feature importance; `add_random=True` appends
  permuted-y control columns so random features calibrate the zero
  level. **Return asymmetry:** `'gini'` returns an ndarray;
  `'permutation'` returns the sklearn Bunch
  (`importances_mean` / `importances_std` / `importances`). See
  [pitfalls.md](pitfalls.md).
- sklearnex (Intel) acceleration is used automatically when importable.

## Distribution matching (`asa.control`)

`control_1d(x_A, x_B, ...)` — the primary entry: resamples so sample A
matches sample B's 1D distribution, returning the row indices kept for
each side plus the matched target distribution and bin edges
(`dist_target` can be given explicitly or derived automatically via
`auto_method`). Underneath, `match_P_1d` / `match_N_1d` match a
prescribed density (`P`) or counts (`N`), and
`match_N_nd(x_parent, N_target, edges, random_state=...)` draws, cell by
cell of the product grid `edges` (one 1-D edge array per dimension), the
per-cell counts `N_target` from an (n_samples, n_dim) sample. Errors are explicit: a target nonzero
where the sample has no data, or no achievable match, raises
`ValueError`.

## Empirical Bayes (`asa.empirical_bayes.shrink`)

`shrink_gg(x_obs, x_err)` — Gaussian–Gaussian shrinkage: pulls noisy
measurements toward the sample mean proportional to their error bars.
The standard denoiser before fitting structure in measurement-dominated
data.

## Outliers (`asa.outlier_finder`)

`find_contour_outliers(x, y, level, *, return_checker=True, **kwargs)` —
builds a 2D density histogram (kwargs go to `np.histogram2d`), takes the
contour enclosing `level` of the points
(`asa.binning_methods.contour_levels`), and returns a bool array (True =
inside; `return_checker=True` also returns the `ContourChecker`). A level
beyond the data is logged as a warning and marks everything outside; a
histogram without mass raises `ValueError`. Messages go through
`logging` (logger `asa.outlier_finder`).

## LOESS (`asa.loess2d`)

`LOESS2D(x, y, val, n_nbr)` — callable smoother/interpolator over
scattered points (KDTree neighbors, tricube weights). `n_nbr` counts
neighbors when `>= 1`, else a fraction of N. Coordinates are quantile-
normalized (robust); `boxsize=` switches to periodic distance —
coordinates must then lie in `[0, boxsize)` (scipy requirement) and
normalization keeps only its scale part (each axis divided by its
q84-q17 spread, no median shift; the box is scaled identically);
`xy_ratio=` anisotropically weights the axes.
`loess_smooth(Z, ...)` applies it to a 2D map under a mask.

## MCMC (`asa.emcee_tools`)

`sample_until_convergence(p0, ...)` — emcee loop that grows the chain
until the autocorrelation-time criterion is met; a non-finite
autocorrelation estimate (short chains) counts as **not converged**,
never as convergence.

## Saver (`asa.saver`)

`JSONSaver.dump` / `load` — JSON roundtrip safe for numpy scalars,
ndarrays, and dicts containing them.
