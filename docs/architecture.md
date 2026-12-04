# Architecture

## Data layer: `asa.dataset`

The `BasicDataset` class wraps a `pd.DataFrame` with metadata dictionaries keyed by column name: `.labels`, `.ranges`, `.unit_labels`, `.units` (astropy `u.Unit`). Column names support expressions like `"x_snr"` (auto-derived SNR from `x` and `x_err`), `"x_err"` (auto-derived error), and `"log10@x"` (operations applied on read via `OP_MAP`). The DataFrame holds plain numbers; astropy units are metadata touched only at the two canonical column entries — `add_col` (add-new: convert to a declared unit or register the Quantity's unit) and `_update_col` via `__setitem__` (modify-existing: convert to the declared unit) — plus the constructor (object-dtype Quantity columns run through the add rule) and `get_data_by_name(..., with_unit=True)`. See [dataset-units.md](dataset-units.md) for the full unit model.

**Subsampling system** — `get_subsample()` accepts `None` (all), a bool array, an int array (indices), or a **string** that can be:
- A boolean column name
- An inequality expression like `"x > 3 & (y < 2 | z == 1)"` — parsed into an eval'd command that calls `get_data_by_name()` for each referenced column
- Combined with `~`, `&`, `|` and `[`/`]` brackets

`Dataset` extends `BasicDataset` → `PlotDataset` and adds ML methods: `get_RF_importance()`, `get_LDA_projection()`, `search_combination_OLS()`, `search_combination_RF()`.

## Linear regression: `asa.linear_model`

The package `__init__` exports nothing; import from the concrete module. `asa.linear_model.model` holds the line model and its formatting (`get_linear_model`, the bootstrap envelope, `get_string` / `get_with_err_str` / `get_err_str`); `asa.linear_model.regression` the fitters; `asa.linear_model.posterior` the likelihood-based inference (`get_ans_posterior`, `maximum_likelihood`, `mcmc_posterior`).

Functions follow a consistent pattern — each returns a dict with parameter tuples `(value, error)`, a `func` callable, and residual std:
- `get_OLS(x, y)` / `get_OLS_nd(X, y)` — statsmodels OLS with HC1 robust errors
- `get_WLS(x, y, y_err)` / `get_WLS_nd(X, y, y_err)` — weighted least squares
- `get_ODR(x, y, x_err=, y_err=)` / `get_ODR_nd(X, y, X_err=..., y_err=...)` — scipy ODR (orthogonal distance regression handling errors in both axes); both also return the scipy output as `results`
- `get_OLS_bs(...)` — bootstrap-resampled OLS with median/percentile intervals
- `maximum_likelihood(x, y, x_err, y_err, ...)` — MLE with intrinsic scatter `sig_int`
- `mcmc_posterior(...)` — emcee-based MCMC for the same model
- `get_linear_regression(x, y, x_err, y_err)` — runs all regression methods and returns a dict of all results

## Plotting: `asa.plot_methods`

Functions accept `ax=` (defaults to `plt.gca()`), `range=`/`auto_p=` for axis limits, and `weights=`. Key functions:
- `plot_trend(x, y, bins=20, ...)` — binned trend with errorbars and fill-between
- `plot_scatter(x, y, z=..., ...)` — scatter with optional color-coding, KDE coloring, LOESS smoothing, error bars
- `plot_heatmap(x, y, z, ...)` — 2D binned heatmap (pcolor or contour)
- `plot_corner(xs, ...)` — wrapper around `asa.Bcorner.corner`
- `plot_contour(x, y, ...)` — wrapper around `asa.Bcorner.hist2d`

`trend_color_cycle` / `scatter_color_cycle` are module-level `ColorCycler` instances (internal, not exported) that auto-advance colors per axes; `get_color_cycle()` reads the current rcParams color cycle at call time. `asa.plot_methods.__init__` is the public API of the plotting layer on purpose (the plot functions plus the `plot_utils` helpers); internal building blocks stay in their defining modules.

## Core statistical utilities

- `asa.binning_methods` — `bin_1d()` and `bin_2d()` support arbitrary x/y statistics (`mean`, `median`, `std`, `std_mean`, `std_median`, `q:0.XX` for quantiles). Use `bin_1d(x, y, x_statistic=['mean'], y_statistic=['median', 'q:0.16', 'q:0.84'])` to get everything in one pass. Also `get_epdf()` for empirical PDF with Poisson confidence intervals.
- `asa.robust_statistic.sigma_clip()` — iterative sigma clipping with optional weights and quantile-based std.
- `asa.weighted_statistic` — weighted `mean`, `median`, `std`, `std_mean`, `std_median`, `std_std`, `quantile`.
- `asa.control.control_1d()` — distribution matching between two samples (match by count or probability in bins); `match_N_nd()` draws prescribed per-cell counts from an N-dimensional sample.
- `asa.outlier_finder` — contour-based outlier detection using 2D histogram density levels.
- `asa.empirical_bayes.shrink` — empirical Bayes shrinkage estimators.

## ML & feature selection

- `asa.correlation_methods` — `get_RF_importance()` (Gini or permutation, with optional sklearnex Intel acceleration), `get_correlation_coefficients()` (Spearman/Pearson/Kendall), `get_MI()` (KSG mutual information estimator with optional robust scaling via differential evolution).
- `asa.feature_selection_methods` — exhaustive combinatorial search for best feature subset using OLS or Random Forest (regression or classification).
- `asa.sklearn_tools.auto_tune` — `get_RF_CVS()` for grid/randomized cross-validated RF hyperparameter search.

## Key conventions

- **Signatures**: functions take their data arguments (samples, names, axes) positionally and everything from the first optional parameter on keyword-only (the dataset constructors also keep `names` and `labels` positional). The plot functions were already built this way; the statistical, regression, ML and utility functions with more than five parameters follow the same rule.
- **NaN/Inf handling**: The regression fitters and the plot functions clean their inputs through `utils.prepare_data(*args, arg_names=, to_transpose=)` — `np.asarray`, joint removal of bad samples (`remove_bad`), and a `ValueError` when an argument is left empty; binning goes through `binned_statistic_robust()` which assigns binnumber `-1` to bad values.
- **String-to-list normalization**: `string_to_list(x)` wraps a single string in a list but leaves lists/arrays alone — used pervasively for multi-name APIs.
- **Type predicates**: `is_float` / `is_int` / `is_bool` / `is_real_number(x, kind=None)` share one base check (`_is_of_scalar_type`); `kind='scalar'` accepts only a single value, `kind='array-like'` only an array-like (anything `np.asarray` reads), judged by its values. A bool is neither an int nor a real number.
- **Kwargs defaults**: `set_default_kwargs(kwargs, **defaults)` shallow-copies and fills defaults — never mutates the caller's dict.
- **`range` / `auto_p` pattern**: Range can be `None` (min/max), `'auto'` (percentile-based), a `[min, max]` pair, or a list of per-dimension specs. `auto_set_range(*args, _range, auto_p)` normalizes all forms.
- **Return dicts**: Statistical functions return dicts with descriptive string keys rather than tuples, making results self-documenting.
