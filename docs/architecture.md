# Architecture

## Data layer: `asa.dataset`

The `BasicDataset` class wraps a `pd.DataFrame` with metadata dictionaries keyed by column name: `.labels`, `.ranges`, `.unit_labels`, `.units` (astropy `u.Unit`). Column names support expressions like `"x_snr"` (auto-derived SNR from `x` and `x_err`), `"x_err"` (auto-derived error), and `"log10@x"` (operations applied on read via `OP_MAP`). The DataFrame holds plain numbers; astropy units are metadata touched only at the two canonical column entries — `add_col` (add-new: convert to a declared unit or register the Quantity's unit) and `_update_col` via `__setitem__` (modify-existing: convert to the declared unit) — plus the constructor (object-dtype Quantity columns run through the add rule) and `get_data_by_name(..., with_unit=True)`. The update entry replaces the column: the value's dtype wins (a bool mask stays bool). See [dataset-units.md](dataset-units.md) for the full unit model.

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
- `plot_corner(xs, ...)` — the package's own corner plot on `get_subplots`: a 1-D histogram per dimension on the diagonal (`_corner_diagonal`), the `plot_contour` density of every pair below it (`_corner_panel`), the per-figure settings in a `_CornerStyle` NamedTuple, the argument validation in `_corner_samples` / `_corner_weights` / `_corner_range` / `_corner_per_dimension`; messages go through the logger `asa.plot_methods.plot_methods`
- `plot_contour(x, y, ...)` — layers over `asa.binning_methods.density_2d` / `contour_levels`: data points, white base fill, filled contours or density pcolor, contour lines (`_plot_density_field`, the bin-center field padded by two cells on each side in `_pad_density`); a dimension without dynamic range gets the default range with a logged warning instead of raising
- `plot_confusion_matrix(y_true, y_pred, ...)` — confusion-matrix heatmap (rows `y_true`, columns `y_pred`): the raw counts or a normalized view, optional conditional probabilities, lift and class frequencies; `_confusion_table` validates and collects the counts and the derived probabilities in a `_ConfusionTable`

`trend_color_cycle` / `scatter_color_cycle` are module-level `ColorCycler` instances (internal, not exported) that auto-advance colors per axes; `get_color_cycle()` reads the current rcParams color cycle at call time. `asa.plot_methods.__init__` is the public API of the plotting layer on purpose (the plot functions plus the `plot_utils` helpers); internal building blocks stay in their defining modules.

## Core statistical utilities

- `asa.binning_methods` — `bin_1d()` and `bin_2d()` support arbitrary x/y statistics (`mean`, `median`, `std`, `std_mean`, `std_median`, `q:0.XX` for quantiles). Use `bin_1d(x, y, x_statistic=['mean'], y_statistic=['median', 'q:0.16', 'q:0.84'])` to get everything in one pass. Also `get_epdf()` for empirical PDF with Poisson confidence intervals, and the 2-D density stack shared by `plot_contour` and `find_contour_outliers`: `density_2d()` (histogram, gaussian_kde at the bin centers, Gaussian-smoothed histogram), `contour_mass_fractions()` and `contour_levels()` (the thresholds enclosing given mass fractions of a density). `bin_1d` and `bin_2d` both default to `min_data=1`.
- `asa.robust_statistic.sigma_clip()` — iterative sigma clipping with optional weights and quantile-based std.
- `asa.weighted_statistic` — weighted `mean`, `median`, `std`, `std_mean`, `std_median`, `std_std`, `quantile`; every parameter after `x` is keyword-only, every function reduces the whole array (`axis=None`) or one axis. Weights are reliability weights for the moments (effective sample size `(sum w)**2 / sum(w**2)`); `quantile` sorts the samples against their cumulative weight (numpy's linear percentile for equal weights), drops non-finite samples and weights, and NaNs slices under `N_min`. `std_median` fits one kernel density per slice with a Silverman bandwidth scaled to the data.
- `asa.control.control_1d()` — distribution matching between two samples (match by count or probability in bins); `match_N_nd()` draws prescribed per-cell counts from an N-dimensional sample.
- `asa.outlier_finder` — contour-based outlier detection: `find_contour_outliers` takes its contour value from `contour_levels` and returns a bool array that is True for the samples inside the contour (the outliers are False); `ContourChecker` logs (logger `asa.outlier_finder`) when no contour exists at a level.
- `asa.Bcorner` is removed: no vendored code remains; the 2-D density and the corner plot are the package's own implementations.
- `asa.empirical_bayes.shrink` — empirical Bayes shrinkage estimators.

## ML & feature selection

- `asa.correlation_methods` — `get_RF_importance()` (Gini or permutation, with optional sklearnex Intel acceleration), `get_correlation_coefficients()` (Spearman/Pearson/Kendall), `get_MI()` (KSG mutual information estimator with optional robust scaling via differential evolution).
- `asa.feature_selection_methods` — exhaustive combinatorial search for best feature subset using OLS or Random Forest (regression or classification).
- `asa.sklearn_tools.auto_tune` — `get_RF_CVS()` for grid/randomized cross-validated RF hyperparameter search.

## Key conventions

- **Signatures**: functions take their data arguments (samples, names, axes) positionally — a leading data argument stays positional even when it has a default (`ds.corner([...])`, `auto_subplots(n1, n2)`) — and everything from the first optional parameter on keyword-only; the sklearn protocol methods `fit(X, y)` / `fit_transform(X, y)` keep `y` positional. The dataset constructors also keep `names` and `labels` positional.
- **NaN/Inf handling**: The regression fitters and the plot functions clean their inputs through `utils.prepare_data(*args, arg_names=, to_transpose=)` — `np.asarray`, joint removal of bad samples (`remove_bad`), and a `ValueError` when an argument is left empty; binning goes through `binned_statistic_robust()` / `binned_statistic_2d_robust()`, which run scipy on the finite samples and give the excluded (non-finite) samples the bin number `-1`; finite samples outside the range keep scipy's numbering (0 below it, the number of edges above it).
- **String-to-list normalization**: `string_to_list(x)` wraps a single string in a list but leaves lists/arrays alone — used pervasively for multi-name APIs.
- **Type predicates**: `is_float` / `is_int` / `is_bool` / `is_real_number(x, kind=None)` share one base check (`_is_of_scalar_type`); `kind='scalar'` accepts only a single value, `kind='array-like'` only an array-like (anything `np.asarray` reads), judged by its values. A bool is neither an int nor a real number.
- **Kwargs defaults**: `set_default_kwargs(kwargs, **defaults)` shallow-copies and fills defaults — never mutates the caller's dict.
- **`range` / `auto_p` pattern**: Range can be `None` (min/max), `'auto'` (percentile-based), a `[min, max]` pair, or a list of per-dimension specs. `auto_set_range(*args, _range, auto_p)` normalizes all forms.
- **Return dicts**: Statistical functions return dicts with descriptive string keys rather than tuples, making results self-documenting.
- **Docstrings and comments**: numpy style (summary on the opening line, `Parameters` / `Returns` / `Raises` sections, one `name : type` entry per parameter — ruff D417 checks it); comments are English.
- **Tests**: two types — the default suite, and the `probe` marker (`pytest -m probe test/probe`, deselected by default through `pytest.ini`): numerical experiments that check whether the statistical estimators are reasonable (Monte-Carlo standard errors, weight semantics, equivariance).
