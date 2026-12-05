# Changelog

All notable changes to this skill are documented here.
Format follows [keep-a-changelog](https://keepachangelog.com/);

## 2026-12-05

### Changed

- Docstrings follow the numpy style package-wide (summary on the opening
  line, `Parameters` / `Returns` / `Raises` sections, one `name : type`
  entry per parameter) and every comment is English. Docstrings that
  disagreed with the code now describe the code.
- "Same unit" for a list of Quantity scalars added under a new,
  undeclared name is now judged as written (by the unit's hash):
  `kg` and `1000 g` are different units and raise ValueError;
  previously astropy's `==` accepted them as one unit.
- `is_float` / `is_int` / `is_bool` / `is_real_number` take `kind=`
  (keyword-only) instead of `_type=`: `None` (default), `'scalar'` or
  `'array-like'`. The array-like check now reads every array-like through
  `np.asarray` (tuple, 0-d ndarray, pandas/jax arrays, ...), a bool is no
  longer an int, and every numpy scalar width counts (float16, uint).
- `allowe_small_n` (feature-subset search, `search_combination_*`,
  `Dataset.search_combination_*`) is renamed `allow_small_n`; the
  `parse_inequality` parameter `inequaliyt_string` is renamed
  `inequality_string`.
- The sklearnex switches `EX_AVAILABLE` / `USE_EX` live only in
  `asa.sklearn_tools.auto_tune` (`get_rf_class(problem_type)` picks the
  estimator); `asa.correlation_methods` no longer defines its own copies —
  monkeypatch `asa.sklearn_tools.auto_tune.USE_EX` to disable sklearnex.
- `get_ODR` guards zero errors with the same `eps` as `get_ODR_nd` (a zero
  error no longer gives an infinite weight) and returns the scipy ODR
  output under `results` like `get_ODR_nd`.
- `match_P_1d` default `P_atol` is 1e-3 (as `control_1d`), was 0.
- `match_N_1d` / `match_N_nd` take `random_state` keyword-only.
- `asa.linear_model` is a real package: the former single module
  `linear_model.py` is split into `asa.linear_model.model` (line model,
  bootstrap envelope, string formatting), `asa.linear_model.regression`
  (OLS/WLS/ODR, bootstrap OLS, the 1D suite, `xy2logxy`) and
  `asa.linear_model.posterior` (`get_ans_posterior`, `maximum_likelihood`,
  `mcmc_posterior`); `asa.linear_model.__init__` exports nothing — import
  from the concrete module.
- `linear_model.preprocess` and `plot_utils.prepare_data` are replaced by
  one entry, `asa.utils.prepare_data(*args, arg_names=, to_transpose=)`
  (asarray, joint NaN/inf removal, empty check); the regression fitters
  now raise ValueError when no sample is left.
- More optional parameters are keyword-only: `get_OLS` / `get_WLS` /
  `get_WLS_nd` (`return_res`), `get_ODR` (`x_err`, `y_err`, `return_res`),
  `xy2logxy`, `get_with_err_str`, `get_err_str`, `get_ans_posterior`.
- The keyword-only rule now covers the whole package: the remaining
  optional positional parameters are keyword-only too — `kraskov_mi`,
  the `BasicDataset` accessors (`get_data_by_name(name, subsample=,
  with_unit=)`, `get_label_by_name`, `get_subsample`,
  `random_subsample`, `summary`, ...), `is_inequality`,
  `Labels.get`, `auto_subplots(figshape=, figsize=, dpi=)`, the
  `PlotDataset` facades (`broadcast=`, `axes=`, `subplots_kwargs=`),
  `sample_until_convergence(verbose=)`, `loess_smooth`,
  `lda_loop(n_loop=)`, the `asa.uncertainty` functions
  (`with_value=`, `a=`), `GaussianMixture` and the `PCA_QT_*`
  constructors (all keyword), and `asa.utils` `balance_class`,
  `remove_bad`, `deduplicate`, `ensure_parameter_spec`. Leading data
  arguments stay positional even when defaulted (`ds.corner([...])`,
  `Labels({...})`), and the sklearn protocol `fit(X, y)` keeps `y`
  positional.
- `asa.weighted_statistic`: every parameter after `x` is keyword-only —
  `quantile(x, *, w=, q=0.5, N_min=2, axis=None)`; the former positional
  order `quantile(x, w, q)` is gone. Every function takes `axis=` (None =
  the whole array, an int reduces along it). `quantile` returns an
  ndarray shaped like `q` (a scalar `q` gives a 0-d array), accepts a
  sequence of levels, drops samples with a non-finite value or weight and
  gives NaN to a slice with fewer than `N_min` clean samples. The
  callables returned by `asa.binning_methods.get_stat_method` take `w` by
  keyword.
- `std_std` is `s / 2 * sqrt(2 / (N_eff - ddof))` (delta method on the
  variance); the former factor `sqrt((N**2 - 1) / (N - ddof)**2 - 1)` was
  NaN at ddof=0. The default `ddof` is back to 0, consistent with `std`
  and `std_mean`.
- `std_median` (and the `'std_median'` statistic of `bin_1d` /
  `plot_trend`): the kernel-density bandwidths `'silverman'` (default)
  and `'scott'` are computed from the data's own scale. Before, the
  bandwidth ignored the scale of the data and gave wrong standard errors
  for data not of order unity (`std_median(3 + 1e6 * x)` returned NaN;
  it is now `1e6 * std_median(x)`). On a standard-normal sample of 200
  the estimate is about 6 % above the Monte-Carlo standard error.
- `plot_contour` is built on `asa.binning_methods.density_2d` /
  `contour_levels` and loses its `quiet` parameter: the "too few points
  to create valid contours" notice is a logged warning (emitted by
  `contour_levels`, logger `asa.binning_methods`).
- `plot_corner` is the package's own corner plot with the same options
  (weights, truths, quantile lines, titles, `range`, per-dimension
  `bins`, smoothing, `reverse`, ticks, overplot through `fig=`, the
  `plot_add` / `plot_add_1d` hooks). A column without dynamic range no
  longer raises: a warning is logged and the dimension gets the default
  range of +/- 0.5. `verbose` / `quiet` are gone, `extents` is `range`,
  and the input validation raises `ValueError`.
- `plot_trend(y_method=None)` with a std-based `fbetween_method` raises
  `ValueError` up front (it used to fail with a `TypeError` deep inside).
- `bin_2d` and `plot_heatmap` default to `min_data=1` like `bin_1d`.
- `find_contour_outliers(x, y, level, *, return_checker=True, **kwargs)`
  takes `return_checker` by keyword and logs its messages instead of
  printing.
- `plot_confusion_matrix(y_true, y_pred, *, labels=None,
  display_labels=None, normalize=None, ...)` is a general
  confusion-matrix heatmap: rows are `y_true` and columns `y_pred` (were
  `y_A` / `y_B`); `normalize` is 'true' (recall), 'pred' (precision),
  'all' (joint) or None (the raw counts, the new default); `labels` is
  the class label set and order (sklearn's meaning: a class that never
  occurs keeps a zero row and column), `display_labels` names the
  classes on the ticks (what the old `labels` did); the conditionals
  P(true | pred) / P(pred | true) and the class frequencies are off by
  default (`show_conditionals`, `show_marginals`), the lift is
  `show_lift`; `cmap` takes a Colormap, `vmin` / `vmax` / `colorbar`
  control the color, `xlabel` / `ylabel` / `title` the texts; `figsize`
  is gone (the figure is the caller's, see `get_subplots`). Example:
  `example/plot/confusion_matrix_plot.ipynb`.

### Added

- `control.match_N_nd(x_parent, N_target, edges, random_state=...)`: the
  N-dimensional count matching (per-cell draws in a product grid), before
  an input-validating stub.
- `SphericalCoordinatesTransformer.jacobian(r, angles)`: the analytic
  per-sample Jacobian of the spherical-to-Cartesian map, before an
  identity-matrix placeholder.
- `asa.binning_methods.density_2d(x, y, *, bins=20, range='auto',
  auto_p=None, weights=None, kde_smooth=False, smooth=None)` returns
  `(H, x_edges, y_edges)`: the 2-D density behind `plot_contour` — the
  (weighted) histogram, a gaussian_kde evaluated at the bin centers or a
  Gaussian-smoothed histogram; non-finite samples and weights are dropped.
- `asa.binning_methods.contour_mass_fractions(levels)` and
  `contour_levels(H, *, levels=5)`: the mass fractions `1 -
  exp(-0.5 sigma**2)` of a sigma ladder (or the given fractions) and the
  density thresholds whose contours enclose them.
- `asa.plot_methods.get_subplots`, `split_ax`, the `Jitter` family,
  `jitter_data`, `resolve_cmap`, `xy2ij_imshow` and `get_color_cycle()`
  are exported from `asa.plot_methods` (its declared public API).
- A second test type `probe` (numerical experiments on the statistical
  estimators, `test/probe/`), deselected by default through `pytest.ini`;
  run it with `pytest -m probe`.

### Removed

- `asa.Bcorner` (the vendored corner.py): `corner` is `plot_corner` (or
  `ds.corner`), `hist2d` is `plot_contour`, `quantile` is
  `asa.weighted_statistic.quantile`.
- `asa.plot_methods` no longer re-exports `ColorCycler`,
  `trend_color_cycle`, `scatter_color_cycle`, `prepare_data` (now
  `asa.utils.prepare_data`) or `loess_2d_map` (it lives in
  `asa.loess2d`); the import-time constant `COLOR_CYCLE` is replaced by
  `get_color_cycle()`, which follows a later `plt.style.use(...)`.

### Fixed

- `plot_corner(labels=...)` with a length different from the number of
  dimensions raises `ValueError` ("Dimension mismatch"); a shorter list
  used to fail with an `IndexError` in the styling code and a longer one
  was truncated silently.
- `contour_levels` (hence `plot_contour` and `plot_corner`) on a density
  with a single occupied bin, or whose coincident thresholds sit at the
  maximum, returns an even ladder inside the field instead of failing
  (`plot_contour` with four samples used to raise "Input array must be
  sorted"); the spread of coincident thresholds stays below the maximum
  of the field. A uniform field raises `ValueError` ("no density
  contrast").
- pandas 3 compatibility: `ds[name] = value` on an existing column
  replaces the column, so the column takes the dtype of the value (a bool
  mask stays bool; pandas 3 refused to write a bool array into a numeric
  column in place).
- scikit-learn >= 1.7 compatibility: `GaussianMixture._m_step` accepts
  the `xp` argument the sklearn fit loop passes (ignored; the step is
  numpy-only).
- `plot_errorbar` with a string `norm` raises `ValueError` ("Unknown norm
  name ...") for a name that is not a matplotlib scale, with the same
  message on every matplotlib version.
- `plot_confusion_matrix` raises `ValueError` on empty `y_true` /
  `y_pred` (scikit-learn 1.9 refused the empty input itself).

## 2026-12-03

### Changed

- Optional parameters are keyword-only across the package: functions
  with more than five parameters keep only their data arguments
  positional (new hard rule R5 and a pitfalls entry). Calls that passed
  optional arguments positionally now raise TypeError.
- The `get_RF_importance` return-shape entry was stale: both importance
  types return a plain ndarray; the permutation Bunch is only the
  trailing `return_more` element.
- A list of Quantity scalars added under a new, undeclared name is no
  longer merged into a common unit by astropy: all elements must carry
  the same unit (that unit is registered), otherwise ValueError. Under
  a declared name every element is converted to that unit. The same
  rules now apply to a sequence of Quantity scalars assigned to an
  existing column.

### Fixed

- `plot_errorbar(..., norm="log")` raised TypeError: a string `norm`
  now gives the Normalize of the named matplotlib scale over
  `[vmin, vmax]` (the `c` extrema by default), as `plot_scatter` does
  through matplotlib; an unknown name raises ValueError.
- Asymmetric error bars in the (2, N) convention raised ValueError in
  the color-coded paths (`plot_errorbar(c=...)`, `plot_scatter(z=...)`)
  while the plain path accepted them; all paths now accept (2, N).
- `plot_trend(fbetween_bad_policy="zero")` drew the band on a stale or
  missing x array when no y error bars were drawn; the band now always
  spans the bin centers of the trend.
- `bin_1d(..., quantile=True, bins="auto")` failed deep inside numpy
  with a casting error; a numpy bin-name string is now rejected with a
  TypeError up front.
- `bin_2d` raised ValueError on NaN/inf coordinates while `bin_1d`
  excludes bad samples; it now excludes them too (identical results on
  clean data).
- `weighted_statistic.std_std` returned NaN for its default `ddof`
  (the default is now 1); `std_mean` / `std_median` / `std_std` and
  `get_MI` now accept array-like input like their siblings.
- `get_WLS_nd(..., return_res=True)` returned the ODR-style tuple; it
  now returns the statsmodels results object.
- `ContourChecker` drew its contour on the caller's current axes and
  closed the caller's figure; it now uses a private figure.
- Unknown metric / order / problem_type arguments raise ValueError in
  `search_combination_OLS`, `get_string` and
  `Dataset.search_combination_RF` (were UnboundLocalError or None).

## 2026-11-09

### Changed

- Skills root moved from the repository root (`skills/`) into the
  importable package (`asa/skills/`): an installable package ships its
  skills with the distribution, so consumers reach them from the
  installed package, not from a checkout-only directory. The deployment
  guide moved with the root and is now `asa/skills/SKILL-DEPLOY.md`
  (formerly the container's `deploy_guide.md`), rewritten for the
  installed-package consumer; `python -m asa.skills` prints the skills
  directory. `package_data` in `setup.py` carries the tree in
  distributions. Skill content unchanged.

## 2026-10-09

### Added

- Initial skill: retrieval-map SKILL.md with module map and hard rules.
- `references/dataset.md` — construction, name expressions, subsample
  strings, rows/columns, ML facades.
- `references/regression.md` — estimator selection table, result-dict
  reading, error formatting, uncertainty propagation.
- `references/statistics.md` — binning, weighted/robust stats,
  correlation/MI, matching, shrinkage, outliers, LOESS, emcee, saver.
- `references/ml.md` — RF importance, feature-subset search, LDA,
  sklearn wrappers.
- `references/plotting.md` — array-level functions, plot utils,
  dataset facades, vendored corner plots.
- `references/pitfalls.md` — verified sharp edges.
- `meta.yaml` + `deploy_guide.md` beside the skill container.
