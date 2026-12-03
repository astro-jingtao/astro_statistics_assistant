---
name: asa-usage
description: Use the asa library (astro_statistics_assistant) for astronomical data analysis, statistics, and plotting instead of hand-rolling numpy/pandas/scipy code. Use when writing or debugging code that constructs BasicDataset/Dataset objects, subsamples or filters columns, handles units/labels/ranges, runs linear or orthogonal regression (OLS/WLS/ODR/bootstrap/MLE/MCMC), propagates uncertainties, computes binned or weighted statistics, correlations or mutual information, matches sample distributions, shrinks measurements, detects outliers, selects features or tunes random forests, or draws scientific plots (trend, scatter, heatmap, contour, corner, volcano, confusion matrix) — and when choosing which asa function fits a task, checking how a parameter behaves, or hitting a known sharp edge of the library.
---

# asa Usage

## Role

You are an agent writing analysis code on top of `asa` — a pandas-based
astronomy statistics library. Your job is to reach for the right asa
abstraction instead of reimplementing it, and to use the library's
conventions (name expressions, subsample strings, return dicts) fluently.

## Hard Rules

### R1 — Search here before writing raw numpy/pandas

Before hand-rolling binning, weighted statistics, regression, error
propagation, subsampling, or a plotting routine, check the module map
below. If asa has it, use it — its versions handle NaN/Inf removal,
weights, and edge cases consistently.

### R2 — Read the dataset layer before touching a `Dataset`

Column names in asa are expressions, not just keys: `"x_err"`,
`"x_snr"`, `"log10@x"` resolve on access. Subsample arguments accept
inequality strings. Code that ignores this misreads the whole API. Read
[references/dataset.md](references/dataset.md) first.

### R3 — Statistical functions return dicts

Most asa statistics return self-documenting dicts (descriptive string
keys) rather than tuples. Unpacking positionally breaks across versions;
index by key.

### R4 — Check the pitfalls file when something misbehaves

[references/pitfalls.md](references/pitfalls.md) lists verified sharp
edges (return shapes under `return_more`, vendored-code limits,
keyword-only options, periodic-coordinate requirements). Consult it
before debugging library internals.

### R5 — Pass optional arguments by keyword

Data arguments (samples, names, axes) are positional; everything from
the first optional parameter on is keyword-only across the package
(`get_ODR_nd(X, y, X_err=...)`, `sigma_clip(x, n_sigma=...)`). A
positional optional argument is a `TypeError`, not a silent
misbinding.

## Module Map

| Task | Module | Read when |
| ---- | ------ | --------- |
| Tabular data + metadata + subsampling | `asa.dataset` (`BasicDataset` → `PlotDataset` → `Dataset`) | Building, filtering, or extending a data table; any `*_by_name` call |
| Linear/orthogonal regression + result formatting | `asa.linear_model` | Fitting lines/planes, with or without errors in x and y |
| Error propagation | `asa.uncertainty` | Combining measurements with uncertainties (log/exp/power/ratio/sum) |
| Binned statistics + empirical PDFs | `asa.binning_methods` | Profiling y against binned x; histogram PDFs with Poisson intervals |
| Weighted statistics | `asa.weighted_statistic` | Means/medians/stds/quantiles under per-point weights |
| Robust statistics | `asa.robust_statistic` | Sigma clipping |
| Correlation + mutual information + RF importance | `asa.correlation_methods` | Scoring feature–target association |
| Distribution matching | `asa.control` | Making one sample's distribution match another's |
| Empirical Bayes shrinkage | `asa.empirical_bayes.shrink` | Denoising noisy measurements toward the prior mean |
| MCMC sampling | `asa.emcee_tools` | Sampling until autocorrelation-based convergence |
| Outlier detection | `asa.outlier_finder` | Density-contour membership tests in 2D |
| 2D local regression | `asa.loess2d` | Smoothing scattered (x, y, z) data |
| Feature selection / LDA | `asa.feature_selection_methods`, `asa.projection_methods` | Exhaustive feature-subset search, LDA projection loops |
| sklearn wrappers | `asa.sklearn_tools` | Quantile-transform PCA, spherical coordinates, GMM, RF tuning |
| Corner plots (vendored) | `asa.Bcorner` | Posterior corner plots, weighted quantiles |
| Plotting | `asa.plot_methods` (+ `PlotDataset` facades) | Any figure: trend, scatter, heatmap, contour, corner, volcano, confusion matrix |
| JSON with numpy types | `asa.saver` | Dumping results containing ndarrays/scalars to disk |
| Small helpers | `asa.utils` | String/flag/range/kwarg utilities used across the library |

Lookup order: this table (what exists) → the reference file for that
area (how it behaves) → the module's docstrings (exact signatures).

## The Two Working Surfaces

1. **Array level** — plain ndarray functions (`get_OLS(x, y)`,
   `plot_trend(x, y)`) when data lives in numpy arrays.
2. **Dataset level** — `Dataset` facades (`ds.trend('x', 'y')`,
   `ds.get_RF_importance(['x1', 'x2'], 'y')`) when data lives in a
   dataset: they resolve names, units, subsamples, and default axes
   styling. Prefer the facade when a dataset is already in hand.

## References

| File | Read when |
| ---- | --------- |
| [references/dataset.md](references/dataset.md) | Constructing datasets, name expressions, subsample strings, adding rows/columns, ML facades |
| [references/regression.md](references/regression.md) | Choosing OLS/WLS/ODR/bootstrap/MLE/MCMC; reading result dicts; formatting values with errors |
| [references/statistics.md](references/statistics.md) | Binning, weighted/robust stats, correlation/MI, distribution matching, shrinkage, outlier contours, LOESS, emcee |
| [references/ml.md](references/ml.md) | RF importance, feature selection, LDA, sklearn_tools wrappers, uncertainty propagation |
| [references/plotting.md](references/plotting.md) | Every plotting entry point, weights/subsample plumbing, vendored corner plots |
| [references/pitfalls.md](references/pitfalls.md) | Before debugging surprising behavior; before relying on an edge-case return type |

## Out of Scope

- Developing or modifying the asa library itself — that follows the
  project's own development workflow (tests, coverage, docs), not this
  skill.
- Choosing statistical methods for a science question — this skill is
  about using the library, not deciding the analysis.

## Environment

The skill assumes the `asa` package is importable in the target
project's environment (it is declared in `meta.yaml` as a `project-env`
requirement; verify at the point of use, install per the project's own
setup if missing).
