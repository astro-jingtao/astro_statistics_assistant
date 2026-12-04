# Regression & Result Formatting (`asa.linear_model`)

All estimators work on 1D coordinate arrays; the `_nd` variants take
2D design matrices. Results are dicts with descriptive keys (parameter
entries as `(value, error)` tuples), a fitted callable, and residual
scatter — index by key, never by position.

The package `__init__` exports nothing: import from the concrete module —
`asa.linear_model.regression` (OLS/WLS/ODR fitting, bootstrap, the 1D
suite, `xy2logxy`), `asa.linear_model.posterior` (`get_ans_posterior`,
`maximum_likelihood`, `mcmc_posterior`), `asa.linear_model.model`
(`get_linear_model`, the bootstrap envelope, `get_string` /
`get_with_err_str` / `get_err_str`).

## Choosing an estimator

| Situation | Call |
| --------- | ---- |
| Plain least squares, robust (HC1) errors | `get_OLS(x, y)` / `get_OLS_nd(X, y)` |
| Weights / per-point y errors | `get_WLS(x, y, y_err)` / `get_WLS_nd(X, y, y_err)` |
| Errors in **both** axes (orthogonal distance) | `get_ODR(x, y, x_err=..., y_err=...)` / `get_ODR_nd(X, y, X_err=..., y_err=...)` |
| Bootstrap confidence intervals for the fit | `get_OLS_bs(...)` — resamples, reports median/percentile intervals |
| Intrinsic scatter, errors in both axes (MLE) | `maximum_likelihood(x, y, x_err, y_err, ...)` — fits `sig_int` alongside slope/intercept |
| Full posterior for the same model | `mcmc_posterior(x, y, x_err, y_err, ...)` — emcee sampler; priors via `log_prior` defaults |
| Everything at once | `get_linear_regression(x, y, x_err, y_err)` — dict of all methods' results |
| Linear-analytic posterior on coefficients | `get_ans_posterior(X, y, y_err=...)` |

Model convention: slope/intercept form `y = k * x + b`; `k0`, `b0`,
`sig_int0` name the MLE starting points. `get_ODR` and `get_ODR_nd` also
return the scipy ODR output under `results`; every fitter cleans its
input through `asa.utils.prepare_data` (asarray, joint NaN/inf removal,
ValueError when nothing is left).

## Reading results

Typical keys (per method): parameter tuples, the fitted `func`, and a
residual standard deviation. `get_linear_regression` nests one such
dict per method under the method's name.

## Formatting values with errors

| Call | Output |
| ---- | ------ |
| `get_with_err_str(value, err, format='.2f', err_style='pm_latex')` | `'$\pm$'-style value+error string for labels/legends` |
| `get_err_str(err, style='pm_latex', format='.2f')` | the error string alone (`pm_latex` / `pm_unicode` / `bracket`) |
| `get_string(k, b, ...)` | formatted slope/intercept line |

Use these for plot annotations so rounding and style stay consistent.

## Uncertainty propagation (`asa.uncertainty`)

Functions mirror the math ops, each with `(x, x_err)` in and
`(value, err)` out (`with_value=False` returns err only; `_snr`
variants take signal-to-noise instead of absolute errors):

`log` · `exp` · `power(a)` · `square` · `ratio(x, y, x_err, y_err)` ·
`multiply` · `sum(xs, x_errs, w=, a=)` (weighted combination).

`sample_based_propagation(func, ...)` propagates uncertainties through
an arbitrary callable by Monte Carlo sampling instead of the linear
approximation — use it when the transformation is strongly nonlinear.
