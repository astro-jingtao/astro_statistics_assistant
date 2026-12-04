"""Fitting y = k * x + b (or X @ coeffs + b): OLS, WLS, orthogonal distance regression, bootstrap-resampled OLS, the 1D suite, and the log-space data transform."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.odr import ODR, Data, Model
import statsmodels.api as sm

from asa.linear_model.model import get_linear_model, get_linear_model_interval_bs
from asa.utils import prepare_data


def get_OLS(x: np.ndarray, y: np.ndarray, *, return_res: bool = False) -> dict[str, Any] | Any:
    """Fit y = k * x + b with ordinary least squares (HC1 robust errors).

    Parameters
    ----------
    x : array_like
        Values of the independent variable, shape (N,); non-finite points
        are removed first.
    y : array_like
        Values of the dependent variable, shape (N,).
    return_res : bool, optional
        If True, return the statsmodels results object instead of the dict.
        Default is False.

    Returns
    -------
    dict or statsmodels results object
        By default a dict with 'k' and 'b' as (value, error) tuples (HC1
        standard errors), the residual 'std' and the fitted 'func' (the
        model callable); with return_res, the statsmodels OLS results
        object.
    """
    # y = kx + b
    x, y = prepare_data(x, y)

    X = sm.add_constant(x)
    model = sm.OLS(y, X)
    results = model.fit()

    if return_res:
        return results

    return _line_fit_results(results, x, y)


def get_OLS_nd(X: np.ndarray, y: np.ndarray) -> tuple[Any, Callable[[np.ndarray], Any]]:
    """Fit a multivariate OLS on a design matrix (constant added internally).

    Parameters
    ----------
    X : array_like
        Design matrix, shape (N, p); a constant column is added internally.
        Non-finite samples are removed first.
    y : array_like
        Response vector paired with the rows of X, shape (N,).

    Returns
    -------
    statsmodels results object
        The fitted OLS model (results).
    callable
        func, predicting on new (N, p) data with the fitted coefficients.
    """
    X, y = prepare_data(X, y)
    X = sm.add_constant(X)
    model = sm.OLS(y, X)
    results = model.fit()

    def func(X: np.ndarray) -> Any:
        """Predict with the fitted coefficients on new samples."""
        return results.predict(sm.add_constant(X))

    return results, func


def get_WLS(
    x: np.ndarray, y: np.ndarray, y_err: np.ndarray, *, return_res: bool = False
) -> dict[str, Any] | Any:
    """Fit y = k * x + b with weighted least squares (weights 1 / y_err^2, HC1 errors).

    Parameters
    ----------
    x : array_like
        Values of the independent variable, shape (N,); non-finite points
        are removed first.
    y : array_like
        Values of the dependent variable, shape (N,).
    y_err : array_like
        Measurement errors of y setting the weights 1 / y_err^2, shape (N,).
    return_res : bool, optional
        If True, return the statsmodels results object instead of the dict.
        Default is False.

    Returns
    -------
    dict or statsmodels results object
        By default a dict with 'k' and 'b' as (value, error) tuples, the
        residual 'std' and the fitted 'func' - the same shape as get_OLS;
        with return_res, the statsmodels WLS results object.
    """
    # y = kx + b
    x, y, y_err = prepare_data(x, y, y_err)

    X = sm.add_constant(x)
    model = sm.WLS(y, X, weights=1.0 / np.square(y_err))
    results = model.fit()

    if return_res:
        return results

    return _line_fit_results(results, x, y)


def _line_fit_results(results: Any, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Result dict of a 1D line fit (statsmodels results on a constant + x):
    'k' and 'b' as (value, HC1 standard error) tuples, residual 'std' and
    the fitted 'func'."""
    b, k = results.params
    b_err, k_err = results.HC1_se

    func = get_linear_model(k, b)

    std = np.std(func(x) - y)

    return {"k": (k, k_err), "b": (b, b_err), "std": std, "func": func}


def get_WLS_nd(
    X: np.ndarray, y: np.ndarray, y_err: np.ndarray, *, return_res: bool = False
) -> tuple[Any, Callable[[np.ndarray], Any]] | Any:
    """Fit a multivariate weighted least squares (weights 1 / y_err^2, constant added internally).

    Parameters
    ----------
    X : array_like
        Design matrix, shape (N, p); a constant column is added internally.
        Non-finite samples are removed first.
    y : array_like
        Response vector paired with the rows of X, shape (N,).
    y_err : array_like
        Measurement errors of y setting the weights 1 / y_err^2, shape (N,).
    return_res : bool, optional
        If True, return the statsmodels results object instead of the
        (results, func) tuple. Default is False.

    Returns
    -------
    tuple or statsmodels results object
        By default the tuple (results, func): results is the fitted WLS
        model (a statsmodels results object) and func predicts on new
        (N, p) samples with the fitted coefficients; with return_res,
        results alone.
    """
    X, y, y_err = prepare_data(X, y, y_err)

    # a constant column is added as the first column
    X_with_const = sm.add_constant(X)

    # weights are the inverse variances 1 / sigma^2
    weights = 1.0 / np.square(y_err)
    model = sm.WLS(y, X_with_const, weights=weights)
    results = model.fit()

    if return_res:
        return results

    def func(X: np.ndarray) -> Any:
        """Predict with the fitted coefficients on new samples."""
        return results.predict(sm.add_constant(X))

    return results, func


def get_ODR(
    x: np.ndarray,
    y: np.ndarray,
    *,
    x_err: np.ndarray | None = None,
    y_err: np.ndarray | None = None,
    return_res: bool = False,
) -> dict[str, Any] | Any:
    """Fit y = k * x + b with orthogonal distance regression (scipy ODR).

    Errors in both axes are handled; missing errors default to unit weights
    (a small eps keeps a zero error from becoming an infinite weight).

    Parameters
    ----------
    x : array_like
        Values of the independent variable, shape (N,); non-finite samples
        are removed first.
    y : array_like
        Values of the dependent variable, shape (N,); the data pairs (x, y)
        are fitted by the orthogonal regression.
    x_err : array_like or None, optional
        Measurement errors of x setting the per-axis weights 1 / err^2,
        shape (N,). Default is None (unit errors).
    y_err : array_like or None, optional
        Measurement errors of y setting the per-axis weights 1 / err^2,
        shape (N,). Default is None (unit errors).
    return_res : bool, optional
        If True, return the scipy ODR output instead of the dict. Default is
        False.

    Returns
    -------
    dict or scipy ODR output
        By default a dict with 'k' and 'b' as (value, error) tuples, the
        residual stds 'x_std' (in x units) and 'y_std' (in y units), the
        orthogonal 'd_std', the models 'func_xy' (y from x) and 'func_yx'
        (x from y), and the scipy ODR output as 'results' (as get_ODR_nd
        does); with return_res, the scipy ODR output alone.
    """

    # https://docs.scipy.org/doc/scipy/reference/odr.html

    def f(B: np.ndarray, x: np.ndarray) -> np.ndarray:
        """ODR model: B[0] * x + B[1]."""
        return B[0] * x + B[1]

    if x_err is None:
        x_err = np.ones_like(x)
    if y_err is None:
        y_err = np.ones_like(y)

    # fresh names: rebinding the Optional parameters would drop the narrowing above
    x, y, x_err_clean, y_err_clean = prepare_data(x, y, x_err, y_err)

    linear = Model(f)
    # eps keeps a zero error from becoming an infinite weight (as get_ODR_nd does)
    eps = 1e-12
    mydata = Data(
        x, y, wd=1.0 / (np.square(x_err_clean) + eps), we=1.0 / (np.square(y_err_clean) + eps)
    )
    myodr = ODR(mydata, linear, beta0=[1.0, 0.0])
    results = myodr.run()

    if return_res:
        return results

    k, b = results.beta
    k_err, b_err = results.sd_beta

    func_xy = get_linear_model(k, b)
    func_yx = get_linear_model(1 / k, -b / k)

    x_std = np.std(func_yx(y) - x)
    y_std = np.std(func_xy(x) - y)

    # standard deviation of the perpendicular distances to the line
    d_std = np.std((func_xy(x) - y) / np.sqrt(k**2 + 1))

    return {
        "k": (k, k_err),
        "b": (b, b_err),
        "x_std": x_std,
        "y_std": y_std,
        "d_std": d_std,
        "func_xy": func_xy,
        "func_yx": func_yx,
        "results": results,
    }


def _odr_nd_inputs(
    X: np.ndarray,
    y: np.ndarray,
    X_err: np.ndarray | None,
    y_err: np.ndarray | None,
    input_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Arrange the ODR inputs of get_ODR_nd: X internally as
    (n_samples, n_features) whatever input_mode says, X_odr as the
    (n_features, n_samples) view ODR needs, and the errors aligned on them
    (unit errors when not given)."""
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array")

    if input_mode == "samples_features":
        n_samples = X.shape[0]
        X_odr = X.T  # ODR needs (p, n)
    elif input_mode == "features_samples":
        n_samples = X.shape[1]
        X_odr = X
        X = X.T  # the internal layout is (n, p) everywhere else
    else:
        raise ValueError("input_mode must be 'samples_features' or 'features_samples'")

    if y.shape[0] != n_samples:
        raise ValueError("y must have same number of samples as X")

    if X_err is None:
        X_err_odr = np.ones_like(X_odr)
    else:
        X_err = np.asarray(X_err)
        X_err_odr = X_err.T if input_mode == "samples_features" else X_err
    y_err = np.ones_like(y) if y_err is None else np.asarray(y_err)

    return X, X_odr, X_err_odr, y_err


def _odr_nd_predictor(
    k_vec: np.ndarray, b: float, input_mode: str, n_features: int
) -> Callable[[np.ndarray], np.ndarray]:
    """Prediction function of a fitted get_ODR_nd: accepts (n_samples,
    n_features) input, or (n_features, n_samples) when input_mode is
    'features_samples' (or when the first dimension is n_features)."""

    def func_xy(x_input: np.ndarray) -> np.ndarray:
        """Predict on new samples (see the enclosing docstring)."""
        x_input = np.asarray(x_input)
        if input_mode == "samples_features":
            return x_input @ k_vec + b
        if x_input.shape[0] == n_features:
            return np.dot(k_vec, x_input) + b
        return x_input @ k_vec + b

    return func_xy


def get_ODR_nd(
    X: np.ndarray,
    y: np.ndarray,
    *,
    X_err: np.ndarray | None = None,
    y_err: np.ndarray | None = None,
    input_mode: str = "samples_features",  # "samples_features" or "features_samples"
    return_res: bool = False,
) -> dict[str, Any] | Any:
    """Fit a multivariate orthogonal distance regression (ODR) with errors in X and y.

    The model is y = X @ coeffs + intercept; errors in X and y are handled,
    with unit weights where not given.

    Parameters
    ----------
    X : array_like
        Design matrix, shape (n_samples, n_features) by default, or
        (n_features, n_samples) when input_mode is "features_samples".
    y : array_like
        Response vector, shape (n_samples,).
    X_err : array_like or None, optional
        Measurement errors of X, same shape as X. Default is None (unit
        errors).
    y_err : array_like or None, optional
        Measurement errors of y, same shape as y. Default is None (unit
        errors).
    input_mode : str, optional
        "samples_features" or "features_samples", the layout of the X
        argument. Default is "samples_features".
    return_res : bool, optional
        If True, return the scipy ODR output instead of the dict. Default is
        False.

    Returns
    -------
    dict or scipy ODR output
        By default a dict with 'coeffs' and 'intercept' as (value, error)
        entries, the residual 'y_std', the orthogonal 'd_std', the predictor
        'func_xy' and the scipy ODR output 'results'; with return_res, the
        scipy ODR output alone.

    Raises
    ------
    ValueError
        If X is not 2D, input_mode is invalid, or y does not have the same
        number of samples as X.
    """

    # 1. arrange the inputs
    X, X_odr, X_err_odr, y_err = _odr_nd_inputs(X, y, X_err, y_err, input_mode)
    n_samples = X.shape[0]

    # 2. weights with a numerical guard against zero errors
    eps = 1e-12
    wd = 1.0 / (np.square(X_err_odr) + eps)
    we = 1.0 / (np.square(y_err) + eps)

    # 3. OLS solution as the starting point (for a stable convergence)
    X_aug = np.column_stack([X, np.ones(n_samples)])
    beta0 = np.linalg.lstsq(X_aug, y, rcond=None)[0].copy()

    # 4. the ODR model

    def f(B: np.ndarray, x: np.ndarray) -> np.ndarray:
        """ODR model for p features: dot(B[:-1], x) + B[-1] (x shape (p, n))."""
        # x shape: (p, n)
        return np.dot(B[:-1], x) + B[-1]

    model = Model(f)
    data = Data(X_odr, y, wd=wd, we=we)
    results = ODR(data, model, beta0=beta0).run()

    if return_res:
        return results

    # 5. extract the fitted parameters
    betas = results.beta
    betas_err = results.sd_beta
    k_vec = betas[:-1]
    b = betas[-1]

    # 6. the prediction function (accepts the input_mode layout)
    func_xy = _odr_nd_predictor(k_vec, b, input_mode, k_vec.size)

    # 7. residual statistics
    y_pred = func_xy(X)

    # population std (an unbiased estimate would divide by n - p - 1)
    y_std = np.std(y_pred - y)

    # geometric distance computed a posteriori; the orthogonal distance
    # ODR minimizes internally is not exactly this expression
    denom = np.sqrt(np.sum(k_vec**2) + 1)
    d_std = np.std((y_pred - y) / denom)

    return {
        "coeffs": list(zip(k_vec, betas_err[:-1])),
        "intercept": (b, betas_err[-1]),
        "y_std": y_std,
        "d_std": d_std,
        "func_xy": func_xy,
        "results": results,
    }


def get_OLS_bs(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bs_N: float = 0.8,
    bs_times: int = 1000,
    return_res: bool = False,
    alpha: float = 0.32,
    random_state: int | np.random.Generator | None = None,
) -> list[Any] | dict[str, Any]:
    """Fit y = k * x + b on bootstrap resamples with OLS and summarize.

    Each resample draws a common index subset of x and y (without
    replacement) and fits get_OLS on it.

    Parameters
    ----------
    x : array_like
        Values of the independent variable, shape (N,); the data pairs of
        each resample are a common index subset of x and y (non-finite
        points are removed inside each resample by get_OLS).
    y : array_like
        Values of the dependent variable, shape (N,).
    bs_N : float or int, optional
        If < 1, the fraction of points per resample; if >= 1, the
        per-resample point count. Default is 0.8.
    bs_times : int, optional
        Number of bootstrap resamples. Default is 1000.
    return_res : bool, optional
        If True, return the list of raw get_OLS results instead of the
        summary. Default is False.
    alpha : float, optional
        Percentile level for the confidence intervals, which span the
        [alpha / 2, 1 - alpha / 2] percentiles. Default is 0.32.
    random_state : int or np.random.Generator or None, optional
        Seed for the resample index draws; the global np.random stream is
        never consumed nor seeded. Default is None.

    Returns
    -------
    dict or list
        By default a dict with 'k', 'b', 'std' as (median, lower, upper)
        percentile tuples, 'func' the median model, and 'func_interval' the
        pointwise envelope (see get_linear_model_interval_bs); with
        return_res, the list of the raw get_OLS results of every resample
        (statsmodels results objects).
    """
    x = np.asarray(x)
    y = np.asarray(y)

    if bs_N < 1:
        bs_N = x.shape[0] * bs_N

    rng = np.random.default_rng(random_state)
    results_lst = []

    for _ in range(bs_times):
        idx = rng.choice(x.shape[0], int(bs_N), replace=False)
        res = get_OLS(x[idx], y[idx], return_res=return_res)
        results_lst.append(res)

    if return_res:
        return results_lst

    k_lst = [res["k"][0] for res in results_lst]
    b_lst = [res["b"][0] for res in results_lst]
    std_lst = [res["std"] for res in results_lst]
    func_lst = [res["func"] for res in results_lst]

    k = np.median(k_lst)
    b = np.median(b_lst)
    std = np.median(std_lst)
    k_l, k_u = np.percentile(k_lst, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    b_l, b_u = np.percentile(b_lst, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    std_l, std_u = np.percentile(std_lst, [alpha / 2 * 100, (1 - alpha / 2) * 100])

    func = get_linear_model(k, b)

    func_interval = get_linear_model_interval_bs(func_lst, alpha)

    return {
        "k": (k, k_l, k_u),
        "b": (b, b_l, b_u),
        "std": (std, std_l, std_u),
        "func": func,
        "func_interval": func_interval,
    }


def get_linear_regression(
    x: np.ndarray, y: np.ndarray, x_err: np.ndarray, y_err: np.ndarray
) -> dict[str, Any]:
    """Run the 1D regression suite at once.

    OLS (both directions), WLS (both directions), and unweighted plus
    weighted ODR.

    Parameters
    ----------
    x : array_like
        Values of the independent variable, shape (N,).
    y : array_like
        Values of the dependent variable, shape (N,).
    x_err : array_like
        Measurement errors of x, shape (N,).
    y_err : array_like
        Measurement errors of y, shape (N,).

    Returns
    -------
    dict
        With the keys 'OLS_xy', 'OLS_yx', 'WLS_xy', 'WLS_yx', 'ODR_nw' and
        'ODR_w', each the result dict of the corresponding method: OLS of y
        on x and of x on y, WLS of y on x (weights from y_err) and of x on
        y (weights from x_err), ODR without and with the errors.
    """
    return {
        "OLS_xy": get_OLS(x, y),
        "OLS_yx": get_OLS(y, x),
        "WLS_xy": get_WLS(x, y, y_err=y_err),
        "WLS_yx": get_WLS(y, x, y_err=x_err),
        "ODR_nw": get_ODR(x, y),
        "ODR_w": get_ODR(x, y, x_err=x_err, y_err=y_err),
    }


def xy2logxy(
    x: np.ndarray,
    y: np.ndarray,
    x_err: np.ndarray,
    y_err: np.ndarray,
    *,
    no_invalid_value_warning: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert x, y, x_err, y_err to logx, logy, logx_err, logy_err (log means log10).

    Parameters
    ----------
    x : array_like
        Values of the independent variable.
    y : array_like
        Values of the dependent variable.
    x_err : array_like
        Measurement errors of x; each error propagates as err / (value *
        ln(10)).
    y_err : array_like
        Measurement errors of y; each error propagates as err / (value *
        ln(10)).

    no_invalid_value_warning : bool, optional
        If True, suppress the RuntimeWarning "invalid value encountered in
        log10" (raised for non-positive values). Default is False.

    Returns
    -------
    ndarray
        logx = log10(x).
    ndarray
        logy = log10(y).
    ndarray
        logx_err = x_err / (x * ln(10)).
    ndarray
        logy_err = y_err / (y * ln(10)).
    """

    # Save the current error handling settings
    old_settings: Any = np.seterr(invalid="ignore") if no_invalid_value_warning else None

    try:
        logx = np.log10(x)
        logy = np.log10(y)
        logx_err = x_err / (x * np.log(10))
        logy_err = y_err / (y * np.log(10))
    finally:
        # Restore the old error handling settings
        if no_invalid_value_warning:
            np.seterr(**old_settings)  # pylint: disable=not-a-mapping

    return logx, logy, logx_err, logy_err
