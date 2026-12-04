"""Linear and orthogonal regression on 1D pairs or ND design matrices.

Functions follow one convention: fit y = k * x + b (or X @ coeffs + b),
return either the estimator's raw result object (return_res=True) or a
dict whose parameter entries are (value, error) tuples, plus a fitted
callable and residual scatter. Bootstrap (get_OLS_bs), MLE with
intrinsic scatter (maximum_likelihood) and its emcee posterior
(mcmc_posterior) extend the same model; get_linear_regression runs the
1D suite at once, and get_string / get_with_err_str / get_err_str
format fitted values with their errors.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import emcee
import numpy as np
from scipy.odr import ODR, Data, Model
from scipy.optimize import minimize
import statsmodels.api as sm

from asa.utils import all_asarray, remove_bad


def get_linear_model(k: float, b: float) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a callable evaluating the linear model y = k * x + b.

    Returns
    -------
    func: callable
        maps x (scalar or ndarray) to k * x + b
    """

    def func(x: np.ndarray) -> np.ndarray:
        """Evaluate k * x + b."""
        return k * x + b

    return func


def get_linear_model_interval_bs(
    func_lst: list[Callable[[np.ndarray], np.ndarray]], alpha: float
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Build a pointwise confidence envelope from a list of fitted models.

    Parameters
    ----------
    func_lst: list of callables
        models sampled from the bootstrap (e.g. the 'func' of each resampled fit)
    alpha: float
        confidence level; the envelope spans the [alpha/2, 1-alpha/2] percentiles

    Returns
    -------
    func_interval: callable
        maps x to (y_lower, y_upper) percentile bounds across func_lst
    """

    def func_interval(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise (y_lower, y_upper) percentile bounds across func_lst."""
        y_lst = [func(x) for func in func_lst]
        y_l, y_u = np.percentile(y_lst, [alpha / 2 * 100, (1 - alpha / 2) * 100], axis=0)
        return y_l, y_u

    return func_interval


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
    """
    Bootstrap-resampled OLS: fit get_OLS on random subsamples and summarize.

    Parameters
    ----------
    x, y: ndarray with shape (N, )
        data pairs; each resample draws a common index subset of both
    bs_N: float or int
        if < 1, the fraction of points per resample; if >= 1, the per-resample point count
    bs_times: int
        number of bootstrap resamples
    return_res: bool
        if True, return the list of raw get_OLS results instead of the summary
    alpha: float
        percentile level for the confidence intervals
    random_state: None, int or np.random.Generator
        seed for the resample index draws; the global np.random stream is
        never consumed nor seeded

    Returns
    -------
    dict with 'k', 'b', 'std' as (median, lower, upper) percentile tuples,
    'func' the median model, and 'func_interval' the pointwise envelope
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


def get_OLS(x: np.ndarray, y: np.ndarray, return_res: bool = False) -> dict[str, Any] | Any:
    """
    Ordinary least squares of y = k * x + b with HC1 robust errors.

    Parameters
    ----------
    x, y: ndarray with shape (N, )
        non-finite points are removed first
    return_res: bool
        if True, return the statsmodels results object instead of the dict

    Returns
    -------
    dict with 'k' and 'b' as (value, error) tuples (HC1 standard errors),
    residual 'std', and the fitted 'func'
    """
    # y = kx + b
    x, y = preprocess([x, y])

    X = sm.add_constant(x)
    model = sm.OLS(y, X)
    results = model.fit()

    if return_res:
        return results

    return _line_fit_results(results, x, y)


def get_OLS_nd(X: np.ndarray, y: np.ndarray) -> tuple[Any, Callable[[np.ndarray], Any]]:
    """
    Multivariate OLS on a design matrix (constant added internally).

    Parameters
    ----------
    X: ndarray with shape (N, p)
        design matrix; a constant column is added internally
    y: ndarray with shape (N, )
        response vector paired with the rows of X

    Returns
    -------
    results: statsmodels results object
    func: callable
        predicts on new (N, p) data with the fitted coefficients
    """
    X, y = preprocess([X, y])
    X = sm.add_constant(X)
    model = sm.OLS(y, X)
    results = model.fit()

    def func(X: np.ndarray) -> Any:
        """Predict with the fitted coefficients on new samples."""
        return results.predict(sm.add_constant(X))

    return results, func


def get_WLS(
    x: np.ndarray, y: np.ndarray, y_err: np.ndarray, return_res: bool = False
) -> dict[str, Any] | Any:
    """
    Weighted least squares of y = k * x + b (weights 1 / y_err^2, HC1 errors).

    Parameters
    ----------
    x, y, y_err: ndarray with shape (N, )
        non-finite points are removed first
    return_res: bool
        if True, return the statsmodels results object instead of the dict

    Returns
    -------
    dict with 'k' and 'b' as (value, error) tuples, residual 'std',
    and the fitted 'func' — same shape as get_OLS
    """
    # y = kx + b
    x, y, y_err = preprocess([x, y, y_err])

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
    X: np.ndarray, y: np.ndarray, y_err: np.ndarray, return_res: bool = False
) -> tuple[Any, Callable[[np.ndarray], Any]] | Any:
    """
    多元加权最小二乘法 (Multivariate WLS)
    支持 y_err 作为输入进行加权

    return_res: bool
        if True, return the statsmodels results object instead of the
        (results, func) tuple
    """
    # 1. 预处理数据
    X, y, y_err = preprocess([X, y, y_err])

    # 2. 准备自变量矩阵（添加截距项）
    # 默认 const 在第一列
    X_with_const = sm.add_constant(X)

    # 3. 构建并拟合 WLS 模型
    # 权重通常为方差的倒数 1/sigma^2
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
    x_err: np.ndarray | None = None,
    y_err: np.ndarray | None = None,
    return_res: bool = False,
) -> dict[str, Any] | Any:
    """
    Orthogonal distance regression of y = k * x + b — handles errors in
    both axes (scipy ODR; missing errors default to unit weights).

    Parameters
    ----------
    x, y: ndarray with shape (N, )
        data pairs fitted by the orthogonal regression
    x_err, y_err: ndarray with shape (N, ), optional
        measurement errors setting the per-axis weights 1 / err^2
    return_res: bool
        if True, return the scipy ODR output instead of the dict

    Returns
    -------
    dict with 'k' and 'b' as (value, error) tuples, the residual stds
    'x_std' (in x units) and 'y_std' (in y units), the orthogonal
    'd_std', the models 'func_xy' (y from x) and 'func_yx' (x from y),
    and the scipy ODR output as 'results' (as get_ODR_nd does)
    """

    # https://docs.scipy.org/doc/scipy/reference/odr.html

    def f(B: np.ndarray, x: np.ndarray) -> np.ndarray:
        """ODR model: B[0] * x + B[1]."""
        return B[0] * x + B[1]

    if x_err is None:
        x_err = np.ones_like(x)
    if y_err is None:
        y_err = np.ones_like(y)

    x, y, x_err, y_err = preprocess([x, y, x_err, y_err])

    linear = Model(f)
    # eps keeps a zero error from becoming an infinite weight (as get_ODR_nd does)
    eps = 1e-12
    mydata = Data(x, y, wd=1.0 / (np.square(x_err) + eps), we=1.0 / (np.square(y_err) + eps))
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

    # 垂直距离的标准差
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
        X_odr = X.T  # ODR 需要 (p, n)
    elif input_mode == "features_samples":
        n_samples = X.shape[1]
        X_odr = X
        X = X.T  # 统一内部逻辑为 (n, p)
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
    """
    Multivariate Orthogonal Distance Regression (ODR)

    Parameters
    ----------
    X : array-like
        默认形状 (n_samples, n_features)
        若 input_mode="features_samples"，则为 (n_features, n_samples)

    y : array-like
        形状 (n_samples,)

    X_err : array-like or None
        与 X 同形状的测量误差

    y_err : array-like or None
        与 y 同形状的测量误差

    input_mode : str
        "samples_features" (default)
        "features_samples"

    return_res : bool
        若 True，直接返回 scipy.odr 的 results 对象
    """

    # =========================
    # 1. 输入整理
    # =========================
    X, X_odr, X_err_odr, y_err = _odr_nd_inputs(X, y, X_err, y_err, input_mode)
    n_samples = X.shape[0]

    # =========================
    # 2. 误差处理（加入数值保护）
    # =========================
    eps = 1e-12
    wd = 1.0 / (np.square(X_err_odr) + eps)
    we = 1.0 / (np.square(y_err) + eps)

    # =========================
    # 3. 使用 OLS 作为初值（提高收敛稳定性）
    # =========================
    X_aug = np.column_stack([X, np.ones(n_samples)])
    beta0 = np.linalg.lstsq(X_aug, y, rcond=None)[0].copy()

    # =========================
    # 4. 定义 ODR 模型
    # =========================

    def f(B: np.ndarray, x: np.ndarray) -> np.ndarray:
        """ODR model for p features: dot(B[:-1], x) + B[-1] (x shape (p, n))."""
        # x shape: (p, n)
        return np.dot(B[:-1], x) + B[-1]

    model = Model(f)
    data = Data(X_odr, y, wd=wd, we=we)
    results = ODR(data, model, beta0=beta0).run()

    if return_res:
        return results

    # =========================
    # 5. 提取结果
    # =========================
    betas = results.beta
    betas_err = results.sd_beta
    k_vec = betas[:-1]
    b = betas[-1]

    # =========================
    # 6. 预测函数（根据 input_mode 兼容）
    # =========================
    func_xy = _odr_nd_predictor(k_vec, b, input_mode, k_vec.size)

    # =========================
    # 7. 残差统计
    # =========================
    y_pred = func_xy(X)

    # ⚠ 保持原行为：使用总体 std
    # 若需无偏估计，应改为 (n - p - 1) 归一化
    y_std = np.std(y_pred - y)

    # ⚠ 这是后验计算的几何距离
    # ODR 内部最小化的正交距离不一定完全等于此表达式
    denom = np.sqrt(np.sum(k_vec**2) + 1)
    d_std = np.std((y_pred - y) / denom)

    # =========================
    # 8. 返回结果
    # =========================
    return {
        "coeffs": list(zip(k_vec, betas_err[:-1])),
        "intercept": (b, betas_err[-1]),
        "y_std": y_std,
        "d_std": d_std,
        "func_xy": func_xy,
        "results": results,
    }


def get_linear_regression(
    x: np.ndarray, y: np.ndarray, x_err: np.ndarray, y_err: np.ndarray
) -> dict[str, Any]:
    """
    Run the 1D regression suite at once: OLS (both directions), WLS
    (both directions), and unweighted plus weighted ODR.

    Returns
    -------
    dict with keys 'OLS_xy', 'OLS_yx', 'WLS_xy', 'WLS_yx', 'ODR_nw',
    'ODR_w' — each the result dict of the corresponding method
    """
    return {
        "OLS_xy": get_OLS(x, y),
        "OLS_yx": get_OLS(y, x),
        "WLS_xy": get_WLS(x, y, y_err),
        "WLS_yx": get_WLS(y, x, x_err),
        "ODR_nw": get_ODR(x, y),
        "ODR_w": get_ODR(x, y, x_err, y_err),
    }


def xy2logxy(
    x: np.ndarray,
    y: np.ndarray,
    x_err: np.ndarray,
    y_err: np.ndarray,
    no_invalid_value_warning: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert x, y, x_err, y_err to logx, logy, logx_err, logy_err; log means log10.

    Parameters
    ----------
    x, y, x_err, y_err : array_like
        values and their measurement errors; each error propagates as
        err / (value * ln(10))

    no_invalid_value_warning : bool, optional
        If True, suppress RuntimeWarning: invalid value encountered in log10.

    Returns
    -------
    logx, logy, logx_err, logy_err : array_like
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


def get_string(
    k: float,
    b: float,
    *,
    order: str = "xy",
    x_name: str = "x",
    y_name: str = "y",
    k_err: float | None = None,
    b_err: float | None = None,
    format: str = ".2f",
) -> str:
    """
    Format a fitted line as a human-readable equation string.

    Parameters
    ----------
    k, b: float
        slope and intercept
    order: str
        'xy' writes "y = k x ± b"; 'yx' writes "x = k y ± b"
    x_name, y_name: str
        variable names shown in the equation
    k_err, b_err: float, optional
        errors rendered inline via get_with_err_str
    format: str
        float format specifier

    Returns
    -------
    str, e.g. "y = 2.00±0.10x + 1.50±0.05" (style per get_with_err_str)

    Raises
    ------
    ValueError
        If order is neither 'xy' nor 'yx'.
    """
    sign = "-" if np.sign(b) == -1 else "+"

    if order == "xy":
        return f"{y_name} = {get_with_err_str(k, k_err, format=format)}{x_name} {sign} {get_with_err_str(np.abs(b), b_err, format=format)}"
    if order == "yx":
        return f"{x_name} = {get_with_err_str(k, k_err, format=format)}{y_name} {sign} {get_with_err_str(np.abs(b), b_err, format=format)}"

    raise ValueError("order must be 'xy' or 'yx'")


def get_with_err_str(
    value: float, err: float | None, format: str = ".2f", err_style: str = "pm_latex"
) -> str:
    """
    Format a value together with its error, e.g. "1.23$\\pm$0.05".

    Parameters
    ----------
    value: float
        value rendered with the given float format specifier
    err: float or None
        None renders the bare value
    format: str
        float format specifier
    err_style: str
        error style passed to get_err_str ('pm_latex', 'pm_unicode', 'bracket')
    """
    err_str = get_err_str(err, style=err_style, format=format)
    return f"{value:{format}}{err_str}"


def get_err_str(err: float | None, style: str = "pm_latex", format: str = ".2f") -> str:
    """
    Format an error alone: '$\\pm$...' (pm_latex, default), '+/-...'
    (pm_unicode), or '(...)' (bracket); an empty string for err=None.

    Parameters
    ----------
    err: float or None
        error to format; None produces an empty string
    style: str
        one of 'pm_latex', 'pm_unicode', 'bracket'
    format: str
        float format specifier
    """

    if style not in ["pm_latex", "pm_unicode", "bracket"]:
        raise ValueError("style must be one of 'pm_latex', 'pm_unicode', 'bracket'")

    err_str = ""

    if err is not None:
        if style == "pm_latex":
            err_str = rf"$\pm${err:{format}}"
        elif style == "pm_unicode":
            err_str = f"+/-{err:{format}}"
        elif style == "bracket":
            err_str = f"({err:{format}})"

    return err_str


def get_ans_posterior(
    X: np.ndarray, y: np.ndarray, y_err: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Analytic Gaussian posterior of linear coefficients: beta = pinv(X^T X) X^T y.

    Parameters
    ----------
    X: ndarray with shape (N, p)
        design matrix (add a constant column for an intercept)
    y: ndarray with shape (N, )
        response vector fitted by the linear model
    y_err: ndarray with shape (N, ), optional
        if given, both X and y are divided by it (equivalent to 1/sigma^2 weights)

    Returns
    -------
    beta: ndarray with shape (p, )
        posterior mean of the coefficients
    Sigma: ndarray with shape (p, p)
        posterior covariance pinv(X^T X)
    """

    if y_err is not None:
        X = X / y_err[:, None]
        y = y / y_err

    beta = np.linalg.pinv(X.T @ X) @ X.T @ y
    Sigma = np.linalg.pinv(X.T @ X)

    return beta, Sigma


def _log_likelihood(
    theta: np.ndarray, x: np.ndarray, y: np.ndarray, x_err: np.ndarray, y_err: np.ndarray
) -> float:
    """Gaussian log likelihood of y = k x + b with the scatter
    sig = sqrt((k x_err)^2 + y_err^2 + sig_int^2); theta is (k, b, sig_int)."""
    k, b, sig_int = theta
    model = k * x + b
    sigma2 = np.square(k * x_err) + np.square(y_err) + np.square(sig_int)
    return -0.5 * np.sum((y - model) ** 2 / sigma2 + np.log(sigma2))


def maximum_likelihood(
    x: np.ndarray,
    y: np.ndarray,
    x_err: np.ndarray,
    y_err: np.ndarray,
    *,
    k0: float = 1,
    b0: float = 0,
    sig_int0: float = 0,
) -> Any:
    """
    Maximum-likelihood fit of y = k * x + b with an intrinsic scatter
    sig_int: total sigma^2 = (k x_err)^2 + y_err^2 + sig_int^2.

    Parameters
    ----------
    x, y, x_err, y_err: ndarray with shape (N, )
        values and their measurement errors; the likelihood scatter is
        (k x_err)^2 + y_err^2 + sig_int^2
    k0, b0, sig_int0: float
        starting point of the optimizer

    Returns
    -------
    scipy OptimizeResult; soln.x is (k, b, sig_int)
    """
    x, y, x_err, y_err = preprocess([x, y, x_err, y_err])

    initial = np.array([k0, b0, sig_int0])

    def nll(*args: Any) -> float:
        """Negative log likelihood passed to the optimizer."""
        return -_log_likelihood(*args)

    soln = minimize(nll, initial, args=(x, y, x_err, y_err))
    return soln


def mcmc_posterior(
    x: np.ndarray,
    y: np.ndarray,
    x_err: np.ndarray,
    y_err: np.ndarray,
    *,
    k_range: tuple[float, float] = (-1e10, 1e10),
    b_range: tuple[float, float] = (-1e10, 1e10),
    sig_int_range: tuple[float, float] = (0, 1e10),
    emcee_kwargs: dict[str, Any] | None = None,
    random_state: int | np.random.Generator | None = None,
) -> emcee.EnsembleSampler:
    """
    emcee posterior sampling of the maximum_likelihood model
    (y = k * x + b with intrinsic scatter; uniform priors over the ranges).

    Parameters
    ----------
    x, y, x_err, y_err: ndarray with shape (N, )
        values and their measurement errors; the likelihood scatter is
        (k x_err)^2 + y_err^2 + sig_int^2
    k_range, b_range, sig_int_range: tuple (low, high)
        uniform prior bounds; walker start points are drawn from them
    emcee_kwargs: dict, optional
        passed to the sampler; recognized keys 'nwalkers' (default 8),
        'steps' (default 5000), 'progress' (default True)
    random_state: None, int or np.random.Generator
        seed for the walker start points; the global np.random stream is
        never consumed nor seeded

    Returns
    -------
    emcee EnsembleSampler after run_mcmc (read the chain with
    sampler.get_chain(flat=True), the per-walker chains with
    sampler.get_chain())
    """

    def log_prior(theta: np.ndarray) -> float:
        """Uniform prior: 0.0 inside the parameter ranges, -inf outside."""
        k, b, sig_int = theta
        return (
            0.0
            if k_range[0] <= k <= k_range[1]
            and b_range[0] <= b <= b_range[1]
            and sig_int_range[0] <= sig_int <= sig_int_range[1]
            else -np.inf
        )

    def log_probability(
        theta: np.ndarray, x: np.ndarray, y: np.ndarray, x_err: np.ndarray, y_err: np.ndarray
    ) -> float:
        """log_prior + log_likelihood; -inf where the prior forbids."""
        lp = log_prior(theta)
        return lp + _log_likelihood(theta, x, y, x_err, y_err) if np.isfinite(lp) else -np.inf

    x, y, x_err, y_err = preprocess([x, y, x_err, y_err])

    if emcee_kwargs is None:
        emcee_kwargs = {}

    nwalkers = emcee_kwargs.get("nwalkers", 8)
    ndim = 3

    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(x, y, x_err, y_err))

    rng = np.random.default_rng(random_state)
    pos = np.array(
        [
            rng.uniform(k_range[0], k_range[1], size=(nwalkers,)),
            rng.uniform(b_range[0], b_range[1], size=(nwalkers,)),
            rng.uniform(sig_int_range[0], sig_int_range[1], size=(nwalkers,)),
        ]
    )

    sampler.run_mcmc(
        pos.T, emcee_kwargs.get("steps", 5000), progress=emcee_kwargs.get("progress", True)
    )

    return sampler


def preprocess(xs: list) -> list[np.ndarray]:
    """
    allasarray + remove_bad
    """
    arrays: Any = all_asarray(xs)
    return cast("list[np.ndarray]", remove_bad(arrays))
