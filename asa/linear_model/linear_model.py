'''Linear and orthogonal regression on 1D pairs or ND design matrices.

Functions follow one convention: fit y = k * x + b (or X @ coeffs + b),
return either the estimator's raw result object (return_res=True) or a
dict whose parameter entries are (value, error) tuples, plus a fitted
callable and residual scatter. Bootstrap (get_OLS_bs), MLE with
intrinsic scatter (maximum_likelihood) and its emcee posterior
(mcmc_posterior) extend the same model; get_linear_regression runs the
1D suite at once, and get_string / get_with_err_str / get_err_str
format fitted values with their errors.
'''

import numpy as np
import statsmodels.api as sm
from scipy.odr import Model, Data, ODR
from scipy.optimize import minimize

import emcee

from ..utils import remove_bad, all_asarray, flag_bad


def get_linear_model(k, b):
    '''
    Return a callable evaluating the linear model y = k * x + b.

    Returns
    -------
    func: callable
        maps x (scalar or ndarray) to k * x + b
    '''

    def func(x):
        '''Evaluate k * x + b.'''
        return k * x + b

    return func


def get_linear_model_interval_bs(func_lst, alpha):
    '''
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
    '''

    def func_interval(x):
        '''Pointwise (y_lower, y_upper) percentile bounds across func_lst.'''
        y_lst = [func(x) for func in func_lst]
        y_l, y_u = np.percentile(y_lst,
                                 [alpha / 2 * 100, (1 - alpha / 2) * 100],
                                 axis=0)
        return y_l, y_u

    return func_interval


def get_OLS_bs(x, y, bs_N=0.8, bs_times=1000, return_res=False, alpha=0.32):
    '''
    Bootstrap-resampled OLS: fit get_OLS on random subsamples and summarize.

    Parameters
    ----------
    x, y: ndarray with shape (N, )
    bs_N: float or int
        if < 1, the fraction of points per resample; if >= 1, the per-resample point count
    bs_times: int
        number of bootstrap resamples
    return_res: bool
        if True, return the list of raw get_OLS results instead of the summary
    alpha: float
        percentile level for the confidence intervals

    Returns
    -------
    dict with 'k', 'b', 'std' as (median, lower, upper) percentile tuples,
    'func' the median model, and 'func_interval' the pointwise envelope
    '''
    if bs_N < 1:
        bs_N = x.shape[0] * bs_N

    results_lst = []

    for _ in range(bs_times):
        idx = np.random.choice(x.shape[0], int(bs_N), replace=False)
        res = get_OLS(x[idx], y[idx], return_res=return_res)
        results_lst.append(res)

    if return_res:
        return results_lst

    k_lst = [res['k'][0] for res in results_lst]
    b_lst = [res['b'][0] for res in results_lst]
    std_lst = [res['std'] for res in results_lst]
    func_lst = [res['func'] for res in results_lst]

    k = np.median(k_lst)
    b = np.median(b_lst)
    std = np.median(std_lst)
    k_l, k_u = np.percentile(k_lst, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    b_l, b_u = np.percentile(b_lst, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    std_l, std_u = np.percentile(std_lst,
                                 [alpha / 2 * 100, (1 - alpha / 2) * 100])

    func = get_linear_model(k, b)

    func_interval = get_linear_model_interval_bs(func_lst, alpha)

    return {
        'k': (k, k_l, k_u),
        'b': (b, b_l, b_u),
        'std': (std, std_l, std_u),
        'func': func,
        'func_interval': func_interval
    }


def get_OLS(x, y, return_res=False):
    '''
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
    '''
    # y = kx + b
    x, y = preprocess([x, y])

    X = sm.add_constant(x)
    model = sm.OLS(y, X)
    results = model.fit()

    if return_res:
        return results

    b, k = results.params
    b_err, k_err = results.HC1_se

    func = get_linear_model(k, b)

    std = np.std(func(x) - y)

    return {'k': (k, k_err), 'b': (b, b_err), 'std': std, 'func': func}


def get_OLS_nd(X, y):
    '''
    Multivariate OLS on a design matrix (constant added internally).

    Parameters
    ----------
    X: ndarray with shape (N, p)
    y: ndarray with shape (N, )

    Returns
    -------
    results: statsmodels results object
    func: callable
        predicts on new (N, p) data with the fitted coefficients
    '''
    X, y = preprocess([X, y])
    X = sm.add_constant(X)
    model = sm.OLS(y, X)
    results = model.fit()

    def func(X):
        '''Predict with the fitted coefficients on new samples.'''
        return results.predict(sm.add_constant(X))

    return results, func


def get_WLS(x, y, y_err, return_res=False):
    '''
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
    '''
    # y = kx + b
    x, y, y_err = preprocess([x, y, y_err])

    X = sm.add_constant(x)
    model = sm.WLS(y, X, weights=1. / np.square(y_err))
    results = model.fit()

    if return_res:
        return results

    b, k = results.params
    b_err, k_err = results.HC1_se

    func = get_linear_model(k, b)

    std = np.std(func(x) - y)

    return {'k': (k, k_err), 'b': (b, b_err), 'std': std, 'func': func}


def get_WLS_nd(X, y, y_err, return_res=False):
    """
    多元加权最小二乘法 (Multivariate WLS)
    支持 y_err 作为输入进行加权
    """
    # 1. 预处理数据
    X, y, y_err = preprocess([X, y, y_err])

    # 2. 准备自变量矩阵（添加截距项）
    # 默认 const 在第一列
    X_with_const = sm.add_constant(X)

    # 3. 构建并拟合 WLS 模型
    # 权重通常为方差的倒数 1/sigma^2
    weights = 1. / np.square(y_err)
    model = sm.WLS(y, X_with_const, weights=weights)
    results = model.fit()

    def func(X):
        '''Predict with the fitted coefficients on new samples.'''
        return results.predict(sm.add_constant(X))

    return results, func


def get_ODR(x, y, x_err=None, y_err=None, return_res=False):
    '''
    Orthogonal distance regression of y = k * x + b — handles errors in
    both axes (scipy ODR; missing errors default to unit weights).

    Parameters
    ----------
    x, y: ndarray with shape (N, )
    x_err, y_err: ndarray with shape (N, ), optional
        measurement errors setting the per-axis weights 1 / err^2
    return_res: bool
        if True, return the scipy ODR output instead of the dict

    Returns
    -------
    dict with 'k' and 'b' as (value, error) tuples, the residual stds
    'x_std' (in x units) and 'y_std' (in y units), the orthogonal
    'd_std', and the models 'func_xy' (y from x) and 'func_yx' (x from y)
    '''

    # https://docs.scipy.org/doc/scipy/reference/odr.html

    def f(B, x):
        '''ODR model: B[0] * x + B[1].'''
        return B[0] * x + B[1]

    if x_err is None:
        x_err = np.ones_like(x)
    if y_err is None:
        y_err = np.ones_like(y)

    x, y, x_err, y_err = preprocess([x, y, x_err, y_err])

    linear = Model(f)
    mydata = Data(x, y, wd=1. / np.square(x_err), we=1. / np.square(y_err))
    myodr = ODR(mydata, linear, beta0=[1., 0.])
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
        'k': (k, k_err),
        'b': (b, b_err),
        'x_std': x_std,
        'y_std': y_std,
        'd_std': d_std,
        'func_xy': func_xy,
        'func_yx': func_yx
    }


def get_ODR_nd(
    X,
    y,
    X_err=None,
    y_err=None,
    input_mode="samples_features",  # "samples_features" or "features_samples"
    return_res=False,
):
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
    # 1️⃣ 输入整理
    # =========================

    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array")

    if input_mode == "samples_features":
        n_samples, n_features = X.shape
        X_odr = X.T  # ODR 需要 (p, n)
    elif input_mode == "features_samples":
        n_features, n_samples = X.shape
        X_odr = X
        X = X.T  # 统一内部逻辑为 (n, p)
    else:
        raise ValueError(
            "input_mode must be 'samples_features' or 'features_samples'")

    if y.shape[0] != n_samples:
        raise ValueError("y must have same number of samples as X")

    # =========================
    # 2️⃣ 误差处理（加入数值保护）
    # =========================

    eps = 1e-12

    if X_err is None:
        X_err = np.ones_like(X_odr)
    else:
        X_err = np.asarray(X_err)
        if input_mode == "samples_features":
            X_err = X_err.T

    if y_err is None:
        y_err = np.ones_like(y)

    wd = 1.0 / (np.square(X_err) + eps)
    we = 1.0 / (np.square(y_err) + eps)

    # =========================
    # 3️⃣ 使用 OLS 作为初值（提高收敛稳定性）
    # =========================

    # OLS: y = X k + b
    X_aug = np.column_stack([X, np.ones(n_samples)])
    beta_ols, *_ = np.linalg.lstsq(X_aug, y, rcond=None)

    beta0 = beta_ols.copy()

    # =========================
    # 4️⃣ 定义 ODR 模型
    # =========================

    def f(B, x):
        '''ODR model for p features: dot(B[:-1], x) + B[-1] (x shape (p, n)).'''
        # x shape: (p, n)
        return np.dot(B[:-1], x) + B[-1]

    model = Model(f)
    data = Data(X_odr, y, wd=wd, we=we)
    odr = ODR(data, model, beta0=beta0)

    results = odr.run()

    if return_res:
        return results

    # =========================
    # 5️⃣ 提取结果
    # =========================

    betas = results.beta
    betas_err = results.sd_beta

    k_vec = betas[:-1]
    b = betas[-1]

    # =========================
    # 6️⃣ 预测函数（根据 input_mode 兼容）
    # =========================

    def func_xy(x_input):
        """
        支持:
        - (n_samples, n_features)
        - (n_features, n_samples) 若 input_mode="features_samples"
        """
        x_input = np.asarray(x_input)

        if input_mode == "samples_features":
            return x_input @ k_vec + b
        else:
            # 预期行为：保持与 ODR 数据格式一致
            # 若传入为 (n_features, n_samples)
            if x_input.shape[0] == n_features:
                return np.dot(k_vec, x_input) + b
            else:
                return x_input @ k_vec + b

    # =========================
    # 7️⃣ 残差统计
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
    # 8️⃣ 返回结果
    # =========================

    return {
        "coeffs": list(zip(k_vec, betas_err[:-1])),
        "intercept": (b, betas_err[-1]),
        "y_std": y_std,
        "d_std": d_std,
        "func_xy": func_xy,
        "results": results,
    }


def get_linear_regression(x, y, x_err, y_err):
    '''
    Run the 1D regression suite at once: OLS (both directions), WLS
    (both directions), and unweighted plus weighted ODR.

    Returns
    -------
    dict with keys 'OLS_xy', 'OLS_yx', 'WLS_xy', 'WLS_yx', 'ODR_nw',
    'ODR_w' — each the result dict of the corresponding method
    '''
    return {
        'OLS_xy': get_OLS(x, y),
        'OLS_yx': get_OLS(y, x),
        'WLS_xy': get_WLS(x, y, y_err),
        'WLS_yx': get_WLS(y, x, x_err),
        'ODR_nw': get_ODR(x, y),
        'ODR_w': get_ODR(x, y, x_err, y_err),
    }


def xy2logxy(x, y, x_err, y_err, no_invalid_value_warning=False):
    """
    Convert x, y, x_err, y_err to logx, logy, logx_err, logy_err; log means log10.

    Parameters
    ----------
    x, y, x_err, y_err : array_like

    no_invalid_value_warning : bool, optional
        If True, suppress RuntimeWarning: invalid value encountered in log10.
    
    Returns
    -------
    logx, logy, logx_err, logy_err : array_like
    """

    # Save the current error handling settings
    old_settings = np.seterr(
        invalid='ignore') if no_invalid_value_warning else None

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


def get_string(k,
               b,
               order='xy',
               x_name='x',
               y_name='y',
               k_err=None,
               b_err=None,
               format='.2f'):
    '''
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
    '''
    sign = '-' if np.sign(b) == -1 else '+'

    if order == 'xy':
        return f'{y_name} = {get_with_err_str(k, k_err, format=format)}{x_name} {sign} {get_with_err_str(np.abs(b), b_err, format=format)}'
    elif order == 'yx':
        return f'{x_name} = {get_with_err_str(k, k_err, format=format)}{y_name} {sign} {get_with_err_str(np.abs(b), b_err, format=format)}'


def get_with_err_str(value, err, format='.2f', err_style='pm_latex'):
    '''
    Format a value together with its error, e.g. "1.23$\\pm$0.05".

    Parameters
    ----------
    value: float
    err: float or None
        None renders the bare value
    format: str
        float format specifier
    err_style: str
        error style passed to get_err_str ('pm_latex', 'pm_unicode', 'bracket')
    '''
    err_str = get_err_str(err, style=err_style, format=format)
    return f'{value:{format}}{err_str}'


def get_err_str(err, style='pm_latex', format='.2f'):
    '''
    Format an error alone: '$\\pm$...' (pm_latex, default), '+/-...'
    (pm_unicode), or '(...)' (bracket); an empty string for err=None.

    Parameters
    ----------
    err: float or None
    style: str
        one of 'pm_latex', 'pm_unicode', 'bracket'
    format: str
        float format specifier
    '''

    if style not in ['pm_latex', 'pm_unicode', 'bracket']:
        raise ValueError(
            "style must be one of 'pm_latex', 'pm_unicode', 'bracket'")

    err_str = ''

    if err is not None:
        if style == 'pm_latex':
            err_str = rf'$\pm${err:{format}}'
        elif style == 'pm_unicode':
            err_str = f'+/-{err:{format}}'
        elif style == 'bracket':
            err_str = f'({err:{format}})'

    return err_str


def get_ans_posterior(X, y, y_err=None):
    '''
    Analytic Gaussian posterior of linear coefficients: beta = pinv(X^T X) X^T y.

    Parameters
    ----------
    X: ndarray with shape (N, p)
        design matrix (add a constant column for an intercept)
    y: ndarray with shape (N, )
    y_err: ndarray with shape (N, ), optional
        if given, both X and y are divided by it (equivalent to 1/sigma^2 weights)

    Returns
    -------
    beta: ndarray with shape (p, )
        posterior mean of the coefficients
    Sigma: ndarray with shape (p, p)
        posterior covariance pinv(X^T X)
    '''

    if y_err is not None:
        X = X / y_err[:, None]
        y = y / y_err

    beta = np.linalg.pinv(X.T @ X) @ X.T @ y
    Sigma = np.linalg.pinv(X.T @ X)

    return beta, Sigma


def maximum_likelihood(x, y, x_err, y_err, k0=1, b0=0, sig_int0=0):
    '''
    Maximum-likelihood fit of y = k * x + b with an intrinsic scatter
    sig_int: total sigma^2 = (k x_err)^2 + y_err^2 + sig_int^2.

    Parameters
    ----------
    x, y, x_err, y_err: ndarray with shape (N, )
    k0, b0, sig_int0: float
        starting point of the optimizer

    Returns
    -------
    scipy OptimizeResult; soln.x is (k, b, sig_int)
    '''

    def log_likelihood(theta, x, y, x_err, y_err):
        '''
        y = kx + b
        sig = sqrt((k x_err)^2 + y_err^2 + sig_int^2)
        '''
        k, b, sig_int = theta
        model = k * x + b
        sigma2 = np.square(k * x_err) + np.square(y_err) + np.square(sig_int)
        return -0.5 * np.sum((y - model)**2 / sigma2 + np.log(sigma2))

    x, y, x_err, y_err = preprocess([x, y, x_err, y_err])

    initial = np.array([k0, b0, sig_int0])
    nll = lambda *args: -log_likelihood(*args)
    soln = minimize(nll, initial, args=(x, y, x_err, y_err))
    return soln


def mcmc_posterior(x,
                   y,
                   x_err,
                   y_err,
                   k_range=(-1e10, 1e10),
                   b_range=(-1e10, 1e10),
                   sig_int_range=(0, 1e10),
                   emcee_kwargs=None):
    '''
    emcee posterior sampling of the maximum_likelihood model
    (y = k * x + b with intrinsic scatter; uniform priors over the ranges).

    Parameters
    ----------
    x, y, x_err, y_err: ndarray with shape (N, )
    k_range, b_range, sig_int_range: tuple (low, high)
        uniform prior bounds; walker start points are drawn from them
    emcee_kwargs: dict, optional
        passed to the sampler; recognized keys 'nwalkers' (default 8),
        'steps' (default 5000), 'progress' (default True)

    Returns
    -------
    emcee EnsembleSampler after run_mcmc (use sampler.flatchain etc.)
    '''

    def log_likelihood(theta, x, y, x_err, y_err):
        '''
        y = kx + b
        sig = sqrt((k x_err)^2 + y_err^2 + sig_int^2)
        '''
        k, b, sig_int = theta
        model = k * x + b
        sigma2 = np.square(k * x_err) + np.square(y_err) + np.square(sig_int)
        return -0.5 * np.sum((y - model)**2 / sigma2 + np.log(sigma2))

    def log_prior(theta):
        '''Uniform prior: 0.0 inside the parameter ranges, -inf outside.'''
        k, b, sig_int = theta
        return 0.0 if k_range[0] <= k <= k_range[1] and b_range[
            0] <= b <= b_range[1] and sig_int_range[
                0] <= sig_int <= sig_int_range[1] else -np.inf

    def log_probability(theta, x, y, x_err, y_err):
        '''log_prior + log_likelihood; -inf where the prior forbids.'''
        lp = log_prior(theta)
        return lp + log_likelihood(theta, x, y, x_err,
                                   y_err) if np.isfinite(lp) else -np.inf

    x, y, x_err, y_err = preprocess([x, y, x_err, y_err])

    if emcee_kwargs is None:
        emcee_kwargs = {}

    nwalkers = emcee_kwargs.get('nwalkers', 8)
    ndim = 3

    sampler = emcee.EnsembleSampler(nwalkers,
                                    ndim,
                                    log_probability,
                                    args=(x, y, x_err, y_err))

    pos = np.array([
        np.random.uniform(k_range[0], k_range[1], size=(nwalkers, )),
        np.random.uniform(b_range[0], b_range[1], size=(nwalkers, )),
        np.random.uniform(sig_int_range[0],
                          sig_int_range[1],
                          size=(nwalkers, ))
    ])

    sampler.run_mcmc(pos.T,
                     emcee_kwargs.get('steps', 5000),
                     progress=emcee_kwargs.get('progress', True))

    return sampler


def preprocess(xs):
    '''
    allasarray + remove_bad
    '''
    return remove_bad(all_asarray(xs))
