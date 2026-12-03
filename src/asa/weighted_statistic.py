"""Weighted descriptive statistics: quantile, median, mean, standard deviation, and the standard errors of these estimators."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

import numpy as np
from sklearn.neighbors import KernelDensity

from asa.Bcorner import quantile as _quantile

# TODO: in batch by axis


def xw_asarray_wrapper(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator for weighted-statistic functions: converts the x and w
    arguments to ndarrays with np.asarray (leaving w as None when not given)
    before calling func."""

    @wraps(func)
    def wrapper(x: np.ndarray, w: np.ndarray | None = None, **kwargs) -> Any:
        """Call the decorated function on asarray-converted x and w."""
        w = np.asarray(w) if w is not None else None
        x = np.asarray(x)
        return func(x, w=w, **kwargs)

    return wrapper


@xw_asarray_wrapper
def quantile(x: np.ndarray, w: np.ndarray | None = None, q: float = 0.5, **kwargs) -> np.ndarray:
    """Weighted quantile of x at level(s) q, computed with the Bcorner
    weighted-quantile estimator (kwargs are forwarded to it); returns an
    ndarray."""
    return np.array(_quantile(x, q, w, **kwargs)[0])


@xw_asarray_wrapper
def median(x: np.ndarray, w: np.ndarray | None = None) -> np.ndarray | np.floating:
    """Median of x, or the weighted median (the q = 0.5 weighted quantile)
    when weights are given."""
    return np.median(x) if w is None else quantile(x, w=w, q=0.5)


@xw_asarray_wrapper
def mean(
    x: np.ndarray, w: np.ndarray | None = None, axis: int | None = None, keepdims: bool = False
) -> np.ndarray | np.floating:
    """(Weighted) mean of x along axis; with weights, x and w are broadcast
    against each other and averaged with np.average."""
    if w is None:
        return np.mean(x, axis=axis, keepdims=keepdims)
    x, w = broadcast_arrays(x, w)
    return np.average(x, weights=w, axis=axis, keepdims=keepdims)


@xw_asarray_wrapper
def std(
    x: np.ndarray,
    w: np.ndarray | None = None,
    ddof: int = 0,
    axis: int | None = None,
) -> np.ndarray | np.floating:  # sourcery skip: remove-unnecessary-else
    """
    (Weighted) standard deviation of x along axis.

    Note that the w here is considered as reliability weights.
    However, the weights in DescrStatsW is frequency weights.

    https://en.wikipedia.org/wiki/Weighted_arithmetic_mean#Weighted_sample_variance

    Because the ddof with weight is a so complex concept
    We use the effect sample size for ddof correction in weighted std
    https://en.wikipedia.org/wiki/Design_effect#Effective_sample_size
    """

    if w is None:
        return np.std(x, ddof=ddof, axis=axis)
    x, w = broadcast_arrays(x, w)

    N = get_effect_sample_size(w, axis=axis) if w is not None else x.size

    _var = (
        np.average((x - mean(x, w, axis=axis, keepdims=True)) ** 2, weights=w, axis=axis)
        * N
        / (N - ddof)
    )
    _var = np.atleast_1d(_var)
    _var[(N - ddof) <= 0] = np.nan
    return np.squeeze(np.sqrt(_var))


@xw_asarray_wrapper
def std_mean(x: np.ndarray, w: np.ndarray | None = None, ddof: int = 0) -> np.ndarray | np.floating:
    """
    Standard error of the (weighted) mean: std / sqrt(N_eff).

    The ddof only affects the estimation of std
    We use the effect sample size as the denominator
    https://en.wikipedia.org/wiki/Design_effect#Effective_sample_size
    """
    N = get_effect_sample_size(w) if w is not None else x.size
    return std(x, w=w, ddof=ddof) / np.sqrt(N)


@xw_asarray_wrapper
def std_median(x: np.ndarray, w: np.ndarray | None = None, **kde_kwargs) -> float:
    """
    Standard error of the (weighted) median, estimated from a kernel density
    fit of x: 1 / (2 f(m) sqrt(N_eff)), with f the fitted PDF evaluated at
    the weighted median m and N_eff the effective sample size. kde_kwargs are
    forwarded to sklearn's KernelDensity; returns NaN when the median is NaN.
    """
    kde = KernelDensity(**kde_kwargs).fit(x.reshape(-1, 1), sample_weight=w)
    m = median(x, w)
    if np.isnan(m):
        return np.nan
    fm = np.exp(kde.score_samples(np.array([[m]])))
    N = get_effect_sample_size(w) if w is not None else x.size
    return 1 / (2 * fm * np.sqrt(N))[0]


@xw_asarray_wrapper
def std_std(x: np.ndarray, w: np.ndarray | None = None, ddof: int = 1) -> np.ndarray | np.floating:
    """
    Standard error of the (weighted) sample standard deviation (Gaussian
    approximation): std * sqrt((N_eff**2 - 1) / (N_eff - ddof)**2 - 1) / 2.

    The ddof only affects the estimation of std
    We use the effect sample size as the denominator.
    The default is ddof=1: the factor under the square root is positive
    only then (with ddof=0 it is -1/N_eff**2 and the result is NaN).
    """
    N = get_effect_sample_size(w) if w is not None else x.size
    factor = np.sqrt((N**2 - 1) / (N - ddof) ** 2 - 1)
    return std(x, w=w, ddof=ddof) * factor / 2


def get_effect_sample_size(w: np.ndarray, axis: int | None = None) -> np.ndarray | np.floating:
    """Effective sample size of the weights w along axis: (sum w)**2 / sum(w**2)."""
    V1 = np.sum(w, axis=axis)
    V2 = np.sum(w**2, axis=axis)
    return V1**2 / V2


def broadcast_arrays(*args: np.ndarray) -> list[np.ndarray]:
    """
    Broadcasts any number of arrays against each other.

    Parameters
    ----------
    *args : array-like
        The arrays to broadcast.

    Returns
    -------
    broadcasted_arrays : list
        The broadcasted arrays.

    Notes
    -----
    Different from `np.broadcast_arrays`, which does not support
    broadcasting (n,) to (n, m).
    """
    if len(args) == 0:
        return []

    ones_lst = [np.ones_like(arg) for arg in args]
    all_ones = ones_lst[0]
    for ones in ones_lst[1:]:
        all_ones = all_ones * ones

    broadcasted_arrays = [arg * all_ones for arg in args]
    return broadcasted_arrays
