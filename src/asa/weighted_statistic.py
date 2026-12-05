"""Weighted descriptive statistics: quantile, median, mean, standard deviation and the standard errors of these estimators.

Every function reduces the whole array by default (``axis=None``) or along one
``axis`` (numpy semantics for the result shape); the weights are per sample
and broadcast against ``x``. The moments (``mean``, ``std`` and their errors)
treat the weights as reliability weights: the unbiased variance estimator
uses the effective sample size ``(sum w)**2 / sum(w**2)``. ``quantile`` and
``median`` interpolate the sorted samples against their cumulative weight
(equal weights reproduce numpy's default linear percentile) and ignore
samples with a non-finite value or weight; the other functions follow numpy
and propagate non-finite values as NaN unless the caller cleans the data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any

import numpy as np
from sklearn.neighbors import KernelDensity

from asa.utils import broadcast_arrays, flag_bad


def xw_asarray_wrapper(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator of the weighted-statistic functions: call func on asarray-converted x and w.

    Parameters
    ----------
    func : callable
        The decorated function; it takes x positionally and w by keyword.

    Returns
    -------
    callable
        The wrapper ``(x, **kwargs)``: x and a given w are converted with
        np.asarray (w stays None when not given) before func is called.
    """

    @wraps(func)
    def wrapper(x: np.ndarray, **kwargs: Any) -> Any:
        """Call func on the asarray-converted x and w (w stays keyword-only)."""
        if kwargs.get("w") is not None:
            kwargs["w"] = np.asarray(kwargs["w"])
        return func(np.asarray(x), **kwargs)

    return wrapper


def _broadcast_weights(x: np.ndarray, w: np.ndarray | None) -> np.ndarray | None:
    """Broadcast the weights to the full shape of x.

    Parameters
    ----------
    x : array_like
        The samples.
    w : array_like or None
        The per-sample weights; None stays None.

    Returns
    -------
    ndarray or None
        The weights with the shape of x (None when w is None).

    Raises
    ------
    ValueError
        If a weight is negative.
    """
    if w is None:
        return None
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    return broadcast_arrays(x, w)[1]


def _n_effective(x: np.ndarray, w: np.ndarray | None, axis: int | None) -> Any:
    """Effective sample size along axis.

    Parameters
    ----------
    x : ndarray
        The samples (their count is used without weights).
    w : ndarray or None
        The full-shape weights, or None.
    axis : int or None
        The reduced axis; None for the whole array.

    Returns
    -------
    int or ndarray
        The number of samples without weights, (sum w)**2 / sum(w**2) with
        weights.
    """
    if w is None:
        return x.size if axis is None else x.shape[axis]
    return get_effect_sample_size(w, axis=axis)


def _dof_guarded(values: Any, dof: Any) -> Any:
    """Keep the values whose degrees of freedom are positive, NaN elsewhere.

    Parameters
    ----------
    values : array_like
        The estimates to guard.
    dof : array_like
        The degrees of freedom of each estimate, broadcast against values.

    Returns
    -------
    ndarray
        `values` with NaN in place of every entry whose dof is not positive
        (the selection raises no RuntimeWarning on the invalid entries).
    """
    values, dof = np.broadcast_arrays(values, dof)
    return np.where(dof > 0, values, np.nan)


def _quantile_1d(x: np.ndarray, w: np.ndarray | None, q: np.ndarray) -> np.ndarray:
    """Quantiles q of the clean 1-D sample x (optional weights w)."""
    if w is None:
        return np.percentile(x, 100.0 * q)
    idx = np.argsort(x)
    x_sorted, w_sorted = x[idx], w[idx]
    if x_sorted.size == 1:
        return np.full(q.shape, x_sorted[0])
    # cumulative weight before each sample, scaled from 0 to 1 (equal
    # weights give numpy's linear percentile positions 0, 1/(n-1), ..., 1)
    cdf = np.cumsum(w_sorted)[:-1]
    if not cdf[-1] > 0:
        return np.full(q.shape, np.nan)
    cdf = np.append(0.0, cdf / cdf[-1])
    return np.interp(q, cdf, x_sorted)


def _iter_slices(
    x: np.ndarray, w: np.ndarray | None, axis: int | None
) -> tuple[np.ndarray, np.ndarray | None, tuple]:
    """Re-arrange x and w for a reduction along axis.

    Parameters
    ----------
    x : ndarray
        The samples.
    w : ndarray or None
        The weights, same shape as x (or None).
    axis : int or None
        The reduced axis; None makes the whole array one slice.

    Returns
    -------
    ndarray
        (n_slices, n_samples) view of x.
    ndarray or None
        The same view of w.
    tuple
        The shape of one slice (empty for axis=None).
    """
    if axis is None:
        return x.reshape(1, -1), None if w is None else w.reshape(1, -1), ()
    x = np.moveaxis(x, axis, 0)
    w = None if w is None else np.moveaxis(w, axis, 0)
    shape_tail = x.shape[1:]
    return (
        x.reshape(x.shape[0], -1).T,
        None if w is None else w.reshape(x.shape[0], -1).T,
        shape_tail,
    )


def _clean_slices(
    x_slices: np.ndarray, w_slices: np.ndarray | None
) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """Per slice, the samples with a finite value and weight."""
    cleaned = []
    for j, x_slice in enumerate(x_slices):
        good = ~flag_bad(x_slice)
        if w_slices is not None:
            good &= ~flag_bad(w_slices[j])
        cleaned.append((x_slice[good], None if w_slices is None else w_slices[j][good]))
    return cleaned


@xw_asarray_wrapper
def quantile(
    x: np.ndarray,
    w: np.ndarray | None = None,
    *,
    q: float | Sequence[float] = 0.5,
    N_min: int = 2,
    axis: int | None = None,
) -> np.ndarray:
    """(Weighted) quantile(s) of x at level(s) q.

    Samples with a non-finite value or weight are ignored first. The sorted
    samples are interpolated against their cumulative weight; without
    weights this is numpy's default (linear) percentile. A slice with fewer
    than N_min clean samples gives NaN.

    Parameters
    ----------
    x : array_like
        The samples.
    w : array_like, optional
        Per-sample weights, broadcast against x; all equal when None.
    q : float or sequence of float, optional
        Quantile level(s) in [0, 1]; 0.5 by default.
    N_min : int, optional
        The minimum number of clean samples a slice needs; otherwise NaN.
    axis : int or None, optional
        The axis reduced; the whole array when None (default).

    Returns
    -------
    ndarray
        Shape ``q.shape`` for axis=None and ``x.shape without axis + q.shape``
        otherwise (a 0-d array for a scalar q reduced to the whole array).

    Raises
    ------
    ValueError
        If q is outside [0, 1] or a weight is negative.
    """
    q_shape = np.shape(q)
    q_arr = np.asarray(q, dtype=float).reshape(-1)
    if np.any(q_arr < 0.0) or np.any(q_arr > 1.0):
        raise ValueError("Quantiles must be between 0 and 1")
    w = _broadcast_weights(x, w)
    x_slices, w_slices, shape_tail = _iter_slices(x, w, axis)

    out = np.full((q_arr.size, x_slices.shape[0]), np.nan)
    for j, (x_clean, w_clean) in enumerate(_clean_slices(x_slices, w_slices)):
        if x_clean.size >= N_min:
            out[:, j] = _quantile_1d(x_clean, w_clean, q_arr)

    return out.reshape(q_shape + shape_tail)


@xw_asarray_wrapper
def median(
    x: np.ndarray, w: np.ndarray | None = None, *, axis: int | None = None
) -> np.ndarray | np.floating:
    """Median of x, or the weighted median (the q = 0.5 weighted quantile,
    a single clean sample being its own median) when weights are given.

    Parameters
    ----------
    x : array_like
        The samples.
    w : array_like, optional
        Per-sample weights, broadcast against x; all equal when None.
    axis : int or None, optional
        The axis reduced; the whole array when None (default).

    Returns
    -------
    ndarray or np.floating
        The median along axis (0-d / scalar-like for axis=None).
    """
    if w is None:
        return np.median(x, axis=axis)
    return quantile(x, w=w, q=0.5, N_min=1, axis=axis)


@xw_asarray_wrapper
def mean(
    x: np.ndarray,
    w: np.ndarray | None = None,
    *,
    axis: int | None = None,
    keepdims: bool = False,
) -> np.ndarray | np.floating:
    """(Weighted) mean of x along axis; with weights, x and w are broadcast
    against each other and averaged with np.average.

    Parameters
    ----------
    x : array_like
        The samples.
    w : array_like, optional
        Per-sample weights, broadcast against x; all equal when None.
    axis : int or None, optional
        The axis reduced; the whole array when None (default).
    keepdims : bool, optional
        Keep the reduced axis as a length-1 dimension.

    Returns
    -------
    ndarray or np.floating
        The mean along axis (0-d / scalar-like for axis=None).
    """
    # keepdims is passed as a literal: the numpy stubs type it as a Literal flag
    if w is None:
        if keepdims:
            return np.mean(x, axis=axis, keepdims=True)
        return np.mean(x, axis=axis)
    x, w = broadcast_arrays(x, w)
    if keepdims:
        return np.average(x, weights=w, axis=axis, keepdims=True)
    return np.average(x, weights=w, axis=axis)


@xw_asarray_wrapper
def std(
    x: np.ndarray, w: np.ndarray | None = None, *, ddof: int = 0, axis: int | None = None
) -> np.ndarray | np.floating:
    """(Weighted) standard deviation of x along axis.

    The weights are reliability weights: the weighted variance is corrected
    by the effective sample size N_eff = (sum w)**2 / sum(w**2),
    ``var = sum(w (x - mean)**2) / sum(w) * N_eff / (N_eff - ddof)``, the
    unbiased estimator of
    https://en.wikipedia.org/wiki/Weighted_arithmetic_mean#Weighted_sample_variance
    at ddof=1 and numpy's std when the weights are all equal. A slice whose
    N_eff - ddof is not positive gives NaN.

    Parameters
    ----------
    x : array_like
        The samples.
    w : array_like, optional
        Per-sample weights, broadcast against x; all equal when None.
    ddof : int, optional
        Delta degrees of freedom, removed from the sample count (without
        weights) or from N_eff (with weights). Default is 0.
    axis : int or None, optional
        The axis reduced; the whole array when None (default).

    Returns
    -------
    ndarray or np.floating
        The standard deviation along axis (0-d / scalar-like for axis=None).
    """
    if w is None:
        return np.std(x, ddof=ddof, axis=axis)
    w = _broadcast_weights(x, w)
    n_eff = _n_effective(x, w, axis)
    m = mean(x, w=w, axis=axis, keepdims=True)
    var = np.average((x - m) ** 2, weights=w, axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_unbiased = var * n_eff / (n_eff - ddof)
    return np.sqrt(_dof_guarded(var_unbiased, n_eff - ddof))


@xw_asarray_wrapper
def std_mean(
    x: np.ndarray, w: np.ndarray | None = None, *, ddof: int = 0, axis: int | None = None
) -> np.ndarray | np.floating:
    """Standard error of the (weighted) mean along axis: std / sqrt(N_eff).

    ddof only affects the estimation of the std; N_eff is the sample count
    without weights and (sum w)**2 / sum(w**2) with weights.

    Parameters
    ----------
    x : array_like
        The samples.
    w : array_like, optional
        Per-sample weights, broadcast against x; all equal when None.
    ddof : int, optional
        Delta degrees of freedom of the std. Default is 0.
    axis : int or None, optional
        The axis reduced; the whole array when None (default).

    Returns
    -------
    ndarray or np.floating
        The standard error of the mean along axis (0-d / scalar-like for
        axis=None); NaN where N_eff is not positive.
    """
    w = _broadcast_weights(x, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = std(x, w=w, ddof=ddof, axis=axis) / np.sqrt(_n_effective(x, w, axis))
    return _dof_guarded(se, _n_effective(x, w, axis))


def _rule_of_thumb_bandwidth(x: np.ndarray, w: np.ndarray | None, rule: str) -> float:
    """Scale-aware rule-of-thumb KDE bandwidth of one clean 1-D sample.

    Parameters
    ----------
    x : ndarray
        The (finite) samples of the slice.
    w : ndarray or None
        The weights of the samples, or None.
    rule : str
        'silverman': 0.9 min(std, IQR/1.34) N_eff^(-1/5); 'scott': std
        N_eff^(-1/5), from the (weighted) std and quantiles of the sample.

    Returns
    -------
    float
        The bandwidth.

    Raises
    ------
    ValueError
        If rule is neither 'silverman' nor 'scott'.

    Notes
    -----
    sklearn's own 'scott' / 'silverman' rules ignore the scale of the data,
    these do not.
    """
    factor = float(_n_effective(x, w, None)) ** -0.2
    s = float(std(x, w=w))
    if rule == "scott":
        return s * factor
    if rule == "silverman":
        q25, q75 = quantile(x, w=w, q=[0.25, 0.75], N_min=1)
        return 0.9 * min(s, (q75 - q25) / 1.34) * factor
    raise ValueError(f"bandwidth must be a float, 'silverman' or 'scott', got {rule!r}")


def _std_median_1d(x: np.ndarray, w: np.ndarray | None, kde_kwargs: dict[str, Any]) -> float:
    """Standard error of the (weighted) median of one clean 1-D slice.

    From a kernel density fit of x: 1 / (2 f(m) sqrt(N_eff)), with f the
    fitted PDF at the median m.

    Parameters
    ----------
    x : ndarray
        The (finite) samples of the slice.
    w : ndarray or None
        The weights of the samples, or None.
    kde_kwargs : dict
        Keyword arguments of sklearn.neighbors.KernelDensity; a string
        `bandwidth` ('silverman' / 'scott') is replaced by the rule-of-thumb
        bandwidth of the slice.

    Returns
    -------
    float
        The standard error; NaN for an empty slice, a zero bandwidth, an
        undefined median or a non-positive density at the median.
    """
    if x.size == 0:
        return np.nan
    bandwidth = kde_kwargs["bandwidth"]
    if isinstance(bandwidth, str):
        bandwidth = _rule_of_thumb_bandwidth(x, w, bandwidth)
        if not bandwidth > 0:
            return np.nan
    kde = KernelDensity(**{**kde_kwargs, "bandwidth": bandwidth}).fit(
        x.reshape(-1, 1), sample_weight=w
    )
    m = median(x, w=w)
    if np.isnan(m):
        return np.nan
    fm = np.exp(kde.score_samples(np.array([[m]])))[0]
    n_eff = _n_effective(x, w, None)
    if not (fm > 0 and n_eff > 0):
        return np.nan
    return float(1 / (2 * fm * np.sqrt(n_eff)))


@xw_asarray_wrapper
def std_median(
    x: np.ndarray,
    w: np.ndarray | None = None,
    *,
    axis: int | None = None,
    **kde_kwargs: Any,
) -> np.ndarray | np.floating:
    """Standard error of the (weighted) median along axis, estimated from a
    kernel density fit of x: 1 / (2 f(m) sqrt(N_eff)), with f the fitted
    PDF evaluated at the median m and N_eff the effective sample size.

    Samples with a non-finite value or weight are ignored. One kernel
    density is fitted per slice; kde_kwargs are forwarded to sklearn's
    KernelDensity. `bandwidth` defaults to 'silverman'; 'silverman' and
    'scott' select the rule-of-thumb bandwidth computed from the (weighted)
    scale of the slice (a fixed bandwidth would tie the estimate to the
    scale of x), a float goes to sklearn unchanged.

    Parameters
    ----------
    x : array_like
        The samples.
    w : array_like, optional
        Per-sample weights, broadcast against x; all equal when None.
    axis : int or None, optional
        The axis reduced; the whole array when None (default).
    **kde_kwargs
        Forwarded to sklearn.neighbors.KernelDensity; `bandwidth` defaults
        to 'silverman'.

    Returns
    -------
    ndarray or np.floating
        The standard error of the median along axis (0-d / scalar-like for
        axis=None); NaN for a slice without usable samples (a constant
        slice has no scale and gives NaN with a rule-of-thumb bandwidth).

    Raises
    ------
    ValueError
        If a weight is negative, or `bandwidth` is a string other than
        'silverman' / 'scott'.
    """
    kde_kwargs.setdefault("bandwidth", "silverman")
    w = _broadcast_weights(x, w)
    x_slices, w_slices, shape_tail = _iter_slices(x, w, axis)
    out = np.array(
        [
            _std_median_1d(x_clean, w_clean, kde_kwargs)
            for x_clean, w_clean in _clean_slices(x_slices, w_slices)
        ]
    )
    return out.reshape(shape_tail)


@xw_asarray_wrapper
def std_std(
    x: np.ndarray, w: np.ndarray | None = None, *, ddof: int = 0, axis: int | None = None
) -> np.ndarray | np.floating:
    """Standard error of the (weighted) sample standard deviation along axis
    (Gaussian approximation): std * sqrt(2 / (N_eff - ddof)) / 2.

    The factor is the delta method on the variance: with s^2 the variance
    estimate of nu = N_eff - ddof degrees of freedom, Var(s^2) ~ 2 sigma^4 /
    nu, hence SE(s) ~ s / 2 * sqrt(2 / nu). At ddof=0 this is the textbook
    s / sqrt(2 N); at ddof=1 it is s / 2 * sqrt(2 / (N - 1)).

    Parameters
    ----------
    x : array_like
        The samples.
    w : array_like, optional
        Per-sample weights, broadcast against x; all equal when None.
    ddof : int, optional
        Delta degrees of freedom, used both by the std and in the factor.
        Default is 0.
    axis : int or None, optional
        The axis reduced; the whole array when None (default).

    Returns
    -------
    ndarray or np.floating
        The standard error of the std along axis (0-d / scalar-like for
        axis=None); NaN where N_eff - ddof is not positive.
    """
    w = _broadcast_weights(x, w)
    n_eff = np.asarray(_n_effective(x, w, axis))
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.sqrt(2.0 / (n_eff - ddof))
    return std(x, w=w, ddof=ddof, axis=axis) * _dof_guarded(factor, n_eff - ddof) / 2


def get_effect_sample_size(w: np.ndarray, *, axis: int | None = None) -> np.ndarray | np.floating:
    """Effective sample size of the weights w along axis: (sum w)**2 / sum(w**2).

    Parameters
    ----------
    w : array_like
        The weights.
    axis : int or None, optional
        The axis reduced; the whole array when None (default).

    Returns
    -------
    ndarray or np.floating
        The effective sample size along axis.
    """
    V1 = np.sum(w, axis=axis)
    V2 = np.sum(w**2, axis=axis)
    return V1**2 / V2
