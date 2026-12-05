"""Robust statistics: iterative sigma clipping built on the weighted estimators of asa.weighted_statistic."""

from __future__ import annotations

import numpy as np

from asa import weighted_statistic as ws


def sigma_clip(
    x: np.ndarray,
    *,
    n_sigma: float = 3,
    n: int = 10,
    x_err: np.ndarray | None = None,
    use_median: bool = True,
    use_quantile: bool = True,
) -> tuple[np.ndarray | np.floating, np.ndarray | np.floating, np.ndarray]:
    """Sigma-clip x: iteratively re-estimate its center and scale, dropping the outliers.

    Parameters
    ----------
    x : array_like
        The data to clip.
    n_sigma : float, optional
        The number of standard deviations beyond which a sample is an
        outlier. Default is 3.
    n : int, optional
        The maximum number of iterations. Default is 10.
    x_err : array_like, optional
        The uncertainty of each sample: the weights are 1 / x_err**2 and the
        outlier criterion widens by the quadrature sum with x_err. Default is
        None (unit weights, no widening).
    use_median : bool, optional
        Use the median (True) or the mean (False) as the center. Default is
        True.
    use_quantile : bool, optional
        Use half the 16-84 quantile range (True) or the weighted standard
        deviation (False) as the scale. Default is True.

    Returns
    -------
    floating or ndarray
        The center of the clipped data: the median or the mean, as `use_median`
        selects.
    floating or ndarray
        The scale of the clipped data: the quantile half-range or the standard
        deviation, as `use_quantile` selects.
    ndarray of bool
        The mask of the samples that survive the last iteration.

    Notes
    -----
    Each iteration estimates the center `m` and the scale `s` of the good
    samples, weighted by 1 / x_err**2 when `x_err` is given, then keeps the
    samples with ``|x - m| < n_sigma * sqrt(s**2 + x_err**2)`` (x_err = 0 when
    it is not given). The loop stops when the center and the scale do not
    change any more, or after `n` iterations.

    Examples
    --------
    >>> data = np.array([1, 2, 3, 4, 100])
    >>> m, s, is_good = sigma_clip(data)
    >>> is_good
    array([ True,  True,  True,  True, False])
    """

    if x_err is not None:
        w = 1 / x_err**2
    else:
        x_err = np.zeros_like(x)
        w = np.ones_like(x)

    cen_func = ws.median if use_median else ws.mean

    if use_quantile:

        def std_func(x: np.ndarray, *, w: np.ndarray) -> np.ndarray | np.floating:
            """Half the 16-84 weighted quantile range."""
            return (ws.quantile(x, w=w, q=0.84) - ws.quantile(x, w=w, q=0.16)) / 2
    else:
        std_func = ws.std

    is_good = np.ones_like(x, dtype=bool)
    m_old: float | np.ndarray | np.floating = np.nan
    s_old: float | np.ndarray | np.floating = np.nan

    for _ in range(n):
        m = cen_func(x[is_good], w=w[is_good])
        s = std_func(x[is_good], w=w[is_good])
        sigma_in = np.sqrt(s**2 + x_err**2)
        is_good = np.abs(x - m) < n_sigma * sigma_in
        if (m == m_old) and (s == s_old):
            break
        m_old = m
        s_old = s

    return m, s, is_good
