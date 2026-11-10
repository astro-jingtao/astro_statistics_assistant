"""Robust statistics: iterative sigma clipping built on the weighted estimators of asa.weighted_statistic."""

from __future__ import annotations

import numpy as np

from asa import weighted_statistic as ws


def sigma_clip(x: np.ndarray,
               n_sigma: float = 3,
               n: int = 10,
               x_err: np.ndarray | None = None,
               use_median: bool = True,
               use_quantile: bool = True
               ) -> tuple[np.ndarray | np.floating, np.ndarray | np.floating, np.ndarray]:
    """
    Perform sigma-clipping on a dataset to remove outliers.

    Parameters
    ----------
    x : array_like
        The input data array to be clipped.
    n_sigma : float, optional
        The number of standard deviations to use for clipping. Default is 3.
    n : int, optional
        The maximum number of iterations to perform. Default is 10.
    x_err : array_like, optional
        The uncertainties in the input data.
    use_median: bool, optional
        If True, the median is used as the central estimator. If False, the
        mean is used. Default is True.
    use_quantile: bool, optional
        If True, the standard deviation is calculated as the half of the difference
        between the 84th and 16th percentiles. If False, the standard deviation
        is calculated in the usual way. Default is True.

    Returns
    -------
    m : float
        The central value of the clipped data (the median if `use_median` is
        True, the mean otherwise).
    s : float
        The clipped standard deviation of the data.
    is_good : array_like of bool
        A boolean array indicating which data points are considered good (i.e.,
        not outliers) after clipping.

    Notes
    -----
    This function performs sigma-clipping on the input data `x` by iteratively
    re-estimating the center and scale of the data, excluding points
    that are more than `n_sigma` standard deviations away from the mean. The
    process is repeated for a maximum of `n` iterations or until convergence
    (i.e., when the set of good points does not change between iterations).

    If uncertainties `x_err` are provided, they are used to weight the data
    points in the calculation of the mean and standard deviation. If not
    provided, all points are treated as having equal weight.

    If uncertainties `x_err` are provided, the standard deviation of the each data
    point is calculated as the quadrature sum of the intrinsic standard deviation
    and the uncertainty in the data point.

    The function returns the clipped mean `m`, the clipped standard deviation
    `s`, and a boolean array `is_good` that indicates which data points are
    considered good after the clipping process.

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

        def std_func(x: np.ndarray, w: np.ndarray) -> np.ndarray | np.floating:
            """Half the 16-84 weighted quantile range."""
            return (ws.quantile(x, w, q=0.84) - ws.quantile(x, w, q=0.16)) / 2
    else:
        std_func = ws.std

    is_good = np.ones_like(x, dtype=bool)
    m_old: float | np.ndarray | np.floating = np.nan
    s_old: float | np.ndarray | np.floating = np.nan

    for _ in range(n):
        m = cen_func(x[is_good], w[is_good])
        s = std_func(x[is_good], w[is_good])
        sigma_in = np.sqrt(s**2 + x_err**2)
        is_good = np.abs(x - m) < n_sigma * sigma_in
        if (m == m_old) and (s == s_old):
            break
        m_old = m
        s_old = s

    return m, s, is_good
