'''Binning utilities: robust binned statistics, 2D map binning, per-bin statistic computation and empirical PDF estimation.'''

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from astropy.stats import poisson_conf_interval
import numpy as np
from scipy import interpolate
from scipy.stats import binned_statistic, binned_statistic_2d

from asa import weighted_statistic as w
from asa.utils import flag_bad

_range = range


def binned_statistic_robust(x: np.ndarray,
                            values: np.ndarray,
                            statistic: str | Callable[[np.ndarray], float] = 'mean',
                            bins: int | np.ndarray | str = 10,
                            range: tuple[float, float] | None = None,
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    scipy.stats.binned_statistic with non-finite samples (NaN/inf in x or
    values) excluded; binnumber is -1 for the excluded samples.

    Deal with the nan and inf:
        statistic_res: ignore
        bin_edges: ignore
        binnumber: -1
    '''
    is_bad = flag_bad(x) | flag_bad(values)
    _x = x[~is_bad]
    _values = values[~is_bad]

    _bins = np.histogram_bin_edges(_x, bins=bins, range=range)

    statistic_res, bin_edges, _binnumber = binned_statistic(
        _x, _values, statistic=statistic, bins=_bins, range=range)

    binnumber = np.full(len(x), -1)
    binnumber[~is_bad] = _binnumber

    return statistic_res, bin_edges, binnumber


def binned_statistic_2d_robust(x: np.ndarray,
                               y: np.ndarray,
                               values: np.ndarray,
                               statistic: str | Callable[[np.ndarray], float] = 'mean',
                               bins: int | np.ndarray | str = 10,
                               range: tuple[float, float, float, float] | None = None,
                               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''
    scipy.stats.binned_statistic_2d with non-finite samples (NaN/inf in x, y
    or values) excluded; binnumber has shape (2, N) with -1 for the excluded
    samples.

    Note that expand_binnumbers is always True
    '''

    is_bad = flag_bad(x) | flag_bad(y) | flag_bad(values)
    _x = x[~is_bad]
    _y = y[~is_bad]
    _values = values[~is_bad]

    statistic_res, x_edge, y_edge, _binnumber = binned_statistic_2d(
        _x,
        _y,
        _values,
        statistic=statistic,
        bins=bins,
        range=range,
        expand_binnumbers=True)

    binnumber_x = np.full(len(x), -1)
    binnumber_y = np.full(len(y), -1)
    binnumber_x[~is_bad] = _binnumber[0]
    binnumber_y[~is_bad] = _binnumber[1]
    binnumber = np.stack([binnumber_x, binnumber_y], axis=0)

    return statistic_res, x_edge, y_edge, binnumber


def bin_2d(x: np.ndarray,
           y: np.ndarray,
           z: np.ndarray,
           bins: int | np.ndarray | str = 10,
           range: tuple[float, float, float, float] | None = None,
           min_data: int = 0,
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Bin z against (x, y) and return the per-bin mean as a 2D map.

    Parameters
    ----------
    x, y, z : array_like
        Sample coordinates and values.
    bins, range : optional
        Forwarded to scipy.stats.binned_statistic_2d.
    min_data : int, optional
        Bins with at most this many samples are set to NaN. Default is 0.

    Returns
    -------
    X, Y : ndarray
        Meshgrid of the bin centers, matching the orientation of Z.
    Z : ndarray
        Mean of z per bin, transposed to the meshgrid orientation (NaN in
        empty or insufficiently populated bins).
    x_edges, y_edges : ndarray
        The bin edges.
    """
    # TODO: support with weights, support more statistic
    Z, x_edges, y_edges, _ = binned_statistic_2d(x,
                                                 y,
                                                 z,
                                                 statistic='mean',
                                                 bins=bins,
                                                 range=range)
    N, x_edges, y_edges, _ = binned_statistic_2d(x,
                                                 y,
                                                 z,
                                                 statistic='count',
                                                 bins=bins,
                                                 range=range)
    Z[min_data >= N] = np.nan
    Z = Z.T
    x_center, y_center = 0.5 * (x_edges[1:] + x_edges[:-1]), 0.5 * (
        y_edges[1:] + y_edges[:-1])
    X, Y = np.meshgrid(x_center, y_center)
    return X, Y, Z, x_edges, y_edges


def bin_1d(x: np.ndarray,
           y: np.ndarray,
           weights: np.ndarray | None = None,
           x_statistic: str | list[str] | None = None,
           y_statistic: str | list[str] | None = None,
           bins: int | np.ndarray | str = 10,
           quantile: bool = False,
           range: tuple[float, float] | None = None,
           min_data: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    # TODO: count
    '''
    Bin y (and optionally x) statistics per bin of x.

    input:
        x_statistic, List[str]:
            'mean', 'median', 'std', 'std_mean', 'std_median', 'std_std', 'q:x' (x is a number between 0 and 1)
        y_statistic, List[str]:
            'mean', 'median', 'std', 'std_mean', 'std_median', 'std_std', 'q:x' (x is a number between 0 and 1)
        bins, int:
            The number of bins.
        quantile, bool:
            If True, the binning is done in quantiles (equal-population bins).
        weights:
            Sample weights forwarded to the per-bin statistics.
        range:
            Range of the bins, as in np.histogram.
        min_data:
            Bins with at most this many samples get NaN statistics.
        
    notes:
        x_statistic defaults to [] and y_statistic to ['mean'];
        bins with at most min_data samples get NaN statistics.

    returns:
        center, edges, bin_index, statistic
        statistic is a dict with one ndarray per requested statistic,
        keyed 'x_<name>' / 'y_<name>'.
    '''

    if x_statistic is None:
        x_statistic = []
    elif isinstance(x_statistic, str):
        x_statistic = [x_statistic]

    if y_statistic is None:
        y_statistic = ['mean']
    elif isinstance(y_statistic, str):
        y_statistic = [y_statistic]

    if quantile:
        if isinstance(bins, int):
            bins = np.linspace(0, 1, bins + 1)
        bins = np.quantile(x, np.asarray(bins))
        if np.diff(bins).min() == 0:
            bins = int(np.size(bins)) - 1
            print(
                f'Warning: quantile bins have non-unique values,\n usually due to too many bins compared to the data size.\n Back to bins = {bins}. '
            )

    _, edges, bin_index = binned_statistic_robust(x,
                                                  y,
                                                  statistic='count',
                                                  bins=bins,
                                                  range=range)

    # sourcery skip: dict-comprehension
    statistic: dict[str, Any] = {}
    for x_stat in x_statistic:
        statistic[f'x_{x_stat}'] = []
    for y_stat in y_statistic:
        statistic[f'y_{y_stat}'] = []

    for i in _range(1, len(edges)):
        in_this_bin = (bin_index == i)
        N_in_this_bin = in_this_bin.sum()

        for x_stat in x_statistic:
            if N_in_this_bin <= min_data:
                statistic[f'x_{x_stat}'].append(np.nan)
            else:
                _weights = None if weights is None else weights[in_this_bin]
                statistic[f'x_{x_stat}'].append(
                    get_stat_method(x_stat)(x[in_this_bin], _weights))
        for y_stat in y_statistic:
            if N_in_this_bin <= min_data:
                statistic[f'y_{y_stat}'].append(np.nan)
            else:
                _weights = None if weights is None else weights[in_this_bin]
                statistic[f'y_{y_stat}'].append(
                    get_stat_method(y_stat)(y[in_this_bin], _weights))

    center = 0.5 * (edges[1:] + edges[:-1])

    # to np.ndarray
    for k in statistic:
        statistic[k] = np.asarray(statistic[k])

    return center, edges, bin_index, statistic


def get_stat_method(stat_name: str) -> Callable[..., np.ndarray | np.floating]:
    """Map a statistic name to the corresponding weighted-statistic callable; 'q:<x>' maps to the weighted quantile at x."""
    mapper: dict[str, Callable[..., Any]] = {
        'mean': w.mean,
        'median': w.median,
        'std': partial(w.std, ddof=1),
        'std_mean': partial(w.std_mean, ddof=1),
        'std_median': partial(w.std_median, bandwidth='silverman'),
        'std_std': partial(w.std_std, ddof=1),
    }
    if stat_name.startswith('q:'):
        return partial(w.quantile, q=float(stat_name[2:]))
    return mapper[stat_name]


def get_epdf(x: np.ndarray,
             bins: int | np.ndarray | str = 10,
             range: tuple[float, float] | None = None,
             weights: np.ndarray | None = None,
             density: bool = False,
             interval: str = "frequentist-confidence",
             sigma: float = 1,
             background: float = 0,
             confidence_level: float | None = None,
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate the empirical probability density function (EPDF) of a dataset.

    Parameters
    ----------
    x : array_like
        Input array of data points.
    bins : int or sequence of scalars or str, optional
        If an int, it defines the number of equal-width bins in the range.
        If a sequence, it defines the bin edges, including the rightmost edge.
        Default is 10.
    range : (float, float), optional
        The lower and upper range of the bins. If not provided, range is simply
        (x.min(), x.max()). Values outside the range are ignored.
    weights : array_like, optional
        An array of weights, of the same shape as `x`. Each value in `x` only contributes its associated weight towards the bin count
        (instead of 1).
    density : bool, optional
        If False, the result contains the number of samples in each bin. If True, the result is the value of the probability
        density function at the bin, normalized such that the integral over the range is 1.
        Default is False.
    interval : str, optional
        The type of interval to calculate. 
        Used by astropy.stats.poisson_conf_interval
        Default is 'frequentist-confidence'.
    sigma : float, optional
        Used by astropy.stats.poisson_conf_interval to calculate the interval.
        Default is 1.
    background : float, optional
        Used by astropy.stats.poisson_conf_interval to calculate the interval.
        Default is 0.
    confidence_level : float, optional
        Used by astropy.stats.poisson_conf_interval to calculate the interval.
        Default is None.

    Returns
    -------
    centers : ndarray
        The bin centers.
    N : ndarray
        The values of the histogram.
    lower : ndarray
        The lower bounds of the interval.
    upper : ndarray
        The upper bounds of the interval.
    edges : ndarray
        The bin edges.
    d_bin : float
        The width of each bin.

    Notes
    -----
    The function uses NumPy's `np.histogram` to compute the histogram and `astropy.stats.poisson_conf_interval` to calculate the confidence
    interval for the Poisson distribution. 

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.normal(0, 1, 1000)
    >>> centers, N, lower, upper, edges, d_bin = get_epdf(x, bins=20, density=True)
    """

    N, edges = np.histogram(x,
                            bins=bins,
                            range=range,
                            weights=weights,
                            density=False)
    lower, upper = poisson_conf_interval(N,
                                         interval=interval,
                                         sigma=sigma,
                                         background=background,
                                         confidence_level=confidence_level)
    centers = (edges[:-1] + edges[1:]) / 2

    d_bin = edges[1:] - edges[:-1]

    if density:
        scaler = np.sum(N) * d_bin
        N = N / scaler
        lower = lower / scaler
        upper = upper / scaler

    return centers, N, lower, upper, edges, d_bin


def get_epdf_func(x: np.ndarray,
                  bins: int | np.ndarray | str = 10,
                  range: tuple[float, float] | None = None,
                  weights: np.ndarray | None = None,
                  return_data: bool = False,
                  ) -> interpolate.interp1d | tuple[interpolate.interp1d, np.ndarray, np.ndarray]:
    """
    Return a nearest-neighbour interpolator of the empirical PDF of x.

    The (optionally weighted, density-normalized) histogram is extended with
    zero-density points one bin spacing beyond each end, then interpolated
    with kind='nearest' and fill_value='extrapolate', so the estimated PDF
    decays to zero outside the data range.

    Parameters
    ----------
    x, bins, range, weights :
        As in np.histogram.
    return_data : bool, optional
        If True, also return the extended bin centers and PDF values used
        for the interpolation. Default is False.

    Returns
    -------
    f : callable
        The interp1d estimator of the PDF (or (f, bin_centers_ext, pdf_ext)
        when return_data is True).
    """
    pdf, bin_edges = np.histogram(x,
                                  bins=bins,
                                  range=range,
                                  weights=weights,
                                  density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_centers_ext = np.concatenate(
        [[bin_centers[0] - (bin_centers[1] - bin_centers[0])], bin_centers,
         [bin_centers[-1] + (bin_centers[-1] - bin_centers[-2])]])
    pdf_ext = np.concatenate([[0], pdf, [0]])
    f = interpolate.interp1d(bin_centers_ext,
                             pdf_ext,
                             fill_value='extrapolate',
                             kind='nearest')
    if return_data:
        return f, bin_centers_ext, pdf_ext
    return f
