"""Binning utilities: robust binned statistics, 2D map binning, per-bin statistics, empirical PDF and 2-D density estimation with contour levels."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
import logging
from typing import Any, cast

from astropy.stats import poisson_conf_interval
import numpy as np
from scipy import interpolate
from scipy.ndimage import gaussian_filter
from scipy.stats import binned_statistic, binned_statistic_2d, gaussian_kde

from asa import weighted_statistic as w
from asa.utils import auto_set_range, deduplicate, flag_bad

_range = range

logger = logging.getLogger(__name__)


def binned_statistic_robust(
    x: np.ndarray,
    values: np.ndarray,
    *,
    statistic: str | Callable[[np.ndarray], float] = "mean",
    bins: int | np.ndarray | str = 10,
    range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    scipy.stats.binned_statistic with non-finite samples (NaN/inf in x or
    values) excluded; binnumber is -1 for the excluded samples.

    Deal with the nan and inf:
        statistic_res: ignore
        bin_edges: ignore
        binnumber: -1
    """
    is_bad = flag_bad(x) | flag_bad(values)
    _x = x[~is_bad]
    _values = values[~is_bad]

    _bins = np.histogram_bin_edges(_x, bins=bins, range=range)

    statistic_res, bin_edges, _binnumber = binned_statistic(
        _x, _values, statistic=statistic, bins=_bins, range=range
    )

    binnumber = np.full(len(x), -1)
    binnumber[~is_bad] = _binnumber

    return statistic_res, bin_edges, binnumber


def binned_statistic_2d_robust(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    statistic: str | Callable[[np.ndarray], float] = "mean",
    bins: int | np.ndarray | str = 10,
    range: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    scipy.stats.binned_statistic_2d with non-finite samples (NaN/inf in x, y
    or values) excluded; binnumber has shape (2, N) with -1 for the excluded
    samples.

    Note that expand_binnumbers is always True
    """

    is_bad = flag_bad(x) | flag_bad(y) | flag_bad(values)
    _x = x[~is_bad]
    _y = y[~is_bad]
    _values = values[~is_bad]

    statistic_res, x_edge, y_edge, _binnumber = binned_statistic_2d(
        _x, _y, _values, statistic=statistic, bins=bins, range=range, expand_binnumbers=True
    )

    binnumber_x = np.full(len(x), -1)
    binnumber_y = np.full(len(y), -1)
    binnumber_x[~is_bad] = _binnumber[0]
    binnumber_y[~is_bad] = _binnumber[1]
    binnumber = np.stack([binnumber_x, binnumber_y], axis=0)

    return statistic_res, x_edge, y_edge, binnumber


def bin_2d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    bins: int | np.ndarray | str = 10,
    range: tuple[float, float, float, float] | None = None,
    min_data: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bin z against (x, y) and return the per-bin mean as a 2D map.

    Non-finite samples (NaN/inf in x, y or z) are excluded, like in bin_1d.

    Parameters
    ----------
    x, y, z : array_like
        Sample coordinates and values.
    bins, range : optional
        Forwarded to scipy.stats.binned_statistic_2d.
    min_data : int, optional
        Bins with at most this many samples are set to NaN (empty bins
        always are). Default is 1, the same as bin_1d.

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
    Z, x_edges, y_edges, _ = binned_statistic_2d_robust(
        x, y, z, statistic="mean", bins=bins, range=range
    )
    N, x_edges, y_edges, _ = binned_statistic_2d_robust(
        x, y, z, statistic="count", bins=bins, range=range
    )
    Z[min_data >= N] = np.nan
    Z = Z.T
    x_center, y_center = 0.5 * (x_edges[1:] + x_edges[:-1]), 0.5 * (y_edges[1:] + y_edges[:-1])
    X, Y = np.meshgrid(x_center, y_center)
    return X, Y, Z, x_edges, y_edges


def density_2d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bins: int | np.ndarray | Sequence = 20,
    range: str | list | None = "auto",
    auto_p: list | None = None,
    weights: np.ndarray | None = None,
    kde_smooth: bool = False,
    smooth: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the 2-D density of the (x, y) samples on a bin grid.

    Non-finite samples (NaN/inf in x, y or the weights) are excluded. The
    density is the (weighted) count per bin; with `kde_smooth` it is a
    gaussian_kde estimate evaluated at the bin centers instead; `smooth`
    applies a Gaussian filter to either.

    Parameters
    ----------
    x, y : array_like
        Sample coordinates.
    bins : int or array_like, optional
        Passed to numpy.histogram2d: an int for equal-sized bins in both
        dimensions, or a `[nx, ny]` sequence of per-axis bin counts or
        edges; with `kde_smooth` it only defines the evaluation grid.
        Default is 20.
    range : str or list, optional
        `[[x_min, x_max], [y_min, y_max]]`; 'auto' (default) takes the
        percentile range given by `auto_p`, None the plain extrema.
    auto_p : list, optional
        The percentiles behind an 'auto' range, as in
        asa.utils.auto_set_range (default (1, 99)).
    weights : array_like, optional
        The weight of each sample; all equal when None.
    kde_smooth : bool, optional
        Evaluate a gaussian_kde density at the bin centers instead of
        histogramming. Default is False.
    smooth : float, optional
        Standard deviation, in bins, of the Gaussian filter applied to the
        density; None (default) for no smoothing.

    Returns
    -------
    H : ndarray
        The density of shape (nx, ny): H[i, j] is the bin between
        x_edges[i] and x_edges[i + 1] and between y_edges[j] and
        y_edges[j + 1].
    x_edges, y_edges : ndarray
        The bin edges.

    Raises
    ------
    ValueError
        If `kde_smooth` and `smooth` are combined, or the weights do not
        match the samples.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if weights is not None:
        weights = np.asarray(weights)
        if len(x) != len(weights):
            raise ValueError("Dimension mismatch: len(weights) != len(x)")

    if kde_smooth and smooth is not None:
        raise ValueError("kde_smooth and smooth cannot be set at the same time")

    good = ~(flag_bad(x) | flag_bad(y))
    if weights is not None:
        good &= ~flag_bad(weights)
    x = x[good].flatten()
    y = y[good].flatten()
    if weights is not None:
        weights = weights[good].flatten()

    range_each = cast(list, auto_set_range(x, y, _range=range, auto_p=auto_p))
    H, x_edges, y_edges = np.histogram2d(
        x, y, bins=cast(Any, bins), range=list(map(np.sort, range_each)), weights=weights
    )

    if kde_smooth:
        x_cen = 0.5 * (x_edges[1:] + x_edges[:-1])
        y_cen = 0.5 * (y_edges[1:] + y_edges[:-1])
        XX, YY = np.meshgrid(x_cen, y_cen, indexing="xy")
        kernel = gaussian_kde(np.vstack([x, y]), weights=weights)
        H = kernel(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape).T

    if smooth is not None:
        H = gaussian_filter(H, smooth)

    return H, x_edges, y_edges


def contour_mass_fractions(levels: int | np.ndarray | Sequence[float]) -> np.ndarray:
    """The mass fractions enclosed by contour levels.

    An int `n` gives `1 - exp(-0.5 sigma**2)` for
    `sigma = linspace(0.5, 2.5, n)` (Gaussian sigma contours); a sequence
    is taken as the fractions themselves.
    """
    if isinstance(levels, int):
        return 1.0 - np.exp(-0.5 * np.linspace(0.5, 2.5, levels) ** 2)
    return np.asarray(levels, dtype=float)


def contour_levels(H: np.ndarray, *, levels: int | np.ndarray | Sequence[float] = 5) -> np.ndarray:
    """Density values whose contours enclose the given mass fractions of H.

    Each threshold is the density-weighted quantile of H at
    `1 - fraction` (asa.weighted_statistic.quantile with the density as
    weights), so the contour at that value encloses about that fraction of
    the total mass. The thresholds are sorted and made strictly increasing:
    equal thresholds (too few distinct density values) are spread by
    asa.utils.deduplicate and logged.

    Parameters
    ----------
    H : array_like
        The density field (non-negative).
    levels : int or sequence of float, optional
        An int: the number of Gaussian sigma contours (see
        contour_mass_fractions); a sequence: the enclosed mass fractions in
        (0, 1). Default is 5.

    Returns
    -------
    ndarray
        The sorted, strictly increasing density thresholds.

    Raises
    ------
    ValueError
        If H carries no mass (all zero or non-finite).
    """
    H = np.asarray(H, dtype=float)
    density_weights = np.maximum(H.ravel(), 0.0)
    if not np.isfinite(H).all() or density_weights.sum() <= 0:
        raise ValueError("H has no mass: the contour levels are undefined")
    fractions = contour_mass_fractions(levels)
    values = np.sort(w.quantile(H.ravel(), w=density_weights, q=1 - fractions))
    if np.any(np.diff(values) == 0):
        logger.warning("Too few points to create valid contours")
    return deduplicate(values, max_dx=H.max() - H.min())


def _as_statistic_list(statistic: str | list[str] | None, default: list[str]) -> list[str]:
    """Normalize a statistic argument to a list (a bare string is wrapped,
    None becomes default)."""
    if statistic is None:
        return default
    return [statistic] if isinstance(statistic, str) else statistic


def _quantile_bins(x: np.ndarray, bins: int | np.ndarray | str) -> int | np.ndarray:
    """Quantile (equal-population) bin edges for x from the `bins` spec (an
    int number of bins, or the quantiles themselves; a numpy bin-name string
    is not a quantile spec); when the quantiles are not unique (too many
    bins for the data), fall back to that many equal-width bins with a
    printed warning."""
    if isinstance(bins, str):
        raise TypeError("bins must be an int or an array of quantiles when quantile is True")
    quantiles = np.linspace(0, 1, bins + 1) if isinstance(bins, int) else bins
    edges = np.quantile(x, np.asarray(quantiles))
    if np.diff(edges).min() == 0:
        n_bins = int(np.size(edges)) - 1
        print(
            f"Warning: quantile bins have non-unique values,\n usually due to too many bins compared to the data size.\n Back to bins = {n_bins}. "
        )
        return n_bins
    return edges


def _bin_statistics(
    values: np.ndarray,
    weights: np.ndarray | None,
    bin_index: np.ndarray,
    n_edges: int,
    *,
    statistics: list[str],
    prefix: str,
    min_data: int,
) -> dict[str, np.ndarray]:
    """Per-bin statistics of values (one list per requested statistic, keyed
    '{prefix}_{name}'); bins with at most min_data samples get NaN."""
    out: dict[str, list[Any]] = {f"{prefix}_{name}": [] for name in statistics}
    for i in _range(1, n_edges):
        in_this_bin = bin_index == i
        if in_this_bin.sum() <= min_data:
            for name in statistics:
                out[f"{prefix}_{name}"].append(np.nan)
            continue
        _weights = None if weights is None else weights[in_this_bin]
        for name in statistics:
            out[f"{prefix}_{name}"].append(get_stat_method(name)(values[in_this_bin], w=_weights))
    return {key: np.asarray(value) for key, value in out.items()}


def bin_1d(
    x: np.ndarray,
    y: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    x_statistic: str | list[str] | None = None,
    y_statistic: str | list[str] | None = None,
    bins: int | np.ndarray | str = 10,
    quantile: bool = False,
    range: tuple[float, float] | None = None,
    min_data: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Bin y (and optionally x) statistics per bin of x.

    Parameters
    ----------
    x, y : array_like
        The binning variable and the values summarized per bin.
    weights : array_like, optional
        Sample weights forwarded to the per-bin statistics.
    x_statistic, y_statistic : str or list of str or None, optional
        Statistics of x and of y per bin: 'mean', 'median', 'std',
        'std_mean', 'std_median', 'std_std' or 'q:<p>' (the quantile at
        p). x_statistic defaults to [] and y_statistic to ['mean'].
    bins : int or array_like, optional
        The number of bins. Default is 10.
    quantile : bool, optional
        If True, x is binned in quantiles (equal-population bins) instead
        of equal-width bins. Default is False.
    range : tuple of float, optional
        Range of the bins, as in np.histogram.
    min_data : int, optional
        Bins with at most this many samples get NaN statistics. Default
        is 1.

    Returns
    -------
    center : ndarray
        The bin centers.
    edges : ndarray
        The bin edges.
    bin_index : ndarray
        The bin number of every sample (-1 for a non-finite sample).
    statistic : dict
        One ndarray per requested statistic, keyed 'x_<name>' /
        'y_<name>'.
    """

    x_statistic = _as_statistic_list(x_statistic, [])
    y_statistic = _as_statistic_list(y_statistic, ["mean"])

    if quantile:
        bins = _quantile_bins(x, bins)

    _, edges, bin_index = binned_statistic_robust(x, y, statistic="count", bins=bins, range=range)

    statistic = _bin_statistics(
        x, weights, bin_index, len(edges), statistics=x_statistic, prefix="x", min_data=min_data
    )
    statistic.update(
        _bin_statistics(
            y, weights, bin_index, len(edges), statistics=y_statistic, prefix="y", min_data=min_data
        )
    )

    center = 0.5 * (edges[1:] + edges[:-1])

    return center, edges, bin_index, statistic


def get_stat_method(stat_name: str) -> Callable[..., np.ndarray | np.floating]:
    """Map a statistic name to the corresponding weighted-statistic callable; 'q:<x>' maps to the weighted quantile at x."""
    mapper: dict[str, Callable[..., Any]] = {
        "mean": w.mean,
        "median": w.median,
        "std": partial(w.std, ddof=1),
        "std_mean": partial(w.std_mean, ddof=1),
        "std_median": partial(w.std_median, bandwidth="silverman"),
        "std_std": partial(w.std_std, ddof=1),
    }
    if stat_name.startswith("q:"):
        return partial(w.quantile, q=float(stat_name[2:]))
    return mapper[stat_name]


def get_epdf(
    x: np.ndarray,
    *,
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

    N, edges = np.histogram(x, bins=bins, range=range, weights=weights, density=False)
    lower, upper = poisson_conf_interval(
        N, interval=interval, sigma=sigma, background=background, confidence_level=confidence_level
    )
    centers = (edges[:-1] + edges[1:]) / 2

    d_bin = edges[1:] - edges[:-1]

    if density:
        scaler = np.sum(N) * d_bin
        N = N / scaler
        lower = lower / scaler
        upper = upper / scaler

    return centers, N, lower, upper, edges, d_bin


def get_epdf_func(
    x: np.ndarray,
    *,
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
    pdf, bin_edges = np.histogram(x, bins=bins, range=range, weights=weights, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_centers_ext = np.concatenate(
        [
            [bin_centers[0] - (bin_centers[1] - bin_centers[0])],
            bin_centers,
            [bin_centers[-1] + (bin_centers[-1] - bin_centers[-2])],
        ]
    )
    pdf_ext = np.concatenate([[0], pdf, [0]])
    f = interpolate.interp1d(bin_centers_ext, pdf_ext, fill_value="extrapolate", kind="nearest")
    if return_data:
        return f, bin_centers_ext, pdf_ext
    return f
