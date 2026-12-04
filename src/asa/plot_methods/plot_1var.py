"""Plotting functions for single-variable (1-D) data, currently histograms."""

from __future__ import annotations

from typing import Any

from matplotlib import cm as _cm, colors as _mcolors
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from asa.binning_methods import bin_1d, get_epdf
from asa.plot_methods.plot_utils import resolve_cmap
from asa.utils import prepare_data


def plot_hist(
    x: np.ndarray,
    *,
    bins: int | np.ndarray = 10,
    range: tuple[float, float] | None = None,
    weights: np.ndarray | None = None,
    ax: matplotlib.axes.Axes | None = None,
    density: bool = False,
    interval: str = "frequentist-confidence",
    sigma: float = 1,
    background: float = 0,
    confidence_level: float | None = None,
    return_data: bool = False,
    hide_zero_errorbar: bool = False,
    z: np.ndarray | None = None,
    z_statistic: str = "mean",
    cmap: str | _mcolors.Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    color: Any = None,
    facecolor: Any = None,
    edgecolor: Any = None,
    ecolor: Any = None,
    **kwargs,
) -> tuple[Any, ...]:
    """Plot the histogram of x with optional color-coding by a z variable.

    The bin edges are computed once with `np.histogram_bin_edges`, so the bin
    counts and the per-bin statistic of `z` share the same bins. The error bars
    span the interval that `get_epdf` derives from the bin counts.

    Parameters
    ----------
    x : array_like
        Input data for the histogram; non-finite samples are removed.
    bins : int or array_like, optional
        Number of bins or bin edges. Default is 10.
    range : tuple of float, optional
        Lower and upper range of the bins. Default is None, i.e. the full data
        range.
    weights : array_like, optional
        Weights for each data point, used for the bin counts and for the
        per-bin statistic of `z`. Default is None.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; uses the current axes if None.
    density : bool, optional
        If True, normalize the histogram: the counts, the error bars and the
        returned `lower` and `upper` are scaled so that the histogram
        integrates to 1 over the bins. Default is False.
    interval : str, optional
        Confidence interval type, passed to `astropy.stats.poisson_conf_interval`
        through `get_epdf`. Default is "frequentist-confidence".
    sigma : float, optional
        Sigma level for error bars. Default is 1.
    background : float, optional
        Background for the Poisson confidence interval. Default is 0.
    confidence_level : float, optional
        Confidence level for the interval. Default is None.
    return_data : bool, optional
        If True, return the data dict as a third element (see Returns).
        Default is False.
    hide_zero_errorbar : bool, optional
        If True, error bars of length zero are replaced by NaN and therefore
        not drawn. Default is False.
    z : array_like, optional
        Variable for color-coding the bars via `cmap`, through its per-bin
        statistic `z_statistic`. Default is None (no color-coding).
    z_statistic : str, optional
        Statistic to compute for z in each bin: 'mean', 'median', 'std',
        'std_mean', 'std_median', 'std_std' or 'q:<p>' (the quantile at p).
        Default is 'mean'.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for the z-based coloring. Default is None, which uses the
        rcParams default colormap (`image.cmap`).
    vmin : float, optional
        Minimum value for the colormap normalization. Default is None, i.e.
        the minimum of the per-bin statistic of `z`.
    vmax : float, optional
        Maximum value for the colormap normalization. Default is None, i.e.
        the maximum of the per-bin statistic of `z`.
    color : color or None, optional
        Bar color, passed as `color` to `ax.bar` (any matplotlib color
        specification, or an array-like with one color per bar). If None and
        `z` is given, the cmap-mapped colors are used. Default is None.
    facecolor : color or None, optional
        Bar face color; when given, it replaces `color`. If None, `color` is
        used, hence the cmap-mapped colors when `color` is None as well and
        `z` is given. Default is None.
    edgecolor : color or None, optional
        Bar edge color, passed as `edgecolor` to `ax.bar`. Default is None
        (left to matplotlib).
    ecolor : color or None, optional
        Error bar color, passed as `ecolor` to `ax.bar`. Default is None (left
        to matplotlib).
    **kwargs : dict
        Additional keyword arguments passed to `ax.bar`.

    Returns
    -------
    matplotlib.axes.Axes
        The axes holding the histogram.
    matplotlib.cm.ScalarMappable or None
        The mappable the bar colors were drawn from, meant for a colorbar;
        None when `z` is not given.
    dict
        Present only when `return_data` is True, with the keys `N` (the bin
        counts, or the densities when `density` is True), `edges` (the bin
        edges), `centers` (the bin centers), `lower` and `upper` (the bounds of
        the interval).

    Raises
    ------
    ValueError
        If `x` is empty after removing non-finite values.
    """
    if ax is None:
        ax = plt.gca()

    x = prepare_data(x, arg_names=["x"])

    # bin_1d -> binned_statistic_robust -> np.histogram_bin_edges
    # get_epdf -> np.histogram -> np.histogram_bin_edges
    _bins = np.histogram_bin_edges(x, bins=bins, range=range)

    centers, N, lower, upper, edges, d_bin = get_epdf(
        x,
        bins=_bins,
        range=range,
        weights=weights,
        density=density,
        interval=interval,
        sigma=sigma,
        background=background,
        confidence_level=confidence_level,
    )

    yerr_low = N - lower
    yerr_up = upper - N

    if hide_zero_errorbar:
        yerr_low[yerr_low == 0] = np.nan
        yerr_up[yerr_up == 0] = np.nan

    # Handle color mapping from z values
    sm = None
    mapped_colors = None

    if z is not None:
        # Compute per-bin statistic of z
        _, _, _, statistic = bin_1d(
            x,
            z,
            weights=weights,
            x_statistic=None,
            y_statistic=z_statistic,
            bins=_bins,
            quantile=False,
            range=range,
            min_data=0,
        )
        z_val = statistic[f"y_{z_statistic}"]

        # Determine vmin/vmax if not provided
        _vmin = vmin if vmin is not None else np.nanmin(z_val)
        _vmax = vmax if vmax is not None else np.nanmax(z_val)

        # Create normalization and colormap
        norm = _mcolors.Normalize(vmin=_vmin, vmax=_vmax)
        _cmap = resolve_cmap(cmap)

        # Map z values to colors
        mapped_colors = _cmap(norm(z_val))

        # Create ScalarMappable for colorbar
        sm = _cm.ScalarMappable(cmap=_cmap, norm=norm)

    # Determine final colors: user-provided > cmap-mapped
    final_color = color if (color is not None) else mapped_colors
    final_facecolor = facecolor if (facecolor is not None) else final_color
    final_edgecolor = edgecolor
    final_ecolor = ecolor

    # only color supports array-like
    # do not facecolor=final_facecolor
    ax.bar(
        centers,
        N,
        width=d_bin,
        yerr=[yerr_low, yerr_up],
        color=final_facecolor,
        edgecolor=final_edgecolor,
        ecolor=final_ecolor,
        **kwargs,
    )

    return_lst: list[Any] = [ax, sm]

    if return_data:
        return_lst.append(
            {"N": N, "edges": edges, "centers": centers, "lower": lower, "upper": upper}
        )

    return tuple(return_lst)
