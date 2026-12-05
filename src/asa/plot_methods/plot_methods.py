"""Plotting functions: binned trends, scatter plots, corner plots, contours, heatmaps, error bars, volcano plots, and confusion matrices."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
import logging
from typing import Any, NamedTuple, cast

import matplotlib.axes
import matplotlib.cm
import matplotlib.collections
import matplotlib.colors
from matplotlib.colors import LinearSegmentedColormap, to_rgba
import matplotlib.container
import matplotlib.contour
import matplotlib.figure
import matplotlib.pyplot as plt
import matplotlib.scale
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde
from sklearn.metrics import confusion_matrix
from sklearn.utils.multiclass import unique_labels
from statsmodels.stats.weightstats import DescrStatsW

from asa.binning_methods import bin_1d, bin_2d, contour_levels, contour_mass_fractions, density_2d
from asa.correlation_methods import get_correlation_coefficients
from asa.loess2d import loess_2d_map
from asa.plot_methods.plot_utils import (
    ColorCycler,
    Jitter,
    get_subplots,
    jitter_data,
    resolve_cmap,
)
from asa.utils import auto_set_range, flag_bad, prepare_data, set_default_kwargs, set_range_default
from asa.weighted_statistic import quantile

TREND_QUANTILE_ALIASES = ["q", "quantile", "percentile"]
TREND_STD_ALIASES = ["s", "sigma", "std"]
TREND_IQR_ALIASES = ["iqr", "interquartile"]
TREND_STD_MEAN_ALIASES = ["std_mean"]
TREND_STD_MEDIAN_ALIASES = ["std_median"]
# gap between two corner-plot panels, as a fraction of the panel width
_CORNER_GAP = 0.05

logger = logging.getLogger(__name__)

# canonical interval method -> (accepted aliases, default args)
_TREND_INTERVAL_METHODS: dict[str, tuple[list[str], Any]] = {
    "quantile": (TREND_QUANTILE_ALIASES, (0.16, 0.84)),
    "std": (TREND_STD_ALIASES, 1),
    "iqr": (TREND_IQR_ALIASES, (0.25, 0.75, 1.5)),
    "std_mean": (TREND_STD_MEAN_ALIASES, 1),
    "std_median": (TREND_STD_MEDIAN_ALIASES, 1),
}
_TREND_INTERVAL_BY_ALIAS = {
    alias: (name, default)
    for name, (aliases, default) in _TREND_INTERVAL_METHODS.items()
    for alias in aliases
}


class _TrendBins(NamedTuple):
    """The binned data of one plot_trend call."""

    x_edges: np.ndarray
    x_bin: np.ndarray
    y_bin: np.ndarray | None
    statistic: dict[str, np.ndarray]
    color: Any


def _trend_x_statistic(x_method: str) -> list[str] | None:
    """Return the bin_1d x-statistic keys for x_method.

    Parameters
    ----------
    x_method : str
        'center', 'mean' or 'median'.

    Returns
    -------
    list of str or None
        None for 'center' bins (the bin centers), ['mean'] or ['median'] for
        the per-bin statistic.

    Raises
    ------
    ValueError
        If x_method is none of the three.
    """
    x_statistic = {"center": None, "median": ["median"], "mean": ["mean"]}.get(x_method)
    if x_statistic is None and x_method != "center":
        raise ValueError(f"x_method {x_method} is not supported")
    return x_statistic


def _trend_y_statistic(
    y_method: str | None, yerr_method: str | None, fbetween_method: str | None
) -> list[str]:
    """Return the bin_1d y-statistic keys for y_method.

    None when y_method is None (no trend line), which is incompatible with
    a std-based yerr_method or fbetween_method: their half-widths are
    measured from the missing trend.

    Parameters
    ----------
    y_method : str or None
        'mean' or 'median'; None draws no trend line.
    yerr_method : str or None
        The y error bar method; a std-based one needs the trend line.
    fbetween_method : str or None
        The band method; a std-based one needs the trend line.

    Returns
    -------
    list of str
        ['mean'] or ['median'], or [] when y_method is None.

    Raises
    ------
    ValueError
        If y_method is unsupported, or None while yerr_method or
        fbetween_method is std based.
    """
    if y_method is None:
        if yerr_method in TREND_STD_ALIASES:
            raise ValueError("yerr_method is set as sigma, but y_method is None")
        if fbetween_method in (
            TREND_STD_ALIASES + TREND_STD_MEAN_ALIASES + TREND_STD_MEDIAN_ALIASES
        ):
            raise ValueError(
                f"fbetween_method {fbetween_method} is std based, but y_method is None"
            )
        return []
    y_statistic = {"median": ["median"], "mean": ["mean"]}.get(y_method)
    if y_statistic is None:
        raise ValueError(f"y_method {y_method} is not supported")
    return y_statistic


trend_color_cycle = ColorCycler()


def plot_trend(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bins: int | np.ndarray = 20,
    quantile: bool = False,
    x_method: str = "center",
    y_method: str | None = "median",
    yerr_method: str | None = "quantile",
    yerr_args: Any = None,
    is_x_interval: bool = False,
    fbetween_method: str | None = None,
    fbetween_args: Any = None,
    fbetween_bad_policy: str = "omit",
    ax: matplotlib.axes.Axes | None = None,
    range: Any = None,
    auto_p: list | None = None,
    weights: np.ndarray | None = None,
    N_min: int = 1,
    color: Any = None,
    errorbar_kwargs: dict[str, Any] | None = None,
    fbetween_kwargs: dict[str, Any] | None = None,
    plot_kwargs: dict[str, Any] | None = None,
) -> None:
    """Plot the trend line between two variables with options for error bars and shadowed intervals.

    Parameters
    ----------
    x : array_like, shape (nsamples,)
        The independent variable samples.

    y : array_like, shape (nsamples,)
        The dependent variable samples.

    bins : int, optional
        The number of bins to use for the histogram. Default is 20.

    quantile : bool, optional
        If True, bin x in quantiles (equal-population bins) instead of
        equal-width bins. Default is False.

    x_method : str, optional
        Method to calculate statistics for x bins. Options are:
        'center' (default), 'mean', 'median'.

    y_method : str or None, optional
        Method to calculate statistics for y values. Options are:
        'mean', 'median'. Default is 'median'.

    yerr_method : str or None, optional
        Method for calculating the y error values. Default is 'quantile'.

    yerr_args : tuple or None, optional
        Arguments for the yerr_method. Default is None.

    is_x_interval : bool, optional
        If True, plot the interval between x values. Default is False.

    fbetween_method : str or None, optional
        Method to calculate filled area between values. Default is None.

    fbetween_args : tuple or None, optional
        Arguments for fbetween_method. Default is None.

    fbetween_bad_policy : str, optional
        Policy for handling bad values in fbetween_method. Default is 'omit'.
        'omit' will omit the bad values (default behavior for `fill_between` in matplotlib).
        'skip' will skip the bad values.
        'zero' will set the bad values to zero
        will be ignored if is_x_interval is True.

    ax : matplotlib.axes.Axes, optional
        The axes on which to plot. If None, uses the current axes.

    range : array_like, shape (2,), optional
        The range of x values to include in the plot. Default is None.

    auto_p : float or None, optional
        The quantile for the automatic range. Default is None.

    weights : array_like, shape (nsamples,), optional
        Sample weights. Default is None.

    N_min : int, optional
        Bins with at most this many samples are left empty. Default is 1,
        so single-sample bins are not drawn.

    color : str or None, optional
        The color for the trend line. If None, uses the next color from the cycle.

    errorbar_kwargs : dict, optional
        Additional keyword arguments for the error bar plotting.

    fbetween_kwargs : dict, optional
        Additional keyword arguments for the fill between plotting.

    plot_kwargs : dict, optional
        Additional keyword arguments for the line plotting.

    Returns
    -------
    None
        The function will display the plot but does not return any values.

    Notes
    -----
    - The function accepts various methods for statistical calculation which allows flexibility in visualization.
    - Ensure that the lengths of x, y, and weights are consistent.
    - Custom plotting parameters can be passed through the respective kwargs.
    """
    if ax is None:
        ax = plt.gca()

    plot_kwargs = set_default_kwargs(plot_kwargs)

    x, y, weights = prepare_data(x, y, weights, arg_names=["x", "y", "weights"])

    if weights is None:
        weights = np.ones_like(x)

    if color is None:
        color = trend_color_cycle.next(ax=ax)

    x_statistic = _trend_x_statistic(x_method)
    y_statistic_keys = _trend_y_statistic(y_method, yerr_method, fbetween_method)
    y_statistic_err, yerr_args = _trend_get_y_statistic(yerr_method, yerr_args)
    y_statistic_fbetween, fbetween_args = _trend_get_y_statistic(fbetween_method, fbetween_args)

    y_statistic: list[str] | None = y_statistic_keys + y_statistic_err + y_statistic_fbetween
    y_statistic = list(set(y_statistic)) if y_statistic else None

    range = auto_set_range(x, _range=range, auto_p=auto_p)

    x_center, x_edges, _, statistic = bin_1d(
        x,
        y,
        weights=weights,
        x_statistic=x_statistic,
        y_statistic=y_statistic,
        bins=bins,
        quantile=quantile,
        range=range,
        min_data=N_min,
    )

    x_bin = x_center if x_method == "center" else statistic[f"x_{x_method}"]
    y_bin = None if y_method is None else statistic[f"y_{y_method}"]
    bins_ = _TrendBins(x_edges, x_bin, y_bin, statistic, color)

    if is_x_interval:
        return _trend_interval(
            ax,
            bins_,
            plot_kwargs=plot_kwargs,
            yerr_method=yerr_method,
            yerr_args=yerr_args,
            errorbar_kwargs=errorbar_kwargs,
            fbetween_method=fbetween_method,
            fbetween_args=fbetween_args,
            fbetween_kwargs=fbetween_kwargs,
        )

    _trend_line(
        ax,
        bins_,
        plot_kwargs=plot_kwargs,
        yerr_method=yerr_method,
        yerr_args=yerr_args,
        errorbar_kwargs=errorbar_kwargs,
    )
    _trend_band(
        ax,
        bins_,
        fbetween_method=fbetween_method,
        fbetween_args=fbetween_args,
        fbetween_kwargs=fbetween_kwargs,
        fbetween_bad_policy=fbetween_bad_policy,
    )
    return None


def _trend_line(
    ax: matplotlib.axes.Axes,
    bins: _TrendBins,
    *,
    plot_kwargs: dict[str, Any] | None,
    yerr_method: str | None,
    yerr_args: Any,
    errorbar_kwargs: dict[str, Any] | None,
) -> None:
    """Draw the per-bin trend line and its y error bars.

    The line is drawn when y_bin exists; without it the error bars hang on
    the midpoints of the interval.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    bins : _TrendBins
        The binned data of the trend.
    plot_kwargs : dict or None
        Keyword arguments of the line; `color` defaults to the bin color.
    yerr_method : str or None
        The interval method of the error bars; None draws none.
    yerr_args : tuple or None
        The arguments of yerr_method (its default when None).
    errorbar_kwargs : dict or None
        Keyword arguments of `ax.errorbar`; `color` and `linestyle=""`
        default to the bin color and no connecting line.
    """
    if bins.y_bin is not None:
        plot_kwargs = set_default_kwargs(plot_kwargs, color=bins.color)
        _x_bin, _y_bin = prepare_data(bins.x_bin, bins.y_bin, arg_names=["x_bin", "y_bin"])
        ax.plot(_x_bin, _y_bin, **plot_kwargs)

    if yerr_method is not None:
        errorbar_kwargs = set_default_kwargs(errorbar_kwargs, color=bins.color, linestyle="")

        yerr_low, yerr_up = _trend_get_lower_upper(
            bins.y_bin, yerr_method, yerr_args, bins.statistic
        )
        # a fake value when there is no trend line
        _y_bin = (yerr_low + yerr_up) / 2 if bins.y_bin is None else bins.y_bin
        yerr = np.array([_y_bin - yerr_low, yerr_up - _y_bin])

        _x_bin, _y_bin, _yerr = prepare_data(
            bins.x_bin, _y_bin, yerr, arg_names=["x_bin", "_y_bin", "yerr"], to_transpose=[2]
        )
        ax.errorbar(_x_bin, _y_bin, yerr=_yerr, **errorbar_kwargs)


def _trend_band(
    ax: matplotlib.axes.Axes,
    bins: _TrendBins,
    *,
    fbetween_method: str | None,
    fbetween_args: Any,
    fbetween_kwargs: dict[str, Any] | None,
    fbetween_bad_policy: str,
) -> None:
    """Draw the filled band between the fbetween bounds.

    Bins with bad bounds are treated as fbetween_bad_policy says: 'omit'
    hands them to fill_between as they are, 'skip' drops them, 'zero' sets
    them to zero.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    bins : _TrendBins
        The binned data of the trend.
    fbetween_method : str or None
        The interval method of the band; None draws no band.
    fbetween_args : tuple or None
        The arguments of fbetween_method (its default when None).
    fbetween_kwargs : dict or None
        Keyword arguments of `ax.fill_between`; `color` and `alpha=0.2`
        default to the bin color.
    fbetween_bad_policy : str
        'omit', 'skip' or 'zero'.

    Raises
    ------
    ValueError
        If fbetween_bad_policy is none of the three.
    """
    if fbetween_method is None:
        return

    fbetween_kwargs = set_default_kwargs(fbetween_kwargs, color=bins.color, alpha=0.2)
    _fbt_low, _fbt_up = _trend_get_lower_upper(
        bins.y_bin, fbetween_method, fbetween_args, bins.statistic
    )

    if fbetween_bad_policy == "omit":
        _x_bin = bins.x_bin
    elif fbetween_bad_policy == "skip":
        _x_bin, _fbt_low, _fbt_up = prepare_data(
            bins.x_bin, _fbt_low, _fbt_up, arg_names=["x_bin", "_fbt_low", "_fbt_up"]
        )
    elif fbetween_bad_policy == "zero":
        is_bad = flag_bad(_fbt_low) | flag_bad(_fbt_up)
        _fbt_low[is_bad] = 0
        _fbt_up[is_bad] = 0
        _x_bin = bins.x_bin
    else:
        raise ValueError(f"{fbetween_bad_policy} is not supported")

    ax.fill_between(_x_bin, _fbt_low, _fbt_up, **fbetween_kwargs)


def _trend_method_name(method: str) -> str:
    """Return the canonical name of a trend interval method alias.

    Parameters
    ----------
    method : str
        An alias: 'q' / 'quantile' / 'percentile', 's' / 'sigma' / 'std',
        'iqr' / 'interquartile', 'std_mean' or 'std_median'.

    Returns
    -------
    str
        The canonical name: 'quantile', 'std', 'iqr', 'std_mean' or
        'std_median'.

    Raises
    ------
    ValueError
        If the alias is not supported.
    """
    try:
        return _TREND_INTERVAL_BY_ALIAS[method][0]
    except KeyError:
        raise ValueError(f"{method} is not supported") from None


def _trend_get_y_statistic(method: str | None, args: Any) -> tuple[list[str], Any]:
    """Translate a trend interval method and its args into bin_1d y-statistic keys.

    Parameters
    ----------
    method : str or None
        The interval method alias (`_trend_method_name`); None selects no
        statistic.
    args : tuple or None
        The arguments of the method; None selects its default: (0.16, 0.84)
        for the quantile, (0.25, 0.75, 1.5) for the iqr, 1 for the std-based
        methods.

    Returns
    -------
    list of str
        The bin_1d y-statistic keys: ['q:<q_low>', 'q:<q_up>'] for the
        quantile and the iqr, ['<name>'] for the std-based methods, [] for
        None.
    tuple
        The args used, the default filled in.
    """
    if method is None:
        return [], args

    name = _trend_method_name(method)
    args = _TREND_INTERVAL_BY_ALIAS[method][1] if args is None else args
    if name == "quantile":
        q_low, q_up = args
        return [f"q:{q_low}", f"q:{q_up}"], args
    if name == "iqr":
        q_low, q_up, _ = args
        return [f"q:{q_low}", f"q:{q_up}"], args
    return [name], args


def _trend_get_lower_upper(
    y_bin: Any, method: str, args: Any, statistic: dict[str, np.ndarray]
) -> tuple[Any, Any]:
    """Return the per-bin (lower, upper) interval bounds from the binned statistic dict.

    Parameters
    ----------
    y_bin : ndarray or None
        The per-bin trend values (the center of the std-based intervals).
    method : str
        The interval method alias.
    args : tuple or float
        The arguments of the method: (q_low, q_up) for the quantile, (q_low,
        q_up, m) for the iqr, the multiplier for the std-based methods.
    statistic : dict
        The bin_1d statistic dict.

    Returns
    -------
    tuple
        (lower, upper) per bin: the quantiles directly; the iqr as the q_low /
        q_up quantile fences extended by m * IQR; std, std_mean and std_median
        as y_bin -/+ args * std.
    """

    # y_bin is needed for TREND_STD_ALIASES, TREND_STD_MEAN_ALIASES, and TREND_STD_MEDIAN_ALIASES
    name = _trend_method_name(method)
    if name == "quantile":
        q_low, q_up = args
        return statistic[f"y_q:{q_low}"], statistic[f"y_q:{q_up}"]
    if name == "iqr":
        q_low, q_up, m = args
        _low, _up = statistic[f"y_q:{q_low}"], statistic[f"y_q:{q_up}"]
        iqr = _up - _low
        return _low - m * iqr, _up + m * iqr
    # std, std_mean, std_median
    _d = args * statistic[f"y_{name}"]
    return y_bin - _d, y_bin + _d


def _trend_interval(
    ax: matplotlib.axes.Axes,
    bins: _TrendBins,
    *,
    plot_kwargs: dict[str, Any] | None,
    yerr_method: str | None,
    yerr_args: Any,
    errorbar_kwargs: dict[str, Any] | None,
    fbetween_method: str | None,
    fbetween_args: Any,
    fbetween_kwargs: dict[str, Any] | None,
) -> None:
    """Plot a trend as per-bin segments (the `is_x_interval=True` mode of plot_trend).

    A horizontal line per x bin, per-bin x and y error bars, and a per-bin
    filled band between the fbetween bounds; bins with bad values are skipped
    individually.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    bins : _TrendBins
        The binned data of the trend.
    plot_kwargs : dict or None
        Keyword arguments of the segments.
    yerr_method : str or None
        The interval method of the error bars; None draws none.
    yerr_args : tuple or None
        The arguments of yerr_method.
    errorbar_kwargs : dict or None
        Keyword arguments of `ax.errorbar`.
    fbetween_method : str or None
        The interval method of the bands; None draws none.
    fbetween_args : tuple or None
        The arguments of fbetween_method.
    fbetween_kwargs : dict or None
        Keyword arguments of `ax.fill_between`.
    """
    _interval_segments(ax, bins, plot_kwargs)
    if yerr_method is not None:
        _interval_errorbars(ax, bins, yerr_method, yerr_args, errorbar_kwargs)
    if fbetween_method is not None:
        _interval_bands(ax, bins, fbetween_method, fbetween_args, fbetween_kwargs)


def _interval_segments(
    ax: matplotlib.axes.Axes, bins: _TrendBins, plot_kwargs: dict[str, Any] | None
) -> None:
    """Draw one horizontal segment per x bin at the trend value.

    Bins with a bad trend value are skipped; nothing is drawn without trend
    values (y_bin None).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    bins : _TrendBins
        The binned data of the trend.
    plot_kwargs : dict or None
        Keyword arguments of `ax.plot`; `color` defaults to the bin color.
    """
    if bins.y_bin is None:
        return
    plot_kwargs = set_default_kwargs(plot_kwargs, color=bins.color)
    for i, this_y in enumerate(bins.y_bin):
        if not flag_bad(this_y):
            x_min, x_max = bins.x_edges[i : i + 2]
            ax.plot([x_min, x_max], [this_y, this_y], **plot_kwargs)


def _interval_errorbars(
    ax: matplotlib.axes.Axes,
    bins: _TrendBins,
    yerr_method: str,
    yerr_args: Any,
    errorbar_kwargs: dict[str, Any] | None,
) -> None:
    """Draw one error bar per bin, spanning the bin in x and the yerr interval in y.

    Bins with any bad value are skipped; without a trend value nothing is
    drawn and a warning is printed.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    bins : _TrendBins
        The binned data of the trend.
    yerr_method : str
        The interval method alias.
    yerr_args : tuple or float
        The arguments of yerr_method.
    errorbar_kwargs : dict or None
        Keyword arguments of `ax.errorbar`; `color` and `linestyle=""`
        default to the bin color and no connecting line.
    """
    if bins.y_bin is None:
        print(
            "Warning: if is_x_interval is True, y_method is required if yerr_method is set, but y_method is None, skip the yerr plot."
        )
        return

    yerr_low, yerr_up = _trend_get_lower_upper(bins.y_bin, yerr_method, yerr_args, bins.statistic)
    x_bin = bins.x_bin
    xerr = (x_bin - bins.x_edges[:-1], bins.x_edges[1:] - x_bin)
    yerr = (bins.y_bin - yerr_low, yerr_up - bins.y_bin)
    errorbar_kwargs = set_default_kwargs(errorbar_kwargs, color=bins.color, linestyle="")

    for this_x, this_y, this_xerr_low, this_xerr_up, this_yerr_low, this_yerr_up in zip(
        x_bin, bins.y_bin, *xerr, *yerr
    ):
        this_values = np.asarray(
            [this_x, this_y, this_xerr_low, this_xerr_up, this_yerr_low, this_yerr_up]
        )
        if not np.any(flag_bad(this_values)):
            ax.errorbar(
                this_x,
                this_y,
                xerr=[[this_xerr_low], [this_xerr_up]],
                yerr=[[this_yerr_low], [this_yerr_up]],
                **errorbar_kwargs,
            )


def _interval_bands(
    ax: matplotlib.axes.Axes,
    bins: _TrendBins,
    fbetween_method: str,
    fbetween_args: Any,
    fbetween_kwargs: dict[str, Any] | None,
) -> None:
    """Draw one filled band per x bin between the fbetween bounds.

    Bins with a bad bound are skipped.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    bins : _TrendBins
        The binned data of the trend.
    fbetween_method : str
        The interval method alias.
    fbetween_args : tuple or float
        The arguments of fbetween_method.
    fbetween_kwargs : dict or None
        Keyword arguments of `ax.fill_between`; `color` and `alpha=0.2`
        default to the bin color.
    """
    _fbt_low, _fbt_up = _trend_get_lower_upper(
        bins.y_bin, fbetween_method, fbetween_args, bins.statistic
    )
    fbetween_kwargs = set_default_kwargs(fbetween_kwargs, color=bins.color, alpha=0.2)

    for i, (this_low, this_up) in enumerate(zip(_fbt_low, _fbt_up)):
        if not np.any(flag_bad(np.asarray([this_low, this_up]))):
            x_min, x_max = bins.x_edges[i : i + 2]
            ax.fill_between([x_min, x_max], this_low, this_up, **fbetween_kwargs)


scatter_color_cycle = ColorCycler()


def _scatter_color(kwargs: dict[str, Any], color: Any) -> Any:
    """Resolve the 'c' alias of color.

    Parameters
    ----------
    kwargs : dict
        The scatter keyword arguments; a 'c' entry is popped.
    color : Any
        The explicit color argument.

    Returns
    -------
    Any
        The color to use: the explicit one when given (with a notice when
        'c' is present too, which is then dropped), else 'c', else the
        unchanged `color`.
    """
    if "c" not in kwargs:
        return color
    if color is not None:
        kwargs.pop("c")
        print("Warning: both color and c are provided, c is ignored.")
        return color
    return kwargs.pop("c")


def _scatter_z(
    z: np.ndarray | None, x: np.ndarray, is_z_kde: bool
) -> tuple[np.ndarray, bool, bool]:
    """Resolve the color-coding values z.

    Parameters
    ----------
    z : ndarray or None
        The color-coding values, or None.
    x : ndarray
        The x samples (the length of the placeholder).
    is_z_kde : bool
        Whether a KDE color-coding was asked for.

    Returns
    -------
    ndarray
        z, or ones of the length of x when None.
    bool
        Whether the points are color-coded (z given or a KDE asked for).
    bool
        Whether the KDE color-coding is used (turned off with a notice when
        z is provided).
    """
    if z is None:
        return np.ones_like(x), is_z_kde, is_z_kde
    if is_z_kde:
        print("Warning: is_z_kde is ignored when z is provided")
    return z, True, False


def _in_range_mask(x: np.ndarray, y: np.ndarray, range: list) -> np.ndarray:
    """Return the mask of the samples whose (x, y) lies inside range.

    Parameters
    ----------
    x : ndarray
        The x samples.
    y : ndarray
        The y samples.
    range : list
        [[x_min, x_max], [y_min, y_max]], bounds included.

    Returns
    -------
    ndarray
        The boolean mask of the samples.
    """
    return (x >= range[0][0]) & (x <= range[0][1]) & (y >= range[1][0]) & (y <= range[1][1])


def _mask_samples(values: list, mask: np.ndarray) -> list[Any]:
    """Apply a sample mask to every array of values.

    1-D arrays are masked along their axis, (2, N) error arrays along their
    columns (the plain `arr[:, mask]` would not accept a 1-D array); None is
    kept.

    Parameters
    ----------
    values : list
        The arrays to mask.
    mask : ndarray
        The boolean sample mask.

    Returns
    -------
    list
        The masked arrays, None kept.
    """
    return [None if v is None else (v.T[mask].T if v.ndim == 2 else v[mask]) for v in values]


def _smooth_z(
    z: np.ndarray, x: np.ndarray, y: np.ndarray, weights: np.ndarray, n_smooth: float
) -> np.ndarray:
    """LOESS-smooth the color values at the sample positions."""
    return loess_2d_map(x, y, z, x, y, w=weights, n_nbr=n_smooth)


def plot_scatter(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xerr: np.ndarray | None = None,
    yerr: np.ndarray | None = None,
    z: np.ndarray | None = None,
    color: Any = None,
    with_colorbar: bool = True,
    ax: matplotlib.axes.Axes | None = None,
    range: Any = None,
    auto_p: list | None = None,
    weights: np.ndarray | None = None,
    x_jitter: Jitter | tuple[str, float] | None = None,
    y_jitter: Jitter | tuple[str, float] | None = None,
    label: str | None = None,
    is_z_kde: bool = False,
    kde_bw_method: Any = None,
    if_smooth_z: bool = False,
    n_smooth: float = 0.5,
    linestyle: str | None = None,
    line_kwargs: dict[str, Any] | None = None,
    errorbar_kwargs: dict[str, Any] | None = None,
    **kwargs,
) -> None:
    """Scatter plot of (x, y) with error bars, optional color-coding and a connecting line.

    The points are color-coded by a third variable `z`, or by the Gaussian
    KDE of the (x, y) samples evaluated at the samples (`is_z_kde`); error
    bars are drawn per point when `xerr` / `yerr` are given; the points are
    connected by a line when `linestyle` is given.

    Parameters
    ----------
    x : array_like
        The x samples.
    y : array_like
        The y samples.
    xerr : array_like, optional
        The x error bar sizes: a 1-D array or an asymmetric (2, N) array
        (a scalar works without color-coding only). Default is None.
    yerr : array_like, optional
        The y error bar sizes, same forms. Default is None.
    z : array_like, optional
        The color-coding values (the `c` of the scatter); turns `is_z_kde`
        off with a notice. Default is None.
    color : color or None, optional
        The point color; ignored with a notice when the points are
        color-coded. None (default) takes the next color of the cycle.
    with_colorbar : bool, optional
        Draw a colorbar when the points are color-coded. Default is True.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; the current axes when None.
    range : array_like or str, optional
        `[[x_min, x_max], [y_min, y_max]]`; the samples outside are dropped.
        'auto' takes the percentile range given by `auto_p`, None (default)
        the data extent.
    auto_p : array_like, optional
        The percentiles behind an 'auto' range. Default is None.
    weights : array_like, optional
        The per-sample weights of the KDE and of the LOESS smoothing of `z`.
        Default is None.
    x_jitter : Jitter or tuple or None, optional
        The jitter of the x samples (`jitter_data`). Default is None.
    y_jitter : Jitter or tuple or None, optional
        The jitter of the y samples. Default is None.
    label : str or None, optional
        The legend label of the points. Default is None.
    is_z_kde : bool, optional
        Color-code by the Gaussian KDE of the (x, y) samples. Default is
        False.
    kde_bw_method : Any, optional
        The `bw_method` of the Gaussian KDE; None (default) is scipy's
        default.
    if_smooth_z : bool, optional
        LOESS-smooth the color values at the sample positions. Default is
        False.
    n_smooth : float, optional
        The size of the LOESS neighbourhood: a fraction of the samples when
        below 1, a count otherwise. Default is 0.5.
    linestyle : str or None, optional
        Connect the points in their order with a line of this style; None
        (default) draws no line.
    line_kwargs : dict, optional
        Keyword arguments of the connecting line.
    errorbar_kwargs : dict, optional
        Keyword arguments of `plot_errorbar`; `fmt` and `linestyle` default
        to "" (bars only), `cmap`, `norm`, `alpha`, `vmin` and `vmax` to the
        same-named scatter keyword arguments.
    **kwargs : dict
        Keyword arguments of `ax.scatter`; 'c' is accepted as an alias of
        `color`.

    Returns
    -------
    None

    Notes
    -----
    The KDE color-coding of `z` follows the plots of Yunning Zhao (赵韵宁).
    """

    # TODO: line ordered
    # TODO: z_range, automatically adjust?
    if ax is None:
        ax = plt.gca()

    x, y, z, weights, xerr, yerr = prepare_data(
        x,
        y,
        z,
        weights,
        xerr,
        yerr,
        arg_names=["x", "y", "z", "weights", "xerr", "yerr"],
        to_transpose=[4, 5],
    )

    color = _scatter_color(kwargs, color)

    range = auto_set_range(x, y, _range=range, auto_p=auto_p)
    x, y, weights, z, xerr, yerr = _mask_samples(
        [x, y, weights, z, xerr, yerr], _in_range_mask(x, y, range)
    )

    z, has_z, is_z_kde = _scatter_z(z, x, is_z_kde)
    if has_z and color is not None:
        print("Warning: color is ignored when z is provided or is_z_kde is True")
    color = scatter_color_cycle.next(ax=ax) if color is None else color
    weights = np.ones_like(x) if weights is None else weights

    has_err = (xerr is not None) or (yerr is not None)
    has_line = linestyle is not None
    # the defaults only matter when the error bars / the line are drawn
    errorbar_kwargs = set_default_kwargs(
        errorbar_kwargs,
        fmt="",
        linestyle="",
        cmap=kwargs.get("cmap"),
        norm=kwargs.get("norm"),
        alpha=kwargs.get("alpha"),
        vmin=kwargs.get("vmin"),
        vmax=kwargs.get("vmax"),
    )
    line_kwargs = set_default_kwargs(line_kwargs)

    if is_z_kde:
        X = np.vstack([x, y])
        z = np.asarray(gaussian_kde(X, bw_method=kde_bw_method, weights=weights)(X))

    x = jitter_data(x, x_jitter)
    y = jitter_data(y, y_jitter)

    if has_z:
        if if_smooth_z:
            z = _smooth_z(z, x, y, weights, n_smooth)
        point_color = None
    else:
        z = None
        point_color = color

    if has_err:
        plot_errorbar(
            x,
            y,
            c=z,
            xerr=xerr,
            yerr=yerr,
            ax=ax,
            color=point_color,
            with_colorbar=False,
            **errorbar_kwargs,
        )

    sc = ax.scatter(x, y, c=z, label=label, color=point_color, **kwargs)

    if has_z and with_colorbar:
        plt.colorbar(sc, ax=ax)

    if has_line:
        # TODO: somehow derive the color from _z and cmap? if has_z
        ax.plot(x, y, linestyle=linestyle, color=color, **line_kwargs)


class _CornerStyle(NamedTuple):
    """The per-figure settings shared by every panel of a corner plot."""

    K: int
    weights: np.ndarray | None
    range: list[list[float]]
    bins: list[int]
    color: str
    truths: list | None
    truth_color: str
    use_math_text: bool
    max_n_ticks: int
    labels: list | None
    label_kwargs: dict[str, Any]
    reverse: bool
    kde_smooth: bool
    smooth: float | None


def _corner_samples(xs: Any, labels: Any) -> tuple[np.ndarray, list | None]:
    """Return the (K, n_samples) corner-plot samples and the labels.

    A 1-D input is one dimension, a 2-D input carries the samples on axis 0;
    a DataFrame's columns become the default labels.

    Parameters
    ----------
    xs : array_like or DataFrame
        The samples.
    labels : sequence of str or None
        The dimension labels; None takes the DataFrame column names, if any.

    Returns
    -------
    ndarray
        The (K, n_samples) float array.
    list or None
        The labels.

    Raises
    ------
    ValueError
        For an array that is neither 1- nor 2-D, or has more dimensions than
        samples.
    """
    if labels is None:
        with suppress(AttributeError):
            labels = list(xs.columns)
    xs = np.atleast_1d(np.asarray(xs, dtype=float))
    if xs.ndim == 1:
        xs = xs.reshape(1, -1)
    elif xs.ndim == 2:
        xs = xs.T
    else:
        raise ValueError("The input sample array must be 1- or 2-D.")
    if xs.shape[0] > xs.shape[1]:
        raise ValueError(
            "There are more dimensions than samples; pass an (n_samples, n_dim) array."
        )
    return xs, labels


def _corner_weights(weights: Any, n_samples: int) -> np.ndarray | None:
    """The validated per-sample weights (None when not given)."""
    if weights is None:
        return None
    weights = np.asarray(weights)
    if weights.ndim != 1:
        raise ValueError("Weights must be 1-D")
    if weights.shape[0] != n_samples:
        raise ValueError("Lengths of weights must match number of samples")
    return weights


def _corner_range_entry(
    entry: Any, x: np.ndarray, x_good: np.ndarray, weights: np.ndarray | None, i: int
) -> list[float]:
    """Return one dimension's sorted [min, max].

    Parameters
    ----------
    entry : Any
        None: the data extent; 'auto': the 1-99 percentiles; a scalar f in
        (0, 1): the equal-tailed range enclosing f of the (weighted) samples;
        a pair: the range itself.
    x : ndarray
        The samples of the dimension.
    x_good : ndarray
        The mask of the finite samples.
    weights : ndarray or None
        The per-sample weights, or None.
    i : int
        The dimension index (for the messages).

    Returns
    -------
    list of float
        The sorted [min, max]; a dimension without dynamic range gets the
        default +/- 0.5 window and a logged warning.

    Raises
    ------
    ValueError
        If the dimension has no finite sample (for a None or 'auto' entry).
    """
    if entry is None or (isinstance(entry, str) and entry == "auto"):
        if not x_good.any():
            raise ValueError(f"Column {i} has no finite samples")
        if entry is None:
            lo, hi = x[x_good].min(), x[x_good].max()
        else:
            lo, hi = np.percentile(x[x_good], [1, 99])
    elif np.isscalar(entry):
        fraction = float(cast(Any, entry))
        lo, hi = quantile(x, w=weights, q=[0.5 - 0.5 * fraction, 0.5 + 0.5 * fraction])
    else:
        lo, hi = entry
    if lo == hi:
        logger.warning("Column %d has no dynamic range; using the default range", i)
        return set_range_default(np.array([lo]))
    return [float(lo), float(hi)] if lo <= hi else [float(hi), float(lo)]


def _corner_range(
    range: Any, xs: np.ndarray, xs_good: np.ndarray, weights: np.ndarray | None
) -> list[list[float]]:
    """Return the per-dimension ranges of a corner plot.

    Parameters
    ----------
    range : None, 'auto' or sequence
        None or 'auto' for every dimension, or one entry per dimension (see
        `_corner_range_entry`).
    xs : ndarray
        The (K, n_samples) samples.
    xs_good : ndarray
        The mask of the finite samples.
    weights : ndarray or None
        The per-sample weights, or None.

    Returns
    -------
    list of list of float
        One sorted [min, max] per dimension.

    Raises
    ------
    ValueError
        For a sequence whose length is not the number of dimensions.
    """
    if range is None or (isinstance(range, str) and range == "auto"):
        entries = [range] * xs.shape[0]
    else:
        entries = list(range)
    if len(entries) != xs.shape[0]:
        raise ValueError("Dimension mismatch between samples and range")
    return [
        _corner_range_entry(entry, xs[i], xs_good[i], weights, i) for i, entry in enumerate(entries)
    ]


def _corner_per_dimension(value: Any, K: int, name: str, convert: Callable[[Any], Any]) -> list:
    """Return one entry per dimension for `bins` / `hist_bin_factor`.

    Parameters
    ----------
    value : Any
        A scalar applies to every dimension (converted); a sequence must
        have K entries.
    K : int
        The number of dimensions.
    name : str
        The argument name (for the error message).
    convert : callable
        The per-entry conversion (int or float).

    Returns
    -------
    list
        K converted entries.

    Raises
    ------
    ValueError
        For a sequence whose length is not K.
    """
    try:
        return [convert(value)] * K
    except (TypeError, ValueError):
        pass
    if len(value) != K:
        raise ValueError(f"Dimension mismatch between {name} and range")
    return [convert(v) for v in value]


class _CornerLayout(NamedTuple):
    """The margins (figure fractions) and the size (inches) of a corner plot."""

    left: float
    bottom: float
    right: float
    top: float
    figsize: tuple[float, float]


def _corner_layout(K: int, *, reverse: bool) -> _CornerLayout:
    """Return the layout of a (K, K) corner plot.

    Square panels of 2 inches separated by 5 % gaps, with a wide margin on
    the labelled side (bottom-left, or top-right when reversed).

    Parameters
    ----------
    K : int
        The number of dimensions.
    reverse : bool
        Whether the grid starts at the upper-right corner.

    Returns
    -------
    _CornerLayout
        The margins (figure fractions) and the figure size (inches).
    """
    wide, narrow = (0.4, 1.0) if reverse else (1.0, 0.4)
    plotdim = 2.0 * K + 2.0 * (K - 1) * _CORNER_GAP
    dim = wide + plotdim + narrow
    return _CornerLayout(
        left=wide / dim,
        bottom=wide / dim,
        right=(wide + plotdim) / dim,
        top=(wide + plotdim) / dim,
        figsize=(dim, dim),
    )


def _corner_hist_1d(
    ax: matplotlib.axes.Axes,
    x: np.ndarray,
    x_good: np.ndarray,
    weights: np.ndarray | None,
    *,
    bins: int,
    n_bins_1d: int,
    rng: list[float],
    color: str,
    hist_kwargs: dict[str, Any] | None,
    smooth1d: float | None,
    kde_smooth1d: bool,
) -> np.ndarray:
    """Draw the 1-D density of one dimension on its diagonal axes.

    A step histogram, or a KDE or Gaussian-smoothed density as a step curve.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The diagonal axes.
    x : ndarray
        The samples of the dimension.
    x_good : ndarray
        The mask of the finite samples.
    weights : ndarray or None
        The per-sample weights, or None.
    bins : int
        The number of bins behind the KDE / smoothed curve.
    n_bins_1d : int
        The number of bins of the step histogram.
    rng : list of float
        The [min, max] range of the dimension.
    color : str
        The color of the density.
    hist_kwargs : dict or None
        Keyword arguments: `histtype="step"` for the histogram, the line
        style for the curves.
    smooth1d : float or None
        The standard deviation, in bins, of the Gaussian filter; None for
        none.
    kde_smooth1d : bool
        Draw a gaussian_kde curve (at the centers of `bins`) instead of the
        histogram.

    Returns
    -------
    ndarray
        The density values (per histogram bin, bin center or smoothed bin).
    """
    x_clean = x[x_good]
    w_clean = None if weights is None else weights[x_good]
    hist_kwargs = set_default_kwargs(hist_kwargs, color=color)
    hist_range = (rng[0], rng[1])
    if smooth1d is None and not kde_smooth1d:
        n = cast(
            np.ndarray,
            ax.hist(
                x_clean,
                bins=n_bins_1d,
                weights=w_clean,
                range=hist_range,
                density=True,
                **set_default_kwargs(hist_kwargs, histtype="step"),
            )[0],
        )
        return n
    n, edges = np.histogram(x_clean, bins=bins, weights=w_clean, density=True, range=hist_range)
    if kde_smooth1d:
        n = gaussian_kde(x_clean, weights=w_clean)((edges[:-1] + edges[1:]) / 2)
    else:
        n = gaussian_filter(n, smooth1d)
    ax.plot(
        np.column_stack([edges[:-1], edges[1:]]).ravel(),
        np.column_stack([n, n]).ravel(),
        **hist_kwargs,
    )
    return n


def _corner_title(
    x: np.ndarray, weights: np.ndarray | None, i: int, labels: list | None, title_fmt: str | None
) -> str | None:
    """Return the diagonal title of one dimension.

    Parameters
    ----------
    x : ndarray
        The samples of the dimension.
    weights : ndarray or None
        The per-sample weights, or None.
    i : int
        The dimension index.
    labels : list or None
        The dimension labels.
    title_fmt : str or None
        The format spec of the numbers; None shows the label alone.

    Returns
    -------
    str or None
        The label alone when title_fmt is None (None without labels);
        otherwise 'label = q50_{-qm}^{+qp}' from the 16 / 50 / 84 %
        (weighted) quantiles.
    """
    if title_fmt is None:
        return None if labels is None else f"{labels[i]}"
    q_16, q_50, q_84 = quantile(x, w=weights, q=[0.16, 0.5, 0.84])
    fmt = f"{{0:{title_fmt}}}".format
    title = rf"${{{fmt(q_50)}}}_{{-{fmt(q_50 - q_16)}}}^{{+{fmt(q_84 - q_50)}}}$"
    if labels is not None:
        title = f"{labels[i]} = {title}"
    return title


def _rotate_tick_labels(ax: matplotlib.axes.Axes, axis: str) -> None:
    """Rotate the current tick labels of one axis by 45 degrees."""
    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    for ticklabel in labels:
        ticklabel.set_rotation(45)


def _corner_style_diagonal(
    ax: matplotlib.axes.Axes, i: int, style: _CornerStyle, *, top_ticks: bool
) -> None:
    """Set the ticks, tick labels and the axis label of one diagonal panel.

    The last dimension (the top-left panel when reversed) carries the x tick
    labels and the label; the others hide them, or put the ticks on top when
    `top_ticks` is set.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The diagonal axes of dimension i.
    i : int
        The dimension index.
    style : _CornerStyle
        The per-figure settings.
    top_ticks : bool
        Label the top ticks of the upper panels instead of hiding them.
    """
    ax.set_yticklabels([])
    if style.max_n_ticks == 0:
        ax.xaxis.set_major_locator(NullLocator())
        ax.yaxis.set_major_locator(NullLocator())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(style.max_n_ticks, prune="lower"))
        ax.yaxis.set_major_locator(NullLocator())
    if i < style.K - 1:
        if top_ticks:
            ax.xaxis.set_ticks_position("top")
            _rotate_tick_labels(ax, "x")
        else:
            ax.set_xticklabels([])
        return
    if style.reverse:
        ax.xaxis.tick_top()
    _rotate_tick_labels(ax, "x")
    if style.labels is not None:
        if style.reverse:
            ax.set_title(style.labels[i], y=1.25, **style.label_kwargs)
        else:
            ax.set_xlabel(style.labels[i], **style.label_kwargs)
    ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=style.use_math_text))


def _corner_style_panel(ax: matplotlib.axes.Axes, i: int, j: int, style: _CornerStyle) -> None:
    """Set the ticks, tick labels and the axis labels of one off-diagonal panel.

    The bottom row (the top row when reversed) carries the x labels of its
    column, the first column (the last one when reversed) the y labels of
    its row.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel of dimensions (i, j).
    i : int
        The row index (the vertical dimension).
    j : int
        The column index (the horizontal dimension).
    style : _CornerStyle
        The per-figure settings.
    """
    if style.max_n_ticks == 0:
        ax.xaxis.set_major_locator(NullLocator())
        ax.yaxis.set_major_locator(NullLocator())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(style.max_n_ticks, prune="lower"))
        ax.yaxis.set_major_locator(MaxNLocator(style.max_n_ticks, prune="lower"))

    if i < style.K - 1:
        ax.set_xticklabels([])
    else:
        if style.reverse:
            ax.xaxis.tick_top()
        _rotate_tick_labels(ax, "x")
        if style.labels is not None:
            ax.set_xlabel(style.labels[j], **style.label_kwargs)
            ax.xaxis.set_label_coords(0.5, 1.4 if style.reverse else -0.3)
        ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=style.use_math_text))

    if j > 0:
        ax.set_yticklabels([])
    else:
        if style.reverse:
            ax.yaxis.tick_right()
        _rotate_tick_labels(ax, "y")
        if style.labels is not None:
            if style.reverse:
                ax.set_ylabel(style.labels[i], rotation=-90, **style.label_kwargs)
                ax.yaxis.set_label_coords(1.3, 0.5)
            else:
                ax.set_ylabel(style.labels[i], **style.label_kwargs)
                ax.yaxis.set_label_coords(-0.3, 0.5)
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=style.use_math_text))


def _corner_diagonal(
    axes: np.ndarray,
    i: int,
    xs: np.ndarray,
    xs_good: np.ndarray,
    style: _CornerStyle,
    *,
    hist_bin_factor: float,
    smooth1d: float | None,
    kde_smooth1d: bool,
    hist_kwargs: dict[str, Any] | None,
    show_titles: bool,
    title_fmt: str | None,
    title_kwargs: dict[str, Any],
    scale_hist: bool,
    quantiles: list[float],
    top_ticks: bool,
    plot_add_1d: Callable[..., Any] | None,
) -> None:
    """Draw the 1-D panel of one dimension.

    The histogram, the truth and quantile lines, the title, the scaling and
    the ticks.

    Parameters
    ----------
    axes : ndarray
        The (K, K) grid of axes.
    i : int
        The dimension index.
    xs : ndarray
        The (K, n_samples) samples.
    xs_good : ndarray
        The mask of the finite samples.
    style : _CornerStyle
        The per-figure settings.
    hist_bin_factor : float
        The factor on the number of bins of the 1-D histogram.
    smooth1d : float or None
        The Gaussian smoothing width, in bins; None for none.
    kde_smooth1d : bool
        Draw a KDE curve instead of the histogram.
    hist_kwargs : dict or None
        Keyword arguments of the 1-D density.
    show_titles : bool
        Draw the title (see `_corner_title`).
    title_fmt : str or None
        The format spec of the title numbers.
    title_kwargs : dict
        Keyword arguments of `set_title` (of `set_xlabel` when reversed).
    scale_hist : bool
        Leave room below the histogram for the zero line.
    quantiles : list of float
        The quantiles marked with dashed lines (their values are logged).
    top_ticks : bool
        Label the top ticks of the upper panels.
    plot_add_1d : callable or None
        `plot_add_1d(x, ax, i=i, bins=, weights=, range=)` before the
        histogram; a numeric return value raises the y-max.
    """
    ax = axes[style.K - i - 1, style.K - i - 1] if style.reverse else axes[i, i]
    x = xs[i]
    bins_1d = int(max(1, np.round(hist_bin_factor * style.bins[i])))
    rng = style.range[i]
    maxn_add: Any = None
    if plot_add_1d is not None:
        maxn_add = plot_add_1d(x, ax, i=i, bins=bins_1d, weights=style.weights, range=rng)
    n = _corner_hist_1d(
        ax,
        x,
        xs_good[i],
        style.weights,
        bins=style.bins[i],
        n_bins_1d=bins_1d,
        rng=rng,
        color=style.color,
        hist_kwargs=hist_kwargs,
        smooth1d=smooth1d,
        kde_smooth1d=kde_smooth1d,
    )

    if style.truths is not None and style.truths[i] is not None:
        ax.axvline(style.truths[i], color=style.truth_color)

    if quantiles:
        qvalues = quantile(x, w=style.weights, q=quantiles)
        for q in np.atleast_1d(qvalues):
            ax.axvline(q, ls="dashed", color=style.color)
        logger.info(
            "Quantiles of dimension %d: %s", i, list(zip(quantiles, np.atleast_1d(qvalues)))
        )

    if show_titles:
        title = _corner_title(x, style.weights, i, style.labels, title_fmt)
        if title is not None:
            if style.reverse:
                ax.set_xlabel(title, **title_kwargs)
            else:
                ax.set_title(title, **title_kwargs)

    ax.set_xlim(rng)
    maxn = np.max(n) if n.size else 0.0
    if isinstance(maxn_add, (int, float)) and not isinstance(maxn_add, bool):
        maxn = max(maxn, maxn_add)
    ax.set_ylim(-0.1 * maxn, 1.1 * maxn) if scale_hist else ax.set_ylim(0, 1.1 * maxn)
    _corner_style_diagonal(ax, i, style, top_ticks=top_ticks)


def _corner_panel(
    axes: np.ndarray,
    i: int,
    j: int,
    xs: np.ndarray,
    style: _CornerStyle,
    *,
    plot_add: Callable[..., Any] | None,
    contour_kwargs: dict[str, Any],
) -> None:
    """Draw the 2-D panel of dimensions (i, j).

    The density plot, the truth markers and the ticks; the upper-triangle
    panels are blanked.

    Parameters
    ----------
    axes : ndarray
        The (K, K) grid of axes.
    i : int
        The row index (the vertical dimension).
    j : int
        The column index (the horizontal dimension).
    xs : ndarray
        The (K, n_samples) samples.
    style : _CornerStyle
        The per-figure settings.
    plot_add : callable or None
        `plot_add(x, y, ax=ax, i=i, j=j)` before the density is drawn.
    contour_kwargs : dict
        Keyword arguments of plot_contour.
    """
    ax = axes[style.K - i - 1, style.K - j - 1] if style.reverse else axes[i, j]
    if j > i:
        ax.set_frame_on(False)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    x, y = xs[j], xs[i]
    if plot_add is not None:
        plot_add(x, y, ax=ax, i=i, j=j)
    plot_contour(
        x,
        y,
        ax=ax,
        range=[style.range[j], style.range[i]],
        weights=style.weights,
        kde_smooth=style.kde_smooth,
        color=style.color,
        smooth=style.smooth,
        bins=[style.bins[j], style.bins[i]],
        **contour_kwargs,
    )
    if style.truths is not None:
        if style.truths[i] is not None and style.truths[j] is not None:
            ax.plot(style.truths[j], style.truths[i], "s", color=style.truth_color)
        if style.truths[j] is not None:
            ax.axvline(style.truths[j], color=style.truth_color)
        if style.truths[i] is not None:
            ax.axhline(style.truths[i], color=style.truth_color)
    _corner_style_panel(ax, i, j, style)


def plot_corner(
    xs: np.ndarray,
    *,
    bins: int | Sequence = 20,
    range: Any = None,
    weights: np.ndarray | None = None,
    color: str = "k",
    hist_bin_factor: float | Sequence = 1,
    kde_smooth: bool = False,
    kde_smooth1d: bool = False,
    smooth: float | None = None,
    smooth1d: float | None = None,
    labels: Sequence[str] | None = None,
    label_kwargs: dict[str, Any] | None = None,
    show_titles: bool = False,
    title_fmt: str | None = ".2f",
    title_kwargs: dict[str, Any] | None = None,
    truths: Sequence | None = None,
    truth_color: str = "#4682b4",
    scale_hist: bool = False,
    quantiles: Sequence[float] | None = None,
    fig: matplotlib.figure.Figure | None = None,
    max_n_ticks: int = 5,
    top_ticks: bool = False,
    use_math_text: bool = False,
    reverse: bool = False,
    hist_kwargs: dict[str, Any] | None = None,
    plot_add: Callable[..., Any] | None = None,
    plot_add_1d: Callable[..., Any] | None = None,
    dpi: int | None = None,
    **contour_kwargs: Any,
) -> matplotlib.figure.Figure:
    """Make a corner plot of the projections of a multi-dimensional sample.

    The layout and the panel design (1-D densities on the diagonal, 2-D
    density contours below it) follow the idea of corner.py by Dan
    Foreman-Mackey; the implementation is the package's own, built on
    plot_contour and get_subplots.

    Parameters
    ----------
    xs : array_like
        The samples: a 1-D array (one dimension) or an (n_samples, n_dim)
        array; a DataFrame's columns become the default labels.
    bins : int or sequence of int, optional
        The number of bins per dimension, one value for all or one per
        dimension. Default is 20.
    range : None, 'auto' or sequence, optional
        None (default): the extent of every dimension; 'auto': its 1-99
        percentiles; or one entry per dimension: a `[min, max]` pair or a
        scalar f in (0, 1) for the equal-tailed range enclosing f of the
        (weighted) samples. A dimension without dynamic range gets the
        default range of +/- 0.5 around its value (with a logged warning).
    weights : array_like, optional
        The weight of each sample; all equal when None.
    color : str, optional
        A matplotlib style color for all histograms. Default is 'k'.
    hist_bin_factor : float or sequence of float, optional
        A factor (one for all dimensions, or one per dimension) on the
        number of bins of the 1-D step histograms; the `kde_smooth1d` and
        `smooth1d` curves are always built on `bins`. Default is 1.
    kde_smooth : bool, optional
        Estimate each 2-D panel density with a gaussian_kde on the bin grid
        instead of the histogram. Default is False.
    kde_smooth1d : bool, optional
        Draw each 1-D histogram as a gaussian_kde curve evaluated at the
        bin centers instead of a stepped histogram. Default is False.
    smooth : float, optional
        Standard deviation, in bins, of the Gaussian filter applied to the
        2-D histograms; None (default) for no smoothing.
    smooth1d : float, optional
        The same for the 1-D histograms.
    labels : sequence of str, optional
        A name per dimension.
    label_kwargs : dict, optional
        Keyword arguments of `set_xlabel` and `set_ylabel`.
    show_titles : bool, optional
        Show a title above each 1-D histogram with its median and the
        16 / 84 % quantile errors. Default is False.
    title_fmt : str or None, optional
        The format spec of the title numbers; None shows the labels as
        titles. Default is '.2f'.
    title_kwargs : dict, optional
        Keyword arguments of `set_title`.
    truths : sequence, optional
        A reference value per dimension (None entries are skipped).
    truth_color : str, optional
        The color of the truth markers. Default is '#4682b4'.
    scale_hist : bool, optional
        Scale the 1-D histogram axes so that the zero line is visible.
        Default is False.
    quantiles : sequence of float, optional
        Fractional quantiles to mark on the 1-D histograms with dashed
        lines (the values are logged).
    fig : matplotlib.figure.Figure, optional
        Draw into this figure (e.g. one made by plot_corner, to overplot a
        second sample); it must already hold K*K axes arranged as a square
        grid and gets the corner-plot margins. A new figure is created when
        None.
    max_n_ticks : int, optional
        The maximum number of ticks; 0 removes the ticks. Default is 5.
    top_ticks : bool, optional
        Label the top ticks of the diagonal axes instead of hiding them.
        Default is False.
    use_math_text : bool, optional
        Show very large or small exponents as powers of ten. Default is
        False.
    reverse : bool, optional
        Start the grid at the upper-right corner instead of the lower-left.
        Default is False.
    hist_kwargs : dict, optional
        Keyword arguments of the 1-D histogram plots.
    plot_add : callable, optional
        `plot_add(x, y, ax=ax, i=i, j=j)` before each 2-D panel is drawn, to
        overplot extra content on that Axes: x the samples of dimension j
        (the horizontal axis), y those of dimension i (the vertical axis).
    plot_add_1d : callable, optional
        `plot_add_1d(x, ax, i=i, bins=, weights=, range=)` before each 1-D
        histogram; a numeric return value raises the histogram's y-max.
    dpi : int, optional
        The dpi of a new figure (ignored when `fig` is given).
    **contour_kwargs
        Forwarded to plot_contour for the 2-D panels (`levels`,
        `fill_contours`, `plot_datapoints`, ...).

    Returns
    -------
    matplotlib.figure.Figure
        The figure holding the K*K panels.

    Raises
    ------
    ValueError
        For a samples array that is neither 1- nor 2-D or has more
        dimensions than samples, mismatched weights, a `range`, `bins`,
        `hist_bin_factor` or `labels` of the wrong length, a dimension
        without finite samples, a provided figure with the wrong number of
        axes, or `kde_smooth1d` combined with `smooth1d`.
    """
    if kde_smooth1d and smooth1d is not None:
        raise ValueError("kde_smooth1d and smooth1d cannot be set at the same time")

    xs, labels = _corner_samples(xs, labels)
    K = xs.shape[0]
    if labels is not None and len(labels) != K:
        raise ValueError(f"Dimension mismatch: {K} dimensions but {len(labels)} labels")
    weights = _corner_weights(weights, xs.shape[1])
    xs_good = ~flag_bad(xs)
    style = _CornerStyle(
        K=K,
        weights=weights,
        range=_corner_range(range, xs, xs_good, weights),
        bins=_corner_per_dimension(bins, K, "bins", int),
        color=color,
        truths=None if truths is None else list(truths),
        truth_color=truth_color,
        use_math_text=use_math_text,
        max_n_ticks=max_n_ticks,
        labels=None if labels is None else list(labels),
        label_kwargs=set_default_kwargs(label_kwargs),
        reverse=reverse,
        kde_smooth=kde_smooth,
        smooth=smooth,
    )
    factors = _corner_per_dimension(hist_bin_factor, K, "hist_bin_factor", float)

    layout = _corner_layout(K, reverse=reverse)
    if fig is None:
        fig, axes = get_subplots(
            K,
            K,
            squeeze=False,
            wspaces=_CORNER_GAP,
            hspaces=_CORNER_GAP,
            left=layout.left,
            bottom=layout.bottom,
            right=layout.right,
            top=layout.top,
            figsize=layout.figsize,
            dpi=dpi,
        )
    else:
        try:
            axes = np.array(fig.axes).reshape((K, K))
        except ValueError as err:
            raise ValueError(
                f"Provided figure has {len(fig.axes)} axes, but data has dimensions K={K}"
            ) from err
        fig.subplots_adjust(
            left=layout.left,
            bottom=layout.bottom,
            right=layout.right,
            top=layout.top,
            wspace=_CORNER_GAP,
            hspace=_CORNER_GAP,
        )

    for i, _column in enumerate(xs):
        _corner_diagonal(
            axes,
            i,
            xs,
            xs_good,
            style,
            hist_bin_factor=factors[i],
            smooth1d=smooth1d,
            kde_smooth1d=kde_smooth1d,
            hist_kwargs=hist_kwargs,
            show_titles=show_titles,
            title_fmt=title_fmt,
            title_kwargs=set_default_kwargs(title_kwargs),
            scale_hist=scale_hist,
            quantiles=[] if quantiles is None else list(quantiles),
            top_ticks=top_ticks,
            plot_add_1d=plot_add_1d,
        )
        for j, _other in enumerate(xs):
            if j != i:
                _corner_panel(
                    axes, i, j, xs, style, plot_add=plot_add, contour_kwargs=contour_kwargs
                )
    return fig


def _pad_density(H: np.ndarray, x_cen: np.ndarray, y_cen: np.ndarray) -> tuple[Any, Any, Any]:
    """Extend a bin-center density field by two rows and columns on every side.

    The edge values are repeated and the centers extrapolated, so the
    contours drawn from it close inside the axes.

    Parameters
    ----------
    H : ndarray
        The density at the bin centers.
    x_cen : ndarray
        The bin centers along x.
    y_cen : ndarray
        The bin centers along y.

    Returns
    -------
    tuple
        (H2, x2, y2): the padded density, the edge values repeated in the
        first ring and the field minimum in the outer one, and the
        extrapolated centers.
    """
    H2 = H.min() + np.zeros((H.shape[0] + 4, H.shape[1] + 4))
    H2[2:-2, 2:-2] = H
    H2[2:-2, 1] = H[:, 0]
    H2[2:-2, -2] = H[:, -1]
    H2[1, 2:-2] = H[0]
    H2[-2, 2:-2] = H[-1]
    H2[1, 1] = H[0, 0]
    H2[1, -2] = H[0, -1]
    H2[-2, 1] = H[-1, 0]
    H2[-2, -2] = H[-1, -1]
    x2 = np.concatenate(
        [
            x_cen[0] + np.array([-2, -1]) * np.diff(x_cen[:2]),
            x_cen,
            x_cen[-1] + np.array([1, 2]) * np.diff(x_cen[-2:]),
        ]
    )
    y2 = np.concatenate(
        [
            y_cen[0] + np.array([-2, -1]) * np.diff(y_cen[:2]),
            y_cen,
            y_cen[-1] + np.array([1, 2]) * np.diff(y_cen[-2:]),
        ]
    )
    return H2, x2, y2


def _contour_colormaps(
    color: str | tuple, fractions: np.ndarray
) -> tuple[LinearSegmentedColormap, LinearSegmentedColormap, list[list[float]]]:
    """Build the three colormaps of a density plot.

    Parameters
    ----------
    color : str or tuple
        The base color.
    fractions : ndarray
        The mass fractions of the contour levels.

    Returns
    -------
    LinearSegmentedColormap
        `density_cmap`: fades from `color` to transparent (overlays the
        points where the density is high).
    LinearSegmentedColormap
        `white_cmap`: hides the points of the densest region.
    list of list of float
        The rgba values with a level-dependent alpha, shading the filled
        contours (the base color appended).
    """
    density_cmap = LinearSegmentedColormap.from_list("density_cmap", [color, (1, 1, 1, 0)])
    white_cmap = LinearSegmentedColormap.from_list("white_cmap", [(1, 1, 1), (1, 1, 1)], N=2)
    rgba_color = list(to_rgba(color))
    contour_cmap = [rgba_color[:] for _ in fractions]
    for i in range(len(fractions)):
        contour_cmap[i][-1] *= float(i) / (len(fractions) + 1)
    contour_cmap.append(rgba_color)
    return density_cmap, white_cmap, contour_cmap


def _clean_contour_samples(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Drop the samples with a non-finite value or weight.

    Parameters
    ----------
    x : array_like
        The x samples.
    y : array_like
        The y samples.
    weights : array_like or None
        The per-sample weights, or None.

    Returns
    -------
    ndarray
        The finite x samples.
    ndarray
        The finite y samples.
    ndarray or None
        The matching weights.

    Raises
    ------
    ValueError
        For a weights length mismatch, or when no finite sample is left.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if weights is not None:
        weights = np.asarray(weights)
        if len(x) != len(weights):
            raise ValueError("Dimension mismatch: len(weights) != len(x)")
    good = ~(flag_bad(x) | flag_bad(y))
    if weights is not None:
        good &= ~flag_bad(weights)
    if not good.any():
        raise ValueError("No finite samples to plot")
    return x[good], y[good], None if weights is None else weights[good]


def _plot_density_field(
    ax: matplotlib.axes.Axes,
    H: np.ndarray,
    padded: tuple[Any, Any, Any],
    levels: np.ndarray,
    *,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    colormaps: tuple[LinearSegmentedColormap, LinearSegmentedColormap, list[list[float]]],
    plot_density: bool,
    plot_contours: bool,
    no_fill_contours: bool,
    fill_contours: bool,
    contour_kwargs: dict[str, Any] | None,
    contourf_kwargs: dict[str, Any] | None,
    pcolor_kwargs: dict[str, Any] | None,
) -> None:
    """Draw the density layers of plot_contour.

    The white base fill, then the filled contours or the density colormap
    (they exclude each other), then the contour lines.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    H : ndarray
        The density at the bin centers (unpadded).
    padded : tuple
        (H2, X2, Y2) from `_pad_density`.
    levels : ndarray
        The contour levels.
    x_edges : ndarray
        The bin edges along x (of the pcolor mesh).
    y_edges : ndarray
        The bin edges along y.
    colormaps : tuple
        The three colormaps from `_contour_colormaps`.
    plot_density : bool
        Draw the density colormap (when the contours are not filled).
    plot_contours : bool
        Draw the contour lines and the filled contours.
    no_fill_contours : bool
        Skip the white base fill.
    fill_contours : bool
        Fill the contours (then no density colormap).
    contour_kwargs : dict or None
        Keyword arguments of `ax.contour`.
    contourf_kwargs : dict or None
        Keyword arguments of the filled `ax.contourf`; `colors` defaults to
        the shaded contour colormap.
    pcolor_kwargs : dict or None
        Keyword arguments of `ax.pcolor`.
    """
    H2, X2, Y2 = padded
    density_cmap, white_cmap, contour_cmap = colormaps
    if not no_fill_contours:
        ax.contourf(X2, Y2, H2.T, [levels.min(), H.max()], cmap=white_cmap, antialiased=False)

    if plot_contours and fill_contours:
        contourf_kwargs = set_default_kwargs(
            contourf_kwargs, colors=contour_cmap, antialiased=False
        )
        ax.contourf(
            X2, Y2, H2.T, np.concatenate([[0], levels, [H.max() * (1 + 1e-4)]]), **contourf_kwargs
        )
    elif plot_density:
        pcolor_kwargs = set_default_kwargs(pcolor_kwargs)
        ax.pcolor(x_edges, y_edges, H.max() - H.T, cmap=density_cmap, **pcolor_kwargs)

    if plot_contours:
        contour_kwargs = set_default_kwargs(contour_kwargs)
        ax.contour(X2, Y2, H2.T, levels, **contour_kwargs)


def plot_contour(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bins: int | np.ndarray | Sequence = 20,
    range: Any = "auto",
    kde_smooth: bool = False,
    auto_p: list | None = None,
    weights: np.ndarray | None = None,
    levels: int | np.ndarray = 5,
    smooth: float | None = None,
    ax: matplotlib.axes.Axes | None = None,
    color: str | tuple | None = None,
    plot_datapoints: bool = True,
    plot_density: bool = True,
    plot_contours: bool = True,
    no_fill_contours: bool = False,
    fill_contours: bool = False,
    contour_kwargs: dict[str, Any] | None = None,
    contourf_kwargs: dict[str, Any] | None = None,
    data_kwargs: dict[str, Any] | None = None,
    pcolor_kwargs: dict[str, Any] | None = None,
) -> None:
    """Plot the 2-D density of the (x, y) samples: data points, a density
    colormap and contours enclosing given mass fractions.

    The density is the (weighted) histogram, a gaussian_kde estimate
    (`kde_smooth`) or a Gaussian-smoothed histogram (`smooth`) on the bin
    grid of `bins` and `range` (asa.binning_methods.density_2d); each
    contour encloses a mass fraction of it (asa.binning_methods.contour_levels).

    Parameters
    ----------
    x : array_like
        The x samples.
    y : array_like
        The y samples.
    bins : int or array_like, optional
        The number of bins for the 2-D histogram, either a fixed value for
        both axes or `[nx, ny]`. Default is 20.
    range : array_like or str, optional
        `[[x_min, x_max], [y_min, y_max]]`; 'auto' (default) takes the
        percentile range given by `auto_p`, None the plain extrema.
    kde_smooth : bool, optional
        If True, the density is a gaussian_kde estimate evaluated on the
        bin grid instead of the histogram. Default is False.
    auto_p : array_like, optional
        The percentiles behind an 'auto' range (default (1, 99)).
    weights : array_like, optional
        The weight of each sample.
    levels : int or array_like, optional
        An int: the number of Gaussian sigma contours (default 5); an
        array: the enclosed mass fractions of the contours.
    smooth : float, optional
        The standard deviation, in bins, of the Gaussian kernel used to
        smooth the density; None (default) for no smoothing.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; the current axes when None.
    color : str or tuple, optional
        The color of the data points, density map and contours ('k' when
        None).
    plot_datapoints : bool, optional
        Draw the individual data points. Default is True.
    plot_density : bool, optional
        Draw the density colormap. Default is True.
    plot_contours : bool, optional
        Draw the contours. Default is True.
    no_fill_contours : bool, optional
        Add no filling at all to the contours (unlike setting
        `fill_contours=False`, which still adds a white fill at the densest
        points). Default is False.
    fill_contours : bool, optional
        Fill the contours. Default is False.
    contour_kwargs : dict, optional
        Keyword arguments of the `contour` call.
    contourf_kwargs : dict, optional
        Keyword arguments of the `contourf` call.
    data_kwargs : dict, optional
        Keyword arguments of the data points `plot` call.
    pcolor_kwargs : dict, optional
        Keyword arguments of the density `pcolor` call.

    Raises
    ------
    ValueError
        If `kde_smooth` and `smooth` are combined, the weights do not match
        the samples, or no finite samples remain.
    """
    if ax is None:
        ax = plt.gca()
    x, y, weights = _clean_contour_samples(x, y, weights)
    range = auto_set_range(x, y, _range=range, auto_p=auto_p)
    H, x_edges, y_edges = density_2d(
        x,
        y,
        bins=bins,
        range=cast(Any, range),
        weights=weights,
        kde_smooth=kde_smooth,
        smooth=smooth,
    )
    color = "k" if color is None else color

    if plot_datapoints:
        data_kwargs = set_default_kwargs(data_kwargs, color=color, ms=2.0, mec="none", alpha=0.1)
        ax.plot(x, y, "o", zorder=-1, rasterized=True, **data_kwargs)

    if plot_contours or plot_density:
        colormaps = _contour_colormaps(color, contour_mass_fractions(cast(Any, levels)))
        levels = cast(np.ndarray, contour_levels(H, levels=cast(Any, levels)))
        x_cen = 0.5 * (x_edges[1:] + x_edges[:-1])
        y_cen = 0.5 * (y_edges[1:] + y_edges[:-1])
        padded = _pad_density(H, x_cen, y_cen)
        if "colors" not in (contour_kwargs or {}):
            contour_kwargs = dict(contour_kwargs or {})
            contour_kwargs["colors"] = [color] if isinstance(color, tuple) else color
        _plot_density_field(
            ax,
            H,
            padded,
            levels,
            x_edges=x_edges,
            y_edges=y_edges,
            colormaps=colormaps,
            plot_density=plot_density,
            plot_contours=plot_contours,
            no_fill_contours=no_fill_contours,
            fill_contours=fill_contours,
            contour_kwargs=contour_kwargs,
            contourf_kwargs=contourf_kwargs,
            pcolor_kwargs=pcolor_kwargs,
        )

    ax.set_xlim(range[0])
    ax.set_ylim(range[1])


def plot_heatmap(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    ax: matplotlib.axes.Axes | None = None,
    bins: int = 10,
    min_data: int = 1,
    range: Any = None,
    auto_p: list | None = None,
    map_kind: str = "pcolor",
    pcolor_kwargs: dict[str, Any] | None = None,
    contour_kwargs: dict[str, Any] | None = None,
    set_clabel: bool = False,
    clabel_kwargs: dict[str, Any] | None = None,
) -> (
    matplotlib.collections.Collection | matplotlib.contour.QuadContourSet
):  # sourcery skip: avoid-builtin-shadow
    """Plot the per-bin mean of z on the (x, y) plane as a pcolor map or contours.

    Parameters
    ----------
    x : array_like
        The x coordinates of the samples.
    y : array_like
        The y coordinates of the samples.
    z : array_like
        The values averaged in each bin.
        Non-finite samples (NaN/inf in x, y or z) are excluded.
    weights : array_like, optional
        Unused at present.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; the current axes when None.
    bins : int, optional
        The number of bins per axis. Default is 10.
    min_data : int, optional
        Bins with at most this many samples are left NaN (the default is 1,
        the same as bin_2d).
    range : array_like or str, optional
        `[[x_min, x_max], [y_min, y_max]]`, 'auto' for the percentile range
        given by `auto_p`, None (default) for the plain extrema.
    auto_p : array_like, optional
        The percentiles behind an 'auto' range.
    map_kind : str, optional
        'pcolor' (default), 'contour' or 'contourf'.
    pcolor_kwargs : dict, optional
        Keyword arguments of the pcolor call.
    contour_kwargs : dict, optional
        Keyword arguments of the contour / contourf call.
    set_clabel : bool, optional
        Label the contour lines. Default is False.
    clabel_kwargs : dict, optional
        Keyword arguments of the clabel call.

    Returns
    -------
    Collection or QuadContourSet
        The pcolor / contour / contourf artist.

    Raises
    ------
    ValueError
        If map_kind is not one of the three accepted names.
    """
    # TODO: z_range
    # TODO: weights
    if map_kind not in ("pcolor", "contour", "contourf"):
        raise ValueError("map_kind must be one of pcolor, contour or contourf")

    if ax is None:
        ax = plt.gca()

    x, y, z = prepare_data(x, y, z, arg_names=["x", "y", "z"])

    # TODO: z range
    range = auto_set_range(x, y, _range=range, auto_p=auto_p)

    X, Y, Z, x_edges, y_edges = bin_2d(x, y, z, bins=bins, min_data=min_data, range=range)

    if map_kind == "pcolor":
        pcolor_kwargs = set_default_kwargs(pcolor_kwargs)

        # Maybe use pcolormesh for high performance?
        # https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.pcolormesh.html#differences-pcolor-pcolormesh
        return ax.pcolor(x_edges, y_edges, Z, **pcolor_kwargs)

    _contour_method = {"contour": ax.contour, "contourf": ax.contourf}

    contour_kwargs = set_default_kwargs(contour_kwargs)
    cont = _contour_method[map_kind](X, Y, Z, **contour_kwargs)

    if set_clabel:
        clabel_kwargs = set_default_kwargs(clabel_kwargs)
        ax.clabel(cont, **clabel_kwargs)
    return cont


def _sample_center(
    weighted_stats: DescrStatsW,
    x: np.ndarray,
    y: np.ndarray,
    *,
    center_type: str,
    weights: np.ndarray | None,
) -> tuple[Any, Any]:
    """The (x, y) center of the sample: the weighted mean or the weighted median."""
    if center_type == "mean":
        return weighted_stats.mean[0], weighted_stats.mean[1]
    if center_type == "median":
        x_cen = quantile(x, w=weights, q=0.5)
        y_cen = quantile(y, w=weights, q=0.5)
        return x_cen, y_cen
    raise ValueError("center_type must be one of mean or median")


def _sample_error(
    weighted_stats: DescrStatsW,
    x: np.ndarray,
    y: np.ndarray,
    *,
    error_type: str,
    quantiles: list[float] | None,
    weights: np.ndarray | None,
    center: tuple[Any, Any],
) -> tuple[Any, Any]:
    """Return the (x, y) error bars of the sample.

    Parameters
    ----------
    weighted_stats : DescrStatsW
        The statsmodels weighted statistics of the (x, y) sample.
    x : ndarray
        The x samples (for the quantile error bars).
    y : ndarray
        The y samples.
    error_type : str
        'std', 'std_mean' or 'quantile'.
    quantiles : list of float or None
        The quantiles of the 'quantile' error bars; [0.16, 0.84] when None.
    weights : ndarray or None
        The per-sample weights of the weighted quantiles.
    center : tuple
        The (x, y) center; the error bars are its distances to the
        quantiles.

    Returns
    -------
    tuple
        (x_err, y_err): the weighted std, the std of the mean, or the
        distances from the center to the weighted quantiles.

    Raises
    ------
    ValueError
        If error_type is none of the three.
    """
    if error_type == "std":
        return weighted_stats.std[0], weighted_stats.std[1]
    if error_type == "std_mean":
        return weighted_stats.std_mean[0], weighted_stats.std_mean[1]
    if error_type == "quantile":
        if quantiles is None:
            quantiles = [0.16, 0.84]
        x_quant = quantile(x, w=weights, q=quantiles).reshape(-1, 1)
        y_quant = quantile(y, w=weights, q=quantiles).reshape(-1, 1)
        return np.abs(x_quant - center[0]), np.abs(y_quant - center[1])
    raise ValueError("error_type must be one of std, std_mean or quantile")


def plot_sample_to_point(
    x: np.ndarray,
    y: np.ndarray,
    *,
    ax: matplotlib.axes.Axes | None = None,
    weights: np.ndarray | None = None,
    ddof: int = 0,
    center_type: str = "mean",
    error_type: str = "std",
    quantiles: list[float] | None = None,
    errorbar_kwargs: dict[str, Any] | None = None,
) -> None:
    """Summarize a sample as one point with error bars, and plot it.

    Parameters
    ----------
    x : array_like
        The x coordinates of the sample.
    y : array_like
        The y coordinates of the sample.
    ax : matplotlib.axes.Axes, optional
        The axes on which to plot the summarized point; the current axes
        when None.
    weights : array_like, optional
        The weights of the data points; all equal when None (default).
    ddof : int, optional
        The delta degrees of freedom used in the calculation of the standard
        deviation. Default is 0.
    center_type : str, optional
        The method used to calculate the center point, 'mean' or 'median'.
        Default is 'mean'.
    error_type : str, optional
        The method used to calculate the error bars, 'std', 'std_mean' or
        'quantile'. Default is 'std'.
    quantiles : array_like, optional
        The quantiles used to calculate the error bars when error_type is
        'quantile'. Default is None, which uses [0.16, 0.84].
    errorbar_kwargs : dict, optional
        Additional keyword arguments passed to `ax.errorbar`.

    Raises
    ------
    ValueError
        If center_type or error_type is not one of the specified options.
    """
    if ax is None:
        ax = plt.gca()

    x, y = prepare_data(x, y, arg_names=["x", "y"])

    errorbar_kwargs = set_default_kwargs(errorbar_kwargs)

    weighted_stats = DescrStatsW(np.c_[x, y], weights=weights, ddof=ddof)
    center = _sample_center(weighted_stats, x, y, center_type=center_type, weights=weights)
    x_err, y_err = _sample_error(
        weighted_stats,
        x,
        y,
        error_type=error_type,
        quantiles=quantiles,
        weights=weights,
        center=center,
    )

    ax.errorbar(center[0], center[1], xerr=x_err, yerr=y_err, **errorbar_kwargs)


# TODO: single err for all
# TODO: different upper and lower err
def _resolve_norm(
    norm: Any, c: np.ndarray, vmin: float | None, vmax: float | None
) -> matplotlib.colors.Normalize:
    """Return the normalization mapping c to [0, 1].

    Parameters
    ----------
    norm : matplotlib.colors.Normalize or str or None
        None gives a linear Normalize over [vmin, vmax]; a str names a
        matplotlib scale and gives the matching Normalize over [vmin, vmax]
        (built the way ScalarMappable builds it; an unknown name raises
        ValueError); anything else is taken as the Normalize object.
    c : ndarray
        The color-coding values (the default range).
    vmin : float or None
        The lower bound of the range; c.min() when None.
    vmax : float or None
        The upper bound of the range; c.max() when None.

    Returns
    -------
    matplotlib.colors.Normalize
        The normalization.
    """
    vmin = c.min() if vmin is None else vmin
    vmax = c.max() if vmax is None else vmax
    if norm is None:
        return plt.Normalize(vmin=vmin, vmax=vmax)
    if isinstance(norm, str):
        scale_names = matplotlib.scale.get_scale_names()
        if norm not in scale_names:
            raise ValueError(f"Unknown norm name {norm!r}; expected one of {sorted(scale_names)}")
        # ScalarMappable builds the Normalize of the named scale (typed as Norm
        # but always a Normalize subclass); its range is set afterwards
        scale_norm = cast(
            matplotlib.colors.Normalize, plt.cm.ScalarMappable(norm=cast(Any, norm)).norm
        )
        scale_norm.vmin = vmin
        scale_norm.vmax = vmax
        return scale_norm
    return cast(matplotlib.colors.Normalize, norm)


def _pop_overridden_color(kwargs: dict[str, Any]) -> None:
    """Drop a 'color' entry from kwargs: the c-based color coding wins.

    Parameters
    ----------
    kwargs : dict
        The keyword arguments of `ax.errorbar`; a set 'color' entry is
        dropped with a notice.
    """
    if "color" in kwargs:
        if kwargs["color"] is not None:
            print(
                "Warning: color is provided in kwargs, but it will be overridden by the color coding based on 'c'."
            )
        kwargs.pop("color")


def _per_point_err(err: Any, n: int) -> list[Any]:
    """Split the error bars for one ax.errorbar call per point.

    An asymmetric (2, N) array (matplotlib's convention) becomes a (2, 1)
    array per point, a 1-D array its scalar entry, None a per-point None.

    Parameters
    ----------
    err : ndarray or None
        The error bars of all the points.
    n : int
        The number of points.

    Returns
    -------
    list
        One entry per point.

    Raises
    ------
    ValueError
        For a 2-D array whose first axis is not of length 2.
    """
    if err is None:
        return [None] * n
    err = np.asarray(err)
    if err.ndim == 2:
        if err.shape[0] != 2:
            raise ValueError(
                f"error bars must be a scalar, a 1D or a (2, N) array, got shape {err.shape}"
            )
        return [err[:, i : i + 1] for i in range(n)]
    return [err[i] for i in range(n)]


def _errorbar_colored(
    ax: matplotlib.axes.Axes,
    x: np.ndarray,
    y: np.ndarray,
    *,
    xerr: Any,
    yerr: Any,
    colors: np.ndarray,
    kwargs: dict[str, Any],
) -> None:
    """Draw one ax.errorbar call per point in its own color.

    A missing xerr or yerr becomes a per-point None, an asymmetric (2, N)
    array per-point [lower, upper] bars.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes drawn on.
    x : ndarray
        The x coordinates of the points.
    y : ndarray
        The y coordinates of the points.
    xerr : ndarray or None
        The x error bars, split by `_per_point_err`.
    yerr : ndarray or None
        The y error bars, split by `_per_point_err`.
    colors : ndarray
        One color per point.
    kwargs : dict
        Keyword arguments of `ax.errorbar`.
    """
    xerr_each = _per_point_err(xerr, len(x))
    yerr_each = _per_point_err(yerr, len(y))
    for i in range(len(x)):  # pylint: disable-next=consider-using-enumerate
        ax.errorbar(x[i], y[i], xerr=xerr_each[i], yerr=yerr_each[i], color=colors[i], **kwargs)


def plot_errorbar(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xerr: np.ndarray | list | None = None,
    yerr: np.ndarray | list | None = None,
    c: Any = None,
    ax: matplotlib.axes.Axes | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str | matplotlib.colors.Colormap | None = None,
    norm: Any = None,
    with_colorbar: bool = False,
    **kwargs,
) -> (
    matplotlib.container.ErrorbarContainer
    | tuple[matplotlib.axes.Axes, matplotlib.cm.ScalarMappable]
):
    """Plot error bars with color coding based on a third variable 'c'.

    Parameters
    ----------
    x : array_like
        The x coordinates.
    y : array_like
        The y coordinates.
    xerr : array_like or list, optional
        The x error bar sizes; with color coding each entry is applied to
        the matching point. Default is None (no x error bars).
    yerr : array_like or list, optional
        The y error bar sizes, same convention. Default is None (no y error
        bars).
    c : array_like, optional
        The values used to color the error bars. If None, the error bars are
        drawn in a single `ax.errorbar` call without color coding.
    ax : matplotlib.axes.Axes, optional
        The axes to plot on. If None, uses the current axes.
    vmin : float, optional
        The lower bound of the data range the color mapping covers; `c.min()`
        when None.
    vmax : float, optional
        The upper bound of the data range the color mapping covers; `c.max()`
        when None.
    cmap : str or Colormap, optional
        The colormap used to map the 'c' values to colors; default is
        `plt.rcParams['image.cmap']`.
    norm : Normalize or str, optional
        The normalization mapping `c` to [0, 1]; a string names a matplotlib
        scale and gives the matching Normalize over [vmin, vmax] (for example
        'log'); default is a linear `plt.Normalize(vmin, vmax)`.
    with_colorbar : bool, optional
        Whether to display a colorbar next to the plot. Default is False.
    **kwargs : dict
        Additional arguments passed to `ax.errorbar`; a 'color' entry is
        overridden by the 'c' color coding.

    Returns
    -------
    matplotlib.container.ErrorbarContainer or tuple
        The errorbar container when `c` is None; otherwise `(ax, sm)`, where
        `sm` is the `ScalarMappable` carrying the color mapping.
    """
    if ax is None:
        ax = plt.gca()

    x = np.asarray(x)
    y = np.asarray(y)

    if c is None:
        return ax.errorbar(x, y, xerr=xerr, yerr=yerr, **kwargs)
    c = np.asarray(c)

    cmap = resolve_cmap(cmap)
    c_norm = _resolve_norm(norm, c, vmin, vmax)
    colors = cmap(c_norm(c))

    _pop_overridden_color(kwargs)
    _errorbar_colored(ax, x, y, xerr=xerr, yerr=yerr, colors=colors, kwargs=kwargs)

    # Create a ScalarMappable and an axes-level colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=c_norm)

    if with_colorbar:
        plt.colorbar(sm, ax=ax)

    return ax, sm


def plot_volcano(
    x_lst: list[np.ndarray],
    y: np.ndarray,
    *,
    method: str = "pearsonr",
    ax: matplotlib.axes.Axes | None = None,
    **kwargs,
) -> matplotlib.axes.Axes:
    """Plot a volcano plot of the correlation between each x and y.

    For every array in `x_lst`, the correlation with `y` is computed by
    `get_correlation_coefficients` with the chosen `method`; the statistic
    is scattered against -log10(p-value), with the x-axis fixed to [-1, 1]
    as expected for a correlation coefficient.

    Parameters
    ----------
    x_lst : list of array_like
        The variables whose correlation with y is tested.
    y : array_like
        The reference variable correlated against each entry of x_lst.
    method : str, optional
        The correlation method, one of 'pearsonr', 'spearmanr',
        'kendalltau'. Default is 'pearsonr'.
    ax : matplotlib.axes.Axes, optional
        The axes to plot on. If None, uses the current axes.
    **kwargs : dict
        Additional keyword arguments passed to `ax.scatter`.

    Returns
    -------
    matplotlib.axes.Axes
        The axes the volcano plot was drawn on.
    """
    if ax is None:
        ax = plt.gca()

    corr_dict: dict[str, list[Any]] = {"pvalue": [], "statistic": []}
    for x in x_lst:
        this_res = get_correlation_coefficients(x, y)[method]
        corr_dict["pvalue"].append(this_res.pvalue)
        corr_dict["statistic"].append(this_res.statistic)
    ax.scatter(corr_dict["statistic"], -np.log10(corr_dict["pvalue"]), **kwargs)
    ax.set_xlim(-1, 1)
    return ax


class _ConfusionTable(NamedTuple):
    """The counts of a confusion matrix and the probabilities derived from them."""

    cm: np.ndarray
    row_sum: np.ndarray
    col_sum: np.ndarray
    p_true_given_pred: np.ndarray
    p_pred_given_true: np.ndarray
    values: np.ndarray
    n_total: int


def _normalized_values(
    cm: np.ndarray,
    p_true_given_pred: np.ndarray,
    p_pred_given_true: np.ndarray,
    n_total: int,
    normalize: str | None,
) -> np.ndarray:
    """The displayed values: the counts, or the normalized view selected by `normalize`."""
    if normalize == "true":
        return p_pred_given_true
    if normalize == "pred":
        return p_true_given_pred
    if normalize == "all":
        return cm / n_total if n_total > 0 else np.zeros_like(cm, dtype=float)
    return cm.astype(float)


def _confusion_table(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str] | None, normalize: str | None
) -> tuple[_ConfusionTable, list[str]]:
    """Validate the inputs and build the count table; return it with the class names."""
    if normalize not in (None, "true", "pred", "all"):
        raise ValueError(f"normalize should be 'true', 'pred', 'all' or None, got {normalize!r}")
    if labels is not None and len(set(labels)) != len(labels):
        raise ValueError("labels should not contain duplicates")

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred should have the same length, got {y_true.size} and {y_pred.size}"
        )
    if y_true.size == 0:
        raise ValueError("y_true and y_pred should not be empty")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if labels is None:
        labels = [str(v) for v in unique_labels(y_true, y_pred)]

    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)
    n_total = int(cm.sum())
    # P(true | pred) and P(pred | true); 0 where the conditioning class never occurs
    p_true_given_pred = np.divide(
        cm, col_sum[None, :], out=np.zeros_like(cm, dtype=float), where=col_sum[None, :] > 0
    )
    p_pred_given_true = np.divide(
        cm, row_sum[:, None], out=np.zeros_like(cm, dtype=float), where=row_sum[:, None] > 0
    )
    values = _normalized_values(cm, p_true_given_pred, p_pred_given_true, n_total, normalize)
    table = _ConfusionTable(
        cm, row_sum, col_sum, p_true_given_pred, p_pred_given_true, values, n_total
    )
    return table, list(labels)


def _confusion_cell_text(
    table: _ConfusionTable,
    i: int,
    j: int,
    *,
    normalize: str | None,
    show_counts: bool,
    show_lift: bool,
) -> str:
    """The text of cell (i, j): the value, the count in parentheses, the lift line."""
    count = int(table.cm[i, j])
    if normalize is None:
        text = f"{count:d}"
    else:
        text = f"{table.values[i, j]:.2%}"
        if show_counts:
            text += f"\n({count:d})"
    if show_lift and table.row_sum[i] > 0 and table.col_sum[j] > 0:
        text += f"\nlift {table.n_total * count / (table.row_sum[i] * table.col_sum[j]):.2f}"
    return text


def _draw_confusion_cells(
    ax: matplotlib.axes.Axes,
    table: _ConfusionTable,
    *,
    normalize: str | None,
    vmax: float | None,
    show_counts: bool,
    show_lift: bool,
    show_conditionals: bool,
) -> None:
    """Write the text of every cell: light on dark cells, dark on light ones."""
    value_top = vmax if vmax is not None else (table.values.max() if table.values.size else 0.0)
    for i in range(table.cm.shape[0]):
        for j in range(table.cm.shape[1]):
            dark = table.values[i, j] > 0.5 * value_top
            ax.text(
                j,
                i,
                _confusion_cell_text(
                    table, i, j, normalize=normalize, show_counts=show_counts, show_lift=show_lift
                ),
                ha="center",
                va="center",
                color="white" if dark else "black",
            )
            if show_conditionals:
                # one row below the cell text: left P(true | pred), right P(pred | true)
                side_text: dict[str, Any] = {
                    "ha": "center",
                    "va": "center",
                    "fontsize": 7,
                    "color": "black",
                    "backgroundcolor": "khaki",
                }
                ax.text(j - 0.22, i + 0.34, f"{table.p_true_given_pred[i, j]:.1%}", **side_text)
                ax.text(j + 0.22, i + 0.34, f"{table.p_pred_given_true[i, j]:.1%}", **side_text)


def _confusion_tick_labels(
    labels: list[str], marginal: np.ndarray, n_total: int, show_marginals: bool
) -> list[str]:
    """The tick labels of one axis, with the class frequencies appended when asked for."""
    if not show_marginals or n_total == 0:
        return list(labels)
    return [f"{label} ({p:.1%})" for label, p in zip(labels, marginal / n_total)]


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    labels: list[str] | None = None,
    display_labels: list[str] | None = None,
    normalize: str | None = None,
    show_counts: bool = True,
    show_conditionals: bool = False,
    show_lift: bool = False,
    show_marginals: bool = False,
    cmap: str | matplotlib.colors.Colormap = "Blues",
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool = True,
    xlabel: str | None = "predicted",
    ylabel: str | None = "true",
    title: str | None = None,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    """Plot a confusion matrix as a heatmap.

    Rows follow y_true and columns y_pred. Each cell shows the raw count,
    or the normalized value when `normalize` is given (with the raw count
    in parentheses unless show_counts is False).

    Parameters
    ----------
    y_true : array-like
        True (or reference) class labels, shape (n_samples,).
    y_pred : array-like
        Predicted class labels, shape (n_samples,).
    labels : list, optional
        The class labels in the order of the matrix (sklearn's
        confusion_matrix `labels`): they fix the order and the label set,
        so a class that never occurs keeps a zero row and column. Default:
        the sorted unique labels of y_true and y_pred.
    display_labels : list of str, optional
        Names shown on the ticks, one per class in the order of `labels`.
        Default: the labels themselves.
    normalize : str or None, optional
        'true' normalizes every row (recall, P(pred | true)), 'pred'
        every column (precision, P(true | pred)), 'all' by the total
        (the joint probability); None keeps the raw counts.
    show_counts : bool, optional
        Add the raw count to the cell text when a normalization is shown.
    show_conditionals : bool, optional
        Add the two conditional probabilities P(true | pred) (bottom left
        of the cell) and P(pred | true) (bottom right) as small side texts
        in every cell (the agreement view of two classifiers).
    show_lift : bool, optional
        Add the lift P(true, pred) / (P(true) P(pred)) to the cell text.
    show_marginals : bool, optional
        Append the class frequencies of y_pred (x ticks) and y_true
        (y ticks) to the tick labels.
    cmap : str or Colormap, optional
        Colormap of the heatmap.
    vmin, vmax : float, optional
        Color range; by default [0, max] of the displayed values.
    colorbar : bool, optional
        Draw a colorbar beside the axes.
    xlabel, ylabel : str or None, optional
        Axis labels (default 'predicted' and 'true'); None leaves the
        current label untouched.
    title : str or None, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; the current axes when None.

    Returns
    -------
    matplotlib.axes.Axes
        The axes holding the heatmap.

    Raises
    ------
    ValueError
        If normalize is not one of 'true', 'pred', 'all' or None, if
        labels contain duplicates, if display_labels does not have one
        entry per class, or if y_true and y_pred are empty or differ in
        length.
    """
    table, labels = _confusion_table(y_true, y_pred, labels, normalize)
    if display_labels is not None:
        if len(display_labels) != len(labels):
            raise ValueError(
                f"display_labels should have one entry per class ({len(labels)}), got {len(display_labels)}"
            )
        labels = [str(v) for v in display_labels]

    if ax is None:
        ax = plt.gca()
    image = ax.imshow(table.values, cmap=resolve_cmap(cmap), vmin=vmin, vmax=vmax, aspect="equal")

    n = table.cm.shape[0]
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(_confusion_tick_labels(labels, table.col_sum, table.n_total, show_marginals))
    ax.set_yticklabels(_confusion_tick_labels(labels, table.row_sum, table.n_total, show_marginals))
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    _draw_confusion_cells(
        ax,
        table,
        normalize=normalize,
        vmax=vmax,
        show_counts=show_counts,
        show_lift=show_lift,
        show_conditionals=show_conditionals,
    )

    if colorbar:
        plt.colorbar(image, ax=ax)

    return ax
