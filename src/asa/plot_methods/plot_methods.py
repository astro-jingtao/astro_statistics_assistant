"""Plotting functions: binned trends, scatter plots, corner plots, contours, heatmaps, error bars, volcano plots, and confusion matrices."""

from __future__ import annotations

from typing import Any, NamedTuple, cast

import matplotlib.axes
import matplotlib.cm
import matplotlib.collections
import matplotlib.colors
import matplotlib.container
import matplotlib.contour
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import confusion_matrix
from statsmodels.stats.weightstats import DescrStatsW

from asa.Bcorner import corner, hist2d, quantile
from asa.binning_methods import bin_1d, bin_2d
from asa.correlation_methods import get_correlation_coefficients
from asa.loess2d import loess_2d_map
from asa.plot_methods.plot_utils import ColorCycler, Jitter, jitter_data, prepare_data, resolve_cmap
from asa.utils import auto_set_range, flag_bad, set_default_kwargs

TREND_QUANTILE_ALIASES = ["q", "quantile", "percentile"]
TREND_STD_ALIASES = ["s", "sigma", "std"]
TREND_IQR_ALIASES = ["iqr", "interquartile"]
TREND_STD_MEAN_ALIASES = ["std_mean"]
TREMD_STD_MEDIAN_ALIASES = ["std_median"]

# canonical interval method -> (accepted aliases, default args)
_TREND_INTERVAL_METHODS: dict[str, tuple[list[str], Any]] = {
    "quantile": (TREND_QUANTILE_ALIASES, (0.16, 0.84)),
    "std": (TREND_STD_ALIASES, 1),
    "iqr": (TREND_IQR_ALIASES, (0.25, 0.75, 1.5)),
    "std_mean": (TREND_STD_MEAN_ALIASES, 1),
    "std_median": (TREMD_STD_MEDIAN_ALIASES, 1),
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
    """bin_1d x-statistic keys for x_method ('center' bins, or the per-bin
    mean / median)."""
    x_statistic = {"center": None, "median": ["median"], "mean": ["mean"]}.get(x_method)
    if x_statistic is None and x_method != "center":
        raise ValueError(f"x_method {x_method} is not supported")
    return x_statistic


def _trend_y_statistic(y_method: str | None, yerr_method: str | None) -> list[str]:
    """bin_1d y-statistic keys for y_method (none when y_method is None,
    which is incompatible with a std-based yerr_method)."""
    if y_method is None:
        if yerr_method in TREND_STD_ALIASES:
            raise ValueError("yerr_method is set as sigma, but y_method is None")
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
    """
    Plot the trend line between two variables with options for error bars and shadowed intervals.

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

    is_x_interval: bool, optional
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
    y_statistic_keys = _trend_y_statistic(y_method, yerr_method)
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
    """Draw the per-bin trend line (when y_bin exists) and its y error bars;
    without y_bin the error bars hang on the interval midpoints."""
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
        yerr = (_y_bin - yerr_low, yerr_up - _y_bin)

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
    """Draw the filled band between the fbetween bounds, treating bins with
    bad bounds as fbetween_bad_policy says: 'omit' hands them to fill_between
    as they are, 'skip' drops them, 'zero' sets them to zero."""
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
    """Canonical name of a trend interval method alias; ValueError for an
    unsupported name."""
    try:
        return _TREND_INTERVAL_BY_ALIAS[method][0]
    except KeyError:
        raise ValueError(f"{method} is not supported") from None


def _trend_get_y_statistic(method: str | None, args: Any) -> tuple[list[str], Any]:
    """Translate a trend interval method name (quantile/std/iqr/std_mean/std_median aliases) and its args into the list of `bin_1d` y-statistic keys, filling in default args when `args` is None; return (y_statistic, args)."""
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
    """Return per-bin (lower, upper) interval bounds from the binned `statistic` dict: quantiles directly, std/std_mean/std_median as y_bin +/- args * std, and iqr as the q_low/q_up quantile fences extended by m * IQR."""

    # y_bin is needed for TREND_STD_ALIASES, TREND_STD_MEAN_ALIASES, and TREMD_STD_MEDIAN_ALIASES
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
    """Plot a trend as per-bin segments (`is_x_interval=True` mode of `plot_trend`): a horizontal line per x bin, per-bin x and y error bars, and a per-bin filled band between the fbetween bounds, skipping bins with bad values individually."""
    _interval_segments(ax, bins, plot_kwargs)
    if yerr_method is not None:
        _interval_errorbars(ax, bins, yerr_method, yerr_args, errorbar_kwargs)
    if fbetween_method is not None:
        _interval_bands(ax, bins, fbetween_method, fbetween_args, fbetween_kwargs)


def _interval_segments(
    ax: matplotlib.axes.Axes, bins: _TrendBins, plot_kwargs: dict[str, Any] | None
) -> None:
    """One horizontal segment per x bin at the trend value (bins with a bad
    value are skipped)."""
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
    """One error bar per bin spanning the bin in x and the yerr interval in
    y (bins with any bad value are skipped); without a trend value nothing
    is drawn and a warning is printed."""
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
    """One filled band per x bin between the fbetween bounds (bins with a
    bad bound are skipped)."""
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
    """Resolve the 'c' alias of color (popped from kwargs): an explicit color
    wins over c, with a notice."""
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
    """Return (z, has_z, is_z_kde): a missing z becomes ones (color-coding
    only when a KDE is asked for); a provided z turns the KDE off with a
    notice."""
    if z is None:
        return np.ones_like(x), is_z_kde, is_z_kde
    if is_z_kde:
        print("Warning: is_z_kde is ignored when z is provided")
    return z, True, False


def _in_range_mask(x: np.ndarray, y: np.ndarray, range: list) -> np.ndarray:
    """Bool mask of the samples whose (x, y) lies inside range = [[x_min,
    x_max], [y_min, y_max]]."""
    return (x >= range[0][0]) & (x <= range[0][1]) & (y >= range[1][0]) & (y <= range[1][1])


def _mask_samples(values: list, mask: np.ndarray) -> list[Any]:
    """Apply a sample mask to every array of values (None kept): 1D arrays
    along their axis, (2, N) error arrays along their columns (the plain
    `arr[:, mask]` would not accept a 1D array)."""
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
    """
    KDE for z is inspired by the plots of Yunning Zhao (赵韵宁).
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


def plot_corner(
    xs: np.ndarray,
    *,
    bins: int | np.ndarray = 20,
    range: Any = None,
    weights: np.ndarray | None = None,
    color: str = "k",
    hist_bin_factor: float = 1,
    kde_smooth: bool = False,
    kde_smooth1d: bool = False,
    smooth: float | None = None,
    smooth1d: float | None = None,
    labels: list[str] | None = None,
    label_kwargs: dict[str, Any] | None = None,
    show_titles: bool = False,
    title_fmt: str = ".2f",
    title_kwargs: dict[str, Any] | None = None,
    truths: list | None = None,
    truth_color: str = "#4682b4",
    scale_hist: bool = False,
    quantiles: list[float] | None = None,
    verbose: bool = False,
    fig: matplotlib.figure.Figure | None = None,
    max_n_ticks: int = 5,
    top_ticks: bool = False,
    use_math_text: bool = False,
    reverse: bool = False,
    hist_kwargs: dict[str, Any] | None = None,
    plot_add: Any = None,
    plot_add_1d: Any = None,
    dpi: int | None = None,
    **hist2d_kwargs,
) -> Any:
    """
    The wrapper of ``Bcorner.corner``.

    Make a *sick* corner plot showing the projections of a data set in a
    multi-dimensional space. kwargs are passed to hist2d() or used for
    `matplotlib` styling.

    Parameters
    ----------
    xs : array_like[nsamples, ndim]
        The samples. This should be a 1- or 2-dimensional array. For a 1-D
        array this results in a simple histogram. For a 2-D array, the zeroth
        axis is the list of samples and the next axis are the dimensions of
        the space.

    bins : int or array_like[ndim,]
        The number of bins to use in histograms, either as a fixed value for
        all dimensions, or as a list of integers for each dimension.

    weights : array_like[nsamples,]
        The weight of each sample. If `None` (default), samples are given
        equal weight.

    color : str
        A ``matplotlib`` style color for all histograms.

    hist_bin_factor : float or array_like[ndim,]
        This is a factor (or list of factors, one for each dimension) that
        will multiply the bin specifications when making the 1-D histograms.
        This is generally used to increase the number of bins in the 1-D plots
        to provide more resolution.

    smooth, smooth1d : float
       The standard deviation for Gaussian kernel passed to
       `scipy.ndimage.gaussian_filter` to smooth the 2-D and 1-D histograms
       respectively. If `None` (default), no smoothing is applied.

    kde_smooth : bool
        If True, each 2-D panel density is estimated with `scipy.stats.gaussian_kde` evaluated on the bin grid instead of the binned histogram; cannot be combined with `smooth`.

    kde_smooth1d : bool
        If True, each 1-D histogram is drawn as a `gaussian_kde` curve evaluated at the bin centers instead of a stepped histogram; cannot be combined with `smooth1d`.

    labels : iterable (ndim,)
        A list of names for the dimensions. If a ``xs`` is a
        ``pandas.DataFrame``, labels will default to column names.

    label_kwargs : dict
        Any extra keyword arguments to send to the `set_xlabel` and
        `set_ylabel` methods.

    show_titles : bool
        Displays a title above each 1-D histogram showing the 0.5 quantile
        with the upper and lower errors supplied by the quantiles argument.

    title_fmt : string
        The format string for the quantiles given in titles. If you explicitly
        set ``show_titles=True`` and ``title_fmt=None``, the labels will be
        shown as the titles. (default: ``.2f``)

    title_kwargs : dict
        Any extra keyword arguments to send to the `set_title` command.

    range : iterable (ndim,)
        A list where each element is either a length 2 tuple containing
        lower and upper bounds or a float in range (0., 1.)
        giving the fraction of samples to include in bounds, e.g.,
        [(0.,10.), (1.,5), 0.999, etc.].
        If a fraction, the bounds are chosen to be equal-tailed.

    truths : iterable (ndim,)
        A list of reference values to indicate on the plots.  Individual
        values can be omitted by using ``None``.

    truth_color : str
        A ``matplotlib`` style color for the ``truths`` makers.

    scale_hist : bool
        Should the 1-D histograms be scaled in such a way that the zero line
        is visible?

    quantiles : iterable
        A list of fractional quantiles to show on the 1-D histograms as
        vertical dashed lines.

    verbose : bool
        If true, print the values of the computed quantiles.

    plot_contours : bool
        Draw contours for dense regions of the plot.

    use_math_text : bool
        If true, then axis tick labels for very large or small exponents will
        be displayed as powers of 10 rather than using `e`.

    reverse : bool
        If true, plot the corner plot starting in the upper-right corner
        instead of the usual bottom-left corner

    max_n_ticks: int
        Maximum number of ticks to try to use

    top_ticks : bool
        If true, label the top ticks of each axis

    fig : matplotlib.Figure
        Overplot onto the provided figure object.

    hist_kwargs : dict
        Any extra keyword arguments to send to the 1-D histogram plots.

    dpi : int or None
        DPI passed to `matplotlib.pyplot.subplots` when creating a new figure; ignored if `fig` is provided.

    plot_add : Callable or None
        Optional callback `plot_add(y, x, ax=ax, i=i, j=j)` invoked before each off-diagonal panel is drawn, to overplot extra content on that `Axes`.

    plot_add_1d : Callable or None
        Optional callback `plot_add_1d(x, ax, i=i, bins=bins_1d, weights=weights, range=rng)` invoked before each 1-D histogram; a numeric return value is used as an additional y-max when scaling the diagonal axes.

    **hist2d_kwargs
        Any remaining keyword arguments are sent to `corner.hist2d` to generate
        the 2-D histogram plots.

    """
    # docstring should be copied from Bcorner.corner
    return corner(
        xs,
        bins=bins,
        range=range,
        weights=weights,
        color=color,
        hist_bin_factor=hist_bin_factor,
        kde_smooth=kde_smooth,
        kde_smooth1d=kde_smooth1d,
        smooth=smooth,
        smooth1d=smooth1d,
        labels=labels,
        label_kwargs=label_kwargs,
        show_titles=show_titles,
        title_fmt=title_fmt,
        title_kwargs=title_kwargs,
        truths=truths,
        truth_color=truth_color,
        scale_hist=scale_hist,
        quantiles=quantiles,
        verbose=verbose,
        fig=fig,
        max_n_ticks=max_n_ticks,
        top_ticks=top_ticks,
        use_math_text=use_math_text,
        reverse=reverse,
        hist_kwargs=hist_kwargs,
        plot_add=plot_add,
        plot_add_1d=plot_add_1d,
        dpi=dpi,
        **hist2d_kwargs,
    )


def plot_contour(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bins: int | np.ndarray = 20,
    range: Any = "auto",
    kde_smooth: bool = False,
    auto_p: list | None = None,
    weights: np.ndarray | None = None,
    levels: int | np.ndarray = 5,
    smooth: float | None = None,
    ax: matplotlib.axes.Axes | None = None,
    color: str | None = None,
    quiet: bool = False,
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
    """
    The wrapper of ``Bcorner.hist2d``.

    Plot a 2-D histogram of samples.

    Parameters
    ----------
    x : array_like[nsamples,]
       The samples.

    y : array_like[nsamples,]
       The samples.

    bins : int or array_like, optional
       The number of bins for the 2-D histogram, either a fixed value for
       both axes or [nx, ny]. Default is 20.

    range: array_like[2, 2] or string
       ([x_min, x_max], [y_min, y_max]), if not 'auto'
       The range is automatically determined according to quantile specified by auto_p, if 'auto'
       default: 'auto'

    kde_smooth : bool, optional
       If True, the panel density is estimated with `scipy.stats.gaussian_kde`
       evaluated on the bin grid instead of the binned histogram. Default is
       False.

    auto_p: array_like[2, 2] or string
       Used to generate range if range == 'auto'
       x_min = np.percentile(x, auto_p[0][0])
       x_max = np.percentile(x, auto_p[0][1])
       y_min = np.percentile(y, auto_p[1][0])
       y_max = np.percentile(y, auto_p[1][1])
       default: ([1, 99], [1, 99])

    weights : Optional[array_like[nsamples,]]
        An optional weight corresponding to each sample.

    levels : array_like
        The contour levels to draw.

    smooth : float
        The standard deviation of the Gaussian kernel used to smooth the
        density values. If ``None``, no smoothing is applied.

    ax : matplotlib.Axes
        A axes instance on which to add the 2-D histogram.

    color : str
        The color of the datapoints, density map, and contours.

    quiet : bool
        If true, suppress warnings for small datasets.

    plot_datapoints : bool
        Draw the individual data points.

    plot_density : bool
        Draw the density colormap.

    plot_contours : bool
        Draw the contours.

    no_fill_contours : bool
        Add no filling at all to the contours (unlike setting
        ``fill_contours=False``, which still adds a white fill at the densest
        points).

    fill_contours : bool
        Fill the contours.

    contour_kwargs : dict
        Any additional keyword arguments to pass to the `contour` method.

    contourf_kwargs : dict
        Any additional keyword arguments to pass to the `contourf` method.

    data_kwargs : dict
        Any additional keyword arguments to pass to the `plot` method when
        adding the individual data points.

    pcolor_kwargs : dict
        Any additional keyword arguments to pass to the `pcolor` method when
        adding the density colormap.
    """
    # docstring should be copied from Bcorner.hist2d
    if ax is None:
        ax = plt.gca()

    # TODO: label
    hist2d(
        x,
        y,
        bins=bins,
        range=range,
        kde_smooth=kde_smooth,
        auto_p=auto_p,
        weights=weights,
        levels=levels,
        smooth=smooth,
        ax=ax,
        color=color,
        quiet=quiet,
        plot_datapoints=plot_datapoints,
        plot_density=plot_density,
        plot_contours=plot_contours,
        no_fill_contours=no_fill_contours,
        fill_contours=fill_contours,
        contour_kwargs=contour_kwargs,
        contourf_kwargs=contourf_kwargs,
        data_kwargs=data_kwargs,
        pcolor_kwargs=pcolor_kwargs,
    )


def plot_heatmap(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    ax: matplotlib.axes.Axes | None = None,
    bins: int = 10,
    min_data: int = 0,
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
    """
    kind: 'pcolor' or 'contour'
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
        # cast: scalar q is accepted by Bcorner.quantile at runtime
        x_cen = quantile(x, q=cast(Any, 0.5), weights=weights)[0]
        y_cen = quantile(y, q=cast(Any, 0.5), weights=weights)[0]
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
    """The (x, y) error bars of the sample: the weighted std, the std of the
    mean, or the distances from the center to the weighted quantiles."""
    if error_type == "std":
        return weighted_stats.std[0], weighted_stats.std[1]
    if error_type == "std_mean":
        return weighted_stats.std_mean[0], weighted_stats.std_mean[1]
    if error_type == "quantile":
        if quantiles is None:
            quantiles = [0.16, 0.84]
        # cast: Bcorner.quantile returns ndarray for list q
        x_quant = cast(np.ndarray, quantile(x, q=quantiles, weights=weights)).reshape(-1, 1)
        y_quant = cast(np.ndarray, quantile(y, q=quantiles, weights=weights)).reshape(-1, 1)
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
    """
    The function to summarize a sample to a point and then plot it

    Parameters
    ----------
    x : array-like
        The x-coordinates of the sample.
    y : array-like
        The y-coordinates of the sample.
    ax : matplotlib.axes.Axes, optional
        The axes on which to plot the summarized point. If not provided, the current axes will be used.
    weights : array-like, optional
        An array of weights associated with each data point. If not provided, all data points are assumed to have equal weight.
    ddof : int, optional
        The delta degrees of freedom used in the calculation of standard deviation. Default is 0.
    center_type : str, optional
        The method used to calculate the center point. Can be either 'mean' or 'median'. Default is 'mean'.
    error_type : str, optional
        The method used to calculate the error bars. Can be 'std', 'std_mean', or 'quantile'. Default is 'std'.
    quantiles : array-like, optional
        The quantiles used to calculate the error bars when error_type is 'quantile'. Default is None, which uses [0.16, 0.84].
    errorbar_kwargs : dict, optional
        Additional keyword arguments to be passed to the errorbar function.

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
    """Normalization mapping c to [0, 1]: None gives a linear Normalize
    over [vmin, vmax] (default: the c extrema), a str names a matplotlib
    scale and gives the matching Normalize over [vmin, vmax] (built the way
    ScalarMappable builds it), anything else is taken as the Normalize object."""
    vmin = c.min() if vmin is None else vmin
    vmax = c.max() if vmax is None else vmax
    if norm is None:
        return plt.Normalize(vmin=vmin, vmax=vmax)
    if isinstance(norm, str):
        # ScalarMappable validates the scale name and builds its Normalize
        # (cast: matplotlib types norm as Normalize | None but accepts a str)
        scale_norm = plt.cm.ScalarMappable(norm=cast(Any, norm)).norm
        scale_norm.vmin = vmin
        scale_norm.vmax = vmax
        return scale_norm
    return cast(matplotlib.colors.Normalize, norm)


def _pop_overridden_color(kwargs: dict[str, Any]) -> None:
    """Drop a 'color' entry from kwargs (with a notice when it was set): the
    c-based color coding wins."""
    if "color" in kwargs:
        if kwargs["color"] is not None:
            print(
                "Warning: color is provided in kwargs, but it will be overridden by the color coding based on 'c'."
            )
        kwargs.pop("color")


def _per_point_err(err: Any, n: int) -> list[Any]:
    """Per-point error bars for one ax.errorbar call per point: an asymmetric
    (2, N) array (matplotlib's convention) becomes a (2, 1) array per point,
    a 1D array its scalar entry, None a per-point None."""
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
    """One ax.errorbar call per point in its own color; a missing xerr or
    yerr becomes a per-point None, an asymmetric (2, N) array per-point
    [lower, upper] bars."""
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
    """
    Plot error bars with color coding based on a third variable 'c'.

    Parameters
    ----------
    x : array-like
        The x-coordinates.
    y : array-like
        The y-coordinates.
    xerr, yerr : array-like or list, optional
        The error bar sizes; with color coding each entry is applied to the
        matching point. Default is None (no error bars).
    c : array-like, optional
        The values used to color the error bars. If None, the error bars are
        drawn in a single `ax.errorbar` call without color coding.
    ax : matplotlib.axes.Axes, optional
        The axes to plot on. If None, uses the current axes.
    vmin, vmax : float, optional
        The data range the color mapping covers; default to `c.min()` and
        `c.max()`.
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
    """
    Plot a volcano plot of the correlation between each x and y.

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
    ax : matplotlib.axes.Axes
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


# TODO: update it
def plot_confusion_matrix(
    y_A: np.ndarray,
    y_B: np.ndarray,
    *,
    labels: list[str] | None = None,
    cmap: str = "Blues",
    figsize: tuple[int, int] = (9, 6),
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.axes.Axes:
    """
    比较两种方法的一致性：混淆矩阵按总样本归一化，
    右侧给出四种条件概率。

    Parameters
    ----------
    y_A : array-like, shape (n_samples,)
        方法 A 给出的标签（当成“预测”）
    y_B : array-like, shape (n_samples,)
        方法 B 给出的标签（当成“真实”）
    labels : list of str, optional
        类别名称，默认 C0, C1, ...
    cmap : str, optional
        热力图 colormap
    figsize : tuple, optional
        画布大小
    ax : matplotlib.axes.Axes, optional
        画图的坐标轴；若为 None 则使用当前坐标轴

    Returns
    -------
    ax : matplotlib.axes.Axes
        画了混淆矩阵的坐标轴
    """
    if ax is None:
        ax = plt.gca()

    cm = confusion_matrix(y_B, y_A)  # 以 B 为“行”，A 为“列”
    cm_joint = cm.astype(float) / cm.sum()  # 总样本归一化

    n = cm.shape[0]
    if labels is None:
        labels = [f"C{i}" for i in range(n)]

    # 1. 热力图
    ax.imshow(cm_joint, cmap=cmap, aspect="auto")

    # 计算行列求和百分比
    col_sum = cm_joint.sum(axis=0)  # 每列求和
    row_sum = cm_joint.sum(axis=1)  # 每行求和

    # 构造带求和百分比的 ticklabels
    xticklabels = [f"{labels[j]} ({col_sum[j]:.1%})" for j in range(n)]
    yticklabels = [f"{labels[i]} ({row_sum[i]:.1%})" for i in range(n)]

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(xticklabels)
    ax.set_yticklabels(yticklabels)
    ax.set_xlabel("TAG")
    ax.set_ylabel("FAVOR")
    ax.set_title("Joint probability P(B, A)  (sum = 1)")

    offset = 0.2

    for i in range(n):
        for j in range(n):
            p_enhance = cm_joint[i, j] / (col_sum[j] * row_sum[i])
            p_c_x = cm_joint[i, j] / col_sum[j]
            p_c_y = cm_joint[i, j] / row_sum[i]

            ax.text(
                j,
                i,
                f"{cm_joint[i, j]:.2%} \n ({p_enhance:.3f})",
                ha="center",
                va="center",
                color="black",
                backgroundcolor="white",
            )

            ax.text(
                j - offset,
                i,
                f"{p_c_x:.2%}",
                ha="center",
                va="center",
                color="black",
                backgroundcolor="yellow",
            )

            ax.text(
                j,
                i + offset,
                f"{p_c_y:.2%}",
                ha="center",
                va="center",
                color="black",
                backgroundcolor="yellow",
            )

    plt.tight_layout()
    return ax
