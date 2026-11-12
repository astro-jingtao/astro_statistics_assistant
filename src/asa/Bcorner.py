# This file derives from corner.py (https://github.com/dfm/corner.py).
#
# Copyright (c) 2013-2022, Dan Foreman-Mackey
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
"""Corner plot and 2-D density visualization tools for multi-dimensional sample (e.g. posterior) distributions.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import logging
from typing import Any, cast

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, colorConverter
from matplotlib.figure import Figure
import matplotlib.pyplot as pl
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter
import numpy as np

from asa.utils import auto_set_range, deduplicate, flag_bad

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    gaussian_filter = None

from scipy.stats import gaussian_kde

__all__ = ["corner", "hist2d", "quantile"]

logger = logging.getLogger(__name__)


def corner(xs: Any,
           bins: Any = 20,
           range: list | str | None = None,
           weights: np.ndarray | None = None,
           color: str = "k",
           hist_bin_factor: Any = 1,
           kde_smooth: bool = False,
           kde_smooth1d: bool = False,
           smooth: float | None = None,
           smooth1d: float | None = None,
           labels: list | None = None,
           label_kwargs: dict[str, Any] | None = None,
           show_titles: bool = False,
           title_fmt: str | None = ".2f",
           title_kwargs: dict[str, Any] | None = None,
           truths: list | None = None,
           truth_color: str = "#4682b4",
           scale_hist: bool = False,
           quantiles: list | None = None,
           verbose: bool = False,
           fig: Figure | None = None,
           max_n_ticks: int = 5,
           top_ticks: bool = False,
           use_math_text: bool = False,
           reverse: bool = False,
           hist_kwargs: dict[str, Any] | None = None,
           plot_add: Callable | None = None,
           plot_add_1d: Callable | None = None,
           dpi: int | None = None,
           **hist2d_kwargs) -> Figure:
    """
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

    dpi : int or None
        DPI passed to `matplotlib.pyplot.subplots` when creating a new figure; ignored if `fig` is provided.

    hist_kwargs : dict
        Any extra keyword arguments to send to the 1-D histogram plots.

    plot_add : Callable or None
        Optional callback `plot_add(y, x, ax=ax, i=i, j=j)` invoked before each off-diagonal panel is drawn, to overplot extra content on that `Axes`.

    plot_add_1d : Callable or None
        Optional callback `plot_add_1d(x, ax, i=i, bins=bins_1d, weights=weights, range=rng)` invoked before each 1-D histogram; a numeric return value is used as an additional y-max when scaling the diagonal axes.

    **hist2d_kwargs
        Any remaining keyword arguments are sent to `corner.hist2d` to generate
        the 2-D histogram plots.

    """

    if quantiles is None:
        quantiles = []
    if title_kwargs is None:
        title_kwargs = {}
    if label_kwargs is None:
        label_kwargs = {}

    # Try filling in labels from pandas.DataFrame columns.
    if labels is None:
        with suppress(AttributeError):
            labels = xs.columns

    # Deal with 1D sample lists.
    xs = np.atleast_1d(xs)
    if len(xs.shape) == 1:
        xs = np.atleast_2d(xs)
    else:
        assert len(xs.shape) == 2, "The input sample array must be 1- or 2-D."
        xs = xs.T
    assert xs.shape[0] <= xs.shape[
        1], "I don't believe that you want more " "dimensions than samples!"
    xs_good = ~flag_bad(xs)

    # Parse the weight array.
    if weights is not None:
        weights = np.asarray(weights)
        if weights.ndim != 1:
            raise ValueError("Weights must be 1-D")
        if xs.shape[1] != weights.shape[0]:
            raise ValueError("Lengths of weights must match number of samples")

    # Parse the parameter ranges.
    if range is None:
        if "extents" in hist2d_kwargs:
            logger.warning("Deprecated keyword argument 'extents'. "
                           "Use 'range' instead.")
            range = hist2d_kwargs.pop("extents")
        else:
            range = [[x[x_good].min(), x[x_good].max()]
                     for x, x_good in zip(xs, xs_good)]
            # Check for parameters that never change.
            m = np.array([e[0] == e[1] for e in range], dtype=bool)
            if np.any(m):
                raise ValueError(
                    ("It looks like the parameter(s) in "
                     "column(s) {} have no dynamic range. "
                     "Please provide a `range` argument.").format(", ".join(
                         map("{}".format,
                             np.arange(len(m))[m]))))
    elif range == 'auto':
        range = [[np.percentile(x[x_good], 1),
                  np.percentile(x[x_good], 99)]
                 for x, x_good in zip(xs, xs_good)]
        # Check for parameters that never change.
        m = np.array([e[0] == e[1] for e in range], dtype=bool)
        if np.any(m):
            raise ValueError(
                ("It looks like the parameter(s) in "
                 "column(s) {} have no dynamic range. "
                 "Please provide a `range` argument.").format(", ".join(
                     map("{}".format,
                         np.arange(len(m))[m]))))
    else:
        # If any of the extents are percentiles, convert them to ranges.
        # Also make sure it's a normal list.
        range = list(range)
        for i, _ in enumerate(range):
            # a scalar entry is a symmetric quantile width, not a (low, high) pair
            if np.isscalar(range[i]):
                q = [0.5 - 0.5 * range[i], 0.5 + 0.5 * range[i]]
                range[i] = quantile(xs[i], q, weights=weights)

    if len(range) != xs.shape[0]:
        raise ValueError("Dimension mismatch between samples and range")

    # Parse the bin specifications.
    try:
        bins = [int(bins) for _ in range]
    except TypeError:
        if len(bins) != len(range):
            raise ValueError(
                "Dimension mismatch between bins and range") from None
    try:
        hist_bin_factor = [float(hist_bin_factor) for _ in range]
    except TypeError:
        if len(hist_bin_factor) != len(range):
            raise ValueError("Dimension mismatch between hist_bin_factor and "
                             "range") from None

    # Some magic numbers for pretty axis layout.
    K = len(xs)
    factor = 2.0  # size of one side of one panel
    if reverse:
        lbdim = 0.2 * factor  # size of left/bottom margin
        trdim = 0.5 * factor  # size of top/right margin
    else:
        lbdim = 0.5 * factor  # size of left/bottom margin
        trdim = 0.2 * factor  # size of top/right margin
    whspace = 0.05  # w/hspace size
    plotdim = factor * K + factor * (K - 1.) * whspace
    dim = lbdim + plotdim + trdim

    # Create a new figure if one wasn't provided.
    if fig is None:
        fig, axes = pl.subplots(K, K, figsize=(dim, dim), dpi=dpi)
        # Normalize to a (K, K) array; pl.subplots returns a bare Axes
        # when K == 1.
        axes = np.array(axes).reshape((K, K))
    else:
        try:
            axes = np.array(fig.axes).reshape((K, K))
        except Exception as err:
            raise ValueError(f"Provided figure has {len(fig.axes)} axes, but data has "
                             f"dimensions K={K}") from err

    # Format the figure.
    lb = lbdim / dim
    tr = (lbdim + plotdim) / dim
    fig.subplots_adjust(left=lb,
                        bottom=lb,
                        right=tr,
                        top=tr,
                        wspace=whspace,
                        hspace=whspace)

    # Set up the default histogram keywords.
    if hist_kwargs is None:
        hist_kwargs = {}
    hist_kwargs["color"] = hist_kwargs.get("color", color)

    if kde_smooth1d and smooth1d is not None:
        raise ValueError(
            "kde_smooth1d and smooth1d cannot be set at the same time")

    NO_1D_SMOOTH = (smooth1d is None) and (not kde_smooth1d)

    if NO_1D_SMOOTH:
        hist_kwargs["histtype"] = hist_kwargs.get("histtype", "step")

    for i, x_col in enumerate(xs):
        x_good = xs_good[i]

        # Deal with masked arrays.
        if hasattr(x_col, "compressed"):
            x = x_col[x_good].compressed()
        else:
            x = x_col

        if reverse:
            ax = axes[K - i - 1, K - i - 1]
        else:
            ax = axes[i, i]
        # Plot the histograms.

        if NO_1D_SMOOTH:
            bins_1d = int(max(1, np.round(hist_bin_factor[i] * bins[i])))
            if plot_add_1d is not None:
                maxn_add = plot_add_1d(x,
                                       ax,
                                       i=i,
                                       bins=bins_1d,
                                       weights=weights,
                                       range=np.sort(range[i]))
            n, _, _ = ax.hist(x[x_good],
                              bins=bins_1d,
                              weights=weights,
                              range=np.sort(range[i]),
                              density=True,
                              **hist_kwargs)
        else:
            n, b = np.histogram(x[x_good],
                                bins=bins[i],
                                weights=weights,
                                density=True,
                                range=cast('tuple[float, float]',
                                           np.sort(range[i])))
            if kde_smooth1d:
                if weights is None:
                    kernel = gaussian_kde(x[x_good])
                else:
                    kernel = gaussian_kde(x[x_good], weights=weights[x_good])
                n = kernel((b[:-1] + b[1:]) / 2)

            else:
                if gaussian_filter is None:
                    raise ImportError("Please install scipy for smoothing")
                n = gaussian_filter(n, smooth1d)
            x0 = np.array(list(zip(b[:-1], b[1:]))).flatten()
            y0 = np.array(list(zip(n, n))).flatten()
            if plot_add_1d is not None:
                bins_1d = int(max(1, np.round(hist_bin_factor[i] * bins[i])))
                maxn_add = plot_add_1d(x,
                                       ax,
                                       i=i,
                                       bins=bins_1d,
                                       weights=weights,
                                       range=np.sort(range[i]))
            ax.plot(x0, y0, **hist_kwargs)

        if truths is not None and truths[i] is not None:
            ax.axvline(truths[i], color=truth_color)

        # Plot quantiles if wanted.
        if len(quantiles) > 0:
            qvalues = quantile(x, quantiles, weights=weights)
            for q in qvalues:
                ax.axvline(q, ls="dashed", color=color)

            if verbose:
                print("Quantiles:")
                print(list(zip(quantiles, qvalues)))

        if show_titles:
            title = None
            if title_fmt is not None:
                # Compute the quantiles for the title. This might redo
                # unneeded computation but who cares.
                q_16, q_50, q_84 = quantile(x, [0.16, 0.5, 0.84],
                                            weights=weights)
                q_m, q_p = q_50 - q_16, q_84 - q_50

                # Format the quantile display.
                fmt = f"{{0:{title_fmt}}}".format
                title = r"${{{0}}}_{{-{1}}}^{{+{2}}}$"
                title = title.format(fmt(q_50), fmt(q_m), fmt(q_p))

                # Add in the column name if it's given.
                if labels is not None:
                    title = f"{labels[i]} = {title}"

            elif labels is not None:
                title = f"{labels[i]}"

            if title is not None:
                if reverse:
                    ax.set_xlabel(title, **title_kwargs)
                else:
                    ax.set_title(title, **title_kwargs)

        # Set up the axes.
        ax.set_xlim(range[i])
        try:
            maxn = max(np.max(n), maxn_add)
        except Exception:
            maxn = np.max(n)
        if scale_hist:
            ax.set_ylim(-0.1 * maxn, 1.1 * maxn)
        else:
            ax.set_ylim(0, 1.1 * maxn)
        ax.set_yticklabels([])
        if max_n_ticks == 0:
            ax.xaxis.set_major_locator(NullLocator())
            ax.yaxis.set_major_locator(NullLocator())
        else:
            ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks, prune="lower"))
            ax.yaxis.set_major_locator(NullLocator())

        if i < K - 1:
            if top_ticks:
                ax.xaxis.set_ticks_position("top")
                [ticklabel.set_rotation(45) for ticklabel in ax.get_xticklabels()]
            else:
                ax.set_xticklabels([])
        else:
            if reverse:
                ax.xaxis.tick_top()
            [ticklabel.set_rotation(45) for ticklabel in ax.get_xticklabels()]
            if labels is not None:
                if reverse:
                    ax.set_title(labels[i], y=1.25, **label_kwargs)
                else:
                    ax.set_xlabel(labels[i], **label_kwargs)

            # use MathText for axes ticks
            ax.xaxis.set_major_formatter(
                ScalarFormatter(useMathText=use_math_text))

        for j, y_col in enumerate(xs):
            if reverse:
                ax = axes[K - i - 1, K - j - 1]
            else:
                ax = axes[i, j]
            if j > i:
                ax.set_frame_on(False)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            if j == i:
                continue

            # Deal with masked arrays.
            if hasattr(y_col, "compressed"):
                y = y_col.compressed()
            else:
                y = y_col

            if plot_add is not None:
                plot_add(y, x, ax=ax, i=i, j=j)

            hist2d(y,
                   x,
                   ax=ax,
                   range=[range[j], range[i]],
                   weights=weights,
                   kde_smooth=kde_smooth,
                   color=color,
                   smooth=smooth,
                   bins=[bins[j], bins[i]],
                   **hist2d_kwargs)

            if truths is not None:
                if truths[i] is not None and truths[j] is not None:
                    ax.plot(truths[j], truths[i], "s", color=truth_color)
                if truths[j] is not None:
                    ax.axvline(truths[j], color=truth_color)
                if truths[i] is not None:
                    ax.axhline(truths[i], color=truth_color)

            if max_n_ticks == 0:
                ax.xaxis.set_major_locator(NullLocator())
                ax.yaxis.set_major_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(
                    MaxNLocator(max_n_ticks, prune="lower"))
                ax.yaxis.set_major_locator(
                    MaxNLocator(max_n_ticks, prune="lower"))

            if i < K - 1:
                ax.set_xticklabels([])
            else:
                if reverse:
                    ax.xaxis.tick_top()
                [ticklabel.set_rotation(45) for ticklabel in ax.get_xticklabels()]
                if labels is not None:
                    ax.set_xlabel(labels[j], **label_kwargs)
                    if reverse:
                        ax.xaxis.set_label_coords(0.5, 1.4)
                    else:
                        ax.xaxis.set_label_coords(0.5, -0.3)

                # use MathText for axes ticks
                ax.xaxis.set_major_formatter(
                    ScalarFormatter(useMathText=use_math_text))

            if j > 0:
                ax.set_yticklabels([])
            else:
                if reverse:
                    ax.yaxis.tick_right()
                [ticklabel.set_rotation(45) for ticklabel in ax.get_yticklabels()]
                if labels is not None:
                    if reverse:
                        ax.set_ylabel(labels[i], rotation=-90, **label_kwargs)
                        ax.yaxis.set_label_coords(1.3, 0.5)
                    else:
                        ax.set_ylabel(labels[i], **label_kwargs)
                        ax.yaxis.set_label_coords(-0.3, 0.5)

                # use MathText for axes ticks
                ax.yaxis.set_major_formatter(
                    ScalarFormatter(useMathText=use_math_text))

    return fig


def quantile(x: np.ndarray,
             q: Any,
             weights: Any = None,
             N_min: int = 2) -> np.ndarray | list:
    """
    Compute sample quantiles with support for weighted samples.

    Note
    ----
    When ``weights`` is ``None``, this method simply calls numpy's percentile
    function with the values of ``q`` multiplied by 100.

    Parameters
    ----------
    x : array_like[nsamples,]
       The samples.

    q : array_like[nquantiles,]
       The list of quantiles to compute. These should all be in the range
       ``[0, 1]``.

    weights : Optional[array_like[nsamples,]]
        An optional weight corresponding to each sample. 
    
    N_min : int
        The minimum number of samples required in an output bin. If there are
        not enough samples, the bin will be returned as `nan`. 

    Returns
    -------
    quantiles : array_like[nquantiles,]
        The sample quantiles computed at ``q``.

    Raises
    ------
    ValueError
        For invalid quantiles; ``q`` not in ``[0, 1]`` or dimension mismatch
        between ``x`` and ``weights``.

    """
    x = np.asarray(x)

    x_bad = flag_bad(x)
    x = x[~x_bad]

    x = np.atleast_1d(x)
    q = np.atleast_1d(q)

    if x.size < N_min:
        return np.nan + np.zeros(q.shape)

    if np.any(q < 0.0) or np.any(q > 1.0):
        raise ValueError("Quantiles must be between 0 and 1")

    # There are many methods to calculate percentile
    # https://numpy.org/doc/stable/reference/generated/numpy.percentile.htm
    # TODO: The better way is to use the native weights support of np.percentil in numpy 2.0.0
    # But now we use the following method
    if weights is None:
        return np.percentile(x, list(100.0 * q))
    weights = np.atleast_1d(weights).astype(float)
    if len(x) != len(weights):
        raise ValueError("Dimension mismatch: len(weights) != len(x)")
    idx = np.argsort(x)
    sw = weights[idx]
    cdf = np.cumsum(sw)[:-1]
    cdf /= cdf[-1]
    cdf = np.append(0, cdf)
    return np.interp(q, cdf, x[idx]).tolist()


# TODO: reject to do KDE when sample size is too large
def hist2d(x: np.ndarray,
           y: np.ndarray,
           bins: Any = 20,
           range: list | str | None = 'auto',
           kde_smooth: bool = False,
           auto_p: list | None = None,
           weights: np.ndarray | None = None,
           levels: Any = 5,
           smooth: float | None = None,
           ax: Axes | None = None,
           color: str | tuple | None = None,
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
           **kwargs) -> None:
    """
    Plot a 2-D histogram of samples.

    Parameters
    ----------
    x : array_like[nsamples,]
       The samples.

    y : array_like[nsamples,]
       The samples.

    bins : int or array_like
        Bin specification passed to `numpy.histogram2d`: an int for equal-sized bins in both dimensions, or a `[nx, ny]` sequence of per-axis bin counts/edges; with `kde_smooth` it only defines the evaluation grid.

    range: array_like[2, 2] or string
       ([x_min, x_max], [y_min, y_max]), if not 'auto'
       The range is automatically determined according to quantile specified by auto_p, if 'auto'
       default: 'auto'

    kde_smooth : bool
        If True, the 2-D density is estimated with `scipy.stats.gaussian_kde` evaluated on the bin-center grid instead of the binned histogram; cannot be combined with `smooth`.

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

    **kwargs
        Additional keyword arguments, accepted for compatibility (e.g. extra keywords forwarded from `corner`) but currently unused.

    """
    x = np.asarray(x)
    y = np.asarray(y)

    if weights is not None:
        weights = np.asarray(weights)
        if len(x) != len(weights):
            raise ValueError("Dimension mismatch: len(weights) != len(x)")

    bad = flag_bad(x) | flag_bad(y)
    x = x[~bad]
    y = y[~bad]
    if weights is not None:
        weights = weights[~bad]

    if kde_smooth and (smooth is not None):
        raise ValueError(
            "kde_smooth and smooth cannot be set at the same time")

    if ax is None:
        ax = pl.gca()

    range = auto_set_range(x, y, _range=range, auto_p=auto_p)

    # Set up the default plotting arguments.
    if color is None:
        color = "k"

    # "sigma" contour levels
    if isinstance(levels, int):
        levels = 1.0 - np.exp(-0.5 * np.linspace(0.5, 2.5, levels)**2)
    else:
        levels = np.asarray(levels)

    # This is the color map for the density plot, over-plotted to indicate the
    # density of the points near the center.
    density_cmap = LinearSegmentedColormap.from_list("density_cmap",
                                                     [color, (1, 1, 1, 0)])

    # This color map is used to hide the points at the high density areas.
    white_cmap = LinearSegmentedColormap.from_list("white_cmap", [(1, 1, 1),
                                                                  (1, 1, 1)],
                                                   N=2)

    # This "color map" is the list of colors for the contour levels if the
    # contours are filled.
    rgba_color: Any = colorConverter.to_rgba(color)
    contour_cmap = [list(rgba_color) for level in levels] + [rgba_color]
    for i, _l in enumerate(levels):
        contour_cmap[i][-1] *= float(i) / (len(levels) + 1)

    # TODO: early check dynamic range
    # raise ValueError("It looks like at least one of your sample columns "
    #                  "have no dynamic range. You could try using the "
    #                  "'range' argument."

    # We'll make the 2D histogram to directly estimate the density.
    H, X, Y = np.histogram2d(x.flatten(),
                             y.flatten(),
                             bins=bins,
                             range=list(map(np.sort, range)),
                             weights=weights)

    # Compute the bin centers.
    X1, Y1 = 0.5 * (X[1:] + X[:-1]), 0.5 * (Y[1:] + Y[:-1])

    # If use KDE, we do not need np.histogram2d in principle
    # But no elegent implementation found for that
    # So we still use np.histogram2d
    # If anyone has a good idea, please let me know

    if kde_smooth:
        XX, YY = np.meshgrid(X1, Y1, indexing='xy')
        positions = np.vstack([XX.ravel(), YY.ravel()])
        values = np.vstack([x.flatten(), y.flatten()])
        kernel = gaussian_kde(values, weights=weights)
        H = np.reshape(kernel(positions).T, XX.shape).T

    if smooth is not None:
        if gaussian_filter is None:
            raise ImportError("Please install scipy for smoothing")
        H = gaussian_filter(H, smooth)

    if plot_contours or plot_density:
        # Compute the density levels.
        # Hflat = H.flatten()
        # inds = np.argsort(Hflat)[::-1]
        # Hflat = Hflat[inds]
        # sm = np.cumsum(Hflat)
        # sm /= sm[-1]
        # V = np.empty(len(levels))
        # for i, v0 in enumerate(levels):
        #     try:
        #         V[i] = Hflat[sm <= v0][-1]
        #     except Exception:
        #         V[i] = Hflat[0]

        # TODO: fix the stuck if we have more than 2 same V

        V = np.asarray(quantile(H.flatten(), 1 - levels, weights=H.flatten()))

        # make sure no same value in V
        V.sort()
        m = np.diff(V) == 0
        if np.any(m) and not quiet:
            logger.warning("Too few points to create valid contours")
        
        V = deduplicate(V, max_dx=np.max(H) - np.min(H))

        # while np.any(m):
        #     V[np.where(m)[0][0]] *= 1.0 - 1e-4
        #     m = np.diff(V) == 0
        # V.sort()

        # Extend the array for the sake of the contours at the plot edges.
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
        X2 = np.concatenate([
            X1[0] + np.array([-2, -1]) * np.diff(X1[:2]),
            X1,
            X1[-1] + np.array([1, 2]) * np.diff(X1[-2:]),
        ])
        Y2 = np.concatenate([
            Y1[0] + np.array([-2, -1]) * np.diff(Y1[:2]),
            Y1,
            Y1[-1] + np.array([1, 2]) * np.diff(Y1[-2:]),
        ])

    if plot_datapoints:
        if data_kwargs is None:
            data_kwargs = {}
        data_kwargs["color"] = data_kwargs.get("color", color)
        data_kwargs["ms"] = data_kwargs.get("ms", 2.0)
        data_kwargs["mec"] = data_kwargs.get("mec", "none")
        data_kwargs["alpha"] = data_kwargs.get("alpha", 0.1)
        # zorder 设置图层，越大越靠上，越小越靠下 zorder = -1 相当于置于底层
        ax.plot(x, y, "o", zorder=-1, rasterized=True, **data_kwargs)

    # Plot the base fill to hide the densest data points.
    if (plot_contours or plot_density) and not no_fill_contours:
        ax.contourf(X2,
                    Y2,
                    H2.T, [V.min(), H.max()],
                    cmap=white_cmap,
                    antialiased=False)

    if plot_contours and fill_contours:
        if contourf_kwargs is None:
            contourf_kwargs = {}
        contourf_kwargs["colors"] = contourf_kwargs.get("colors", contour_cmap)
        contourf_kwargs["antialiased"] = contourf_kwargs.get(
            "antialiased", False)
        ax.contourf(X2, Y2, H2.T,
                    np.concatenate([[0], V, [H.max() * (1 + 1e-4)]]),
                    **contourf_kwargs)

    # Plot the density map. This can't be plotted at the same time as the
    # contour fills.
    elif plot_density:
        if pcolor_kwargs is None:
            pcolor_kwargs = {}
        ax.pcolor(X, Y, H.max() - H.T, cmap=density_cmap, **pcolor_kwargs)

    # Plot the contour edge colors.
    if plot_contours:
        if contour_kwargs is None:
            contour_kwargs = {}
        if "colors" not in contour_kwargs:
            _colors: Any = color
            if isinstance(_colors, tuple):
                _colors = [_colors]
            contour_kwargs["colors"] = _colors

        ax.contour(X2, Y2, H2.T, V, **contour_kwargs)

    ax.set_xlim(range[0])
    ax.set_ylim(range[1])
