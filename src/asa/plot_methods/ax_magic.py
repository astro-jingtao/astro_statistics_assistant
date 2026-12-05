"""Axes-level plotting helpers: full-span band fills and reference lines (straight and power-law)."""

from __future__ import annotations

from typing import Any

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np


def ax_fill_between(
    y1: float, y2: float, *, ax: matplotlib.axes.Axes | None = None, **kwargs
) -> None:
    """Fill a horizontal band between y1 and y2 spanning the axes' current x-limits.

    The x-limits are read before and restored afterwards so that the fill
    does not move them.

    Parameters
    ----------
    y1 : float
        The lower y bound of the band.
    y2 : float
        The upper y bound of the band.
    ax : matplotlib.axes.Axes, optional
        The axes to fill on; uses the current axes if None.
    **kwargs : dict
        Additional keyword arguments passed to `ax.fill_between`.
    """
    if ax is None:
        ax = plt.gca()

    this_xlim = ax.get_xlim()
    ax.fill_between(this_xlim, [y1, y1], [y2, y2], **kwargs)
    ax.set_xlim(this_xlim)


def ax_fill_betweenx(
    x1: float, x2: float, *, ax: matplotlib.axes.Axes | None = None, **kwargs
) -> None:
    """Fill a vertical band between x1 and x2 spanning the axes' current y-limits.

    The y-limits are read before and restored afterwards so that the fill
    does not move them.

    Parameters
    ----------
    x1 : float
        The left x bound of the band.
    x2 : float
        The right x bound of the band.
    ax : matplotlib.axes.Axes, optional
        The axes to fill on; uses the current axes if None.
    **kwargs : dict
        Additional keyword arguments passed to `ax.fill_betweenx`.
    """
    if ax is None:
        ax = plt.gca()

    this_ylim = ax.get_ylim()
    ax.fill_betweenx(this_ylim, [x1, x1], [x2, x2], **kwargs)
    ax.set_ylim(this_ylim)


def plot_line(
    *,
    x: float | None = None,
    y: float | None = None,
    p1: tuple[Any, Any] | None = None,
    p2: tuple[Any, Any] | None = None,
    k: float | None = None,
    b: float | None = None,
    ax: matplotlib.axes.Axes | None = None,
    **kwargs,
) -> None:
    """Plot a straight reference line on the given axes.

    Exactly one line is drawn. A vertical line at `x` or a horizontal line at
    `y` takes precedence over the oblique forms, which need one of the
    combinations (p1, p2), (p1, k), (p1, b) or (k, b).

    Parameters
    ----------
    x : float, optional
        The x-coordinate of the vertical line (`ax.axvline`). Default is None.
    y : float, optional
        The y-coordinate of the horizontal line (`ax.axhline`). Default is None.
    p1 : tuple of float, optional
        The (x, y) coordinates of the first point on the line. Default is None.
    p2 : tuple of float, optional
        The (x, y) coordinates of the second point on the line. Default is None.
    k : float, optional
        The slope of the line. Default is None.
    b : float, optional
        The y-intercept of the line. Default is None.
    ax : matplotlib.axes.Axes, optional
        The axes on which to plot the line; uses the current axes if None.
    **kwargs : dict
        Additional keyword arguments passed to the underlying matplotlib call
        (`ax.axvline`, `ax.axhline`, or `ax.axline`).

    Raises
    ------
    ValueError
        If the given arguments match none of the combinations `x`, `y`,
        (p1, p2), (p1, k), (p1, b) or (k, b).
    """
    if ax is None:
        ax = plt.gca()

    if x is not None:
        ax.axvline(x, **kwargs)
        return

    if y is not None:
        ax.axhline(y, **kwargs)
        return

    if p1 is not None:
        if p2 is not None:
            ax.axline(p1, p2, **kwargs)
            return
        if k is not None:
            ax.axline(p1, slope=k, **kwargs)
            return
        if b is not None:
            ax.axline(p1, slope=(p1[1] - b) / p1[0], **kwargs)
            return

    if (k is not None) and (b is not None):
        ax.axline((0, b), slope=k, **kwargs)
        return

    raise ValueError("Invalid input")


def plot_log_line(
    *,
    p1: tuple[Any, Any] | None = None,
    p2: tuple[Any, Any] | None = None,
    k: float | None = None,
    b: float | None = None,
    ax: matplotlib.axes.Axes | None = None,
    range: tuple[float, float] | None = None,
    N: int = 1000,
    is_input_log: bool = True,
    **kwargs,
) -> None:
    """Plot a power-law reference line y = 10**b * x**k on the given axes.

    The line is defined in log10-log10 space by log10(y) = k * log10(x) + b,
    specified either by two points (p1, p2), by one point plus `k` or `b`,
    or by `k` and `b` directly. The line is sampled over `range` and drawn
    with `ax.plot`.

    Parameters
    ----------
    p1 : tuple of float, optional
        The first point on the line, as (x, y). Default is None.
    p2 : tuple of float, optional
        The second point on the line, as (x, y). Default is None.
    k : float, optional
        The slope in log10-log10 space. Default is None.
    b : float, optional
        The intercept in log10-log10 space. Default is None.
    ax : matplotlib.axes.Axes, optional
        The axes to plot on; uses the current axes if None.
    range : tuple of float, optional
        The x range (data coordinates) over which to draw the line. Default is
        None, i.e. the axes' current x-limits.
    N : int, optional
        Number of x samples used to draw the line. Default is 1000.
    is_input_log : bool, optional
        Whether the coordinates of p1 and p2 are already log10 values; if
        False, they are taken as raw data values and converted with np.log10.
        Default is True.
    **kwargs : dict
        Additional keyword arguments passed to `ax.plot`.

    Raises
    ------
    ValueError
        If the inputs do not determine a line, i.e. anything other than
        (p1, p2), (p1, k), (p1, b) or (k, b).
    """
    if ax is None:
        ax = plt.gca()

    if not is_input_log:
        p1 = (np.log10(p1[0]), np.log10(p1[1])) if p1 is not None else None
        p2 = (np.log10(p2[0]), np.log10(p2[1])) if p2 is not None else None

    if range is None:
        range = ax.get_xlim()

    xx = np.linspace(range[0], range[1], N)

    slope, intercept = k, b
    if slope is None or intercept is None:
        if p1 is None:
            raise ValueError("A line needs (p1, p2), (p1, k), (p1, b) or (k, b); p1 is missing")
        if p2 is not None:
            slope = float((p2[1] - p1[1]) / (p2[0] - p1[0]))
            intercept = float(p1[1] - slope * p1[0])
        elif slope is not None:
            intercept = float(p1[1] - slope * p1[0])
        elif intercept is not None:
            slope = float((p1[1] - intercept) / p1[0])
        else:
            raise ValueError("Only p1 is provided, need p2 or k or b")

    yy = 10 ** (slope * np.log10(xx) + intercept)
    ax.plot(xx, yy, **kwargs)
