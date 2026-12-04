"""2-D map (image) plotting: an imshow wrapper with masking and percentile-based color scaling."""

from __future__ import annotations

import matplotlib.axes
import matplotlib.image
import matplotlib.pyplot as plt
import numpy as np


def imshow(
    X: np.ndarray,
    *,
    ax: matplotlib.axes.Axes | None = None,
    mask: np.ndarray | None = None,
    pmin: float | None = None,
    pmax: float | None = None,
    **kwargs,
) -> matplotlib.image.AxesImage:
    """Display an image with optional masking and percentile-based color scaling.

    Parameters
    ----------
    X : array_like
        The image data passed to `ax.imshow`.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on; uses the current axes if None.
    mask : array_like of bool, optional
        Boolean mask of the same shape as X; entries where it is False are set
        to NaN before plotting, on a float copy of X (X itself is not
        modified). Default is None (no masking).
    pmin : float, optional
        Percentile used to set `vmin` via `np.nanpercentile`; ignored (with a
        printed notice) if `vmin` is already provided in kwargs. Default is
        None.
    pmax : float, optional
        Percentile used to set `vmax` via `np.nanpercentile`; ignored (with a
        printed notice) if `vmax` is already provided in kwargs. Default is
        None.
    **kwargs : dict
        Additional keyword arguments passed to `ax.imshow`.

    Returns
    -------
    matplotlib.image.AxesImage
        The return value of `ax.imshow`.
    """
    if ax is None:
        ax = plt.gca()

    if mask is not None:
        X = X.astype(float).copy()
        X[~mask] = np.nan

    if pmin is not None:
        if "vmin" in kwargs:
            print("pmin is ignored because vmin is provided")
        else:
            kwargs["vmin"] = np.nanpercentile(X, pmin)

    if pmax is not None:
        if "vmax" in kwargs:
            print("pmax is ignored because vmax is provided")
        else:
            kwargs["vmax"] = np.nanpercentile(X, pmax)

    return ax.imshow(X, **kwargs)
