"""2-D map (image) plotting: an imshow wrapper with masking and percentile-based color scaling."""

import matplotlib.pyplot as plt
import numpy as np


def imshow(X, *, ax=None, mask=None, pmin=None, pmax=None, **kwargs):
    """
    imshow wrapper with masking and percentile-based color scaling.

    Parameters:
    - X: array-like - The image data passed to `ax.imshow`.
    - ax: matplotlib.axes.Axes, optional - The axes to draw on; uses the current axes if None.
    - mask: array-like of bool, optional - Boolean mask of the same shape as X; entries where it is False are set to NaN before plotting.
    - pmin: float, optional - Percentile used to set `vmin` via `np.nanpercentile`; ignored (with a printed notice) if `vmin` is already provided in kwargs.
    - pmax: float, optional - Percentile used to set `vmax` via `np.nanpercentile`; ignored (with a printed notice) if `vmax` is already provided in kwargs.
    - **kwargs: dict - Additional keyword arguments passed to `ax.imshow`.

    Returns:
    - The return value of `ax.imshow`.

    """
    if ax is None:
        ax = plt.gca()

    if mask is not None:
        X = X.astype(float).copy()
        X[~mask] = np.nan

    if pmin is not None:
        if 'vmin' in kwargs:
            print("pmin is ignored because vmin is provided")
        else:
            kwargs['vmin'] = np.nanpercentile(X, pmin)

    if pmax is not None:
        if 'vmax' in kwargs:
            print("pmax is ignored because vmax is provided")
        else:
            kwargs['vmax'] = np.nanpercentile(X, pmax)

    return ax.imshow(X, **kwargs)
