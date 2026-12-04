"""2D LOESS (locally weighted regression) smoothing of scattered samples and maps.

Modified from the original implementation of Kai Wang
(https://www.kosmoswalker.com/).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial import KDTree


class LOESS2D:
    """2D LOESS smoother for scattered (x, y, val) samples.

    The smoothed value at a query point is the weighted average of its
    n_nbr nearest neighbours (found with a KDTree built in normalized
    coordinates), using tricube weights of the normalized distances times
    the per-point weights w. Without boxsize, coordinates are normalized by
    their 17/50/84 quantile spread (an axis with coincident quantiles
    contributes zero distance, with a printed warning unless quiet is
    set); with boxsize the periodic KDTree is used on the coordinates
    scaled by their quantile spreads (the median shift of the
    normalization is dropped so the coordinates stay in [0, boxsize); x
    is additionally scaled by xy_ratio) and the box is scaled the same
    way.

    Parameters
    ----------
    x : array_like
        The x coordinates of the samples, shape (N,).
    y : array_like
        The y coordinates of the samples, shape (N,).
    val : array_like
        The values of the samples, shape (N,).
    n_nbr : float
        The number of neighbours for smoothing, or the fraction of the
        total population: ``int(n_nbr)`` when ``n_nbr >= 1``, else
        ``int(n_nbr * N)``.
    w : array_like or None, optional
        The weight for each point, shape (N,). Default is None (all
        weights 1).
    boxsize : float or array_like or None, optional
        If assigned a value, the distance is calculated in a periodic box;
        coordinates must lie in [0, boxsize) as scipy requires, and in
        this mode quantile normalization keeps only its scale part
        (each axis is divided by its q84 - q17 spread, x additionally
        scaled by xy_ratio; the median shift is dropped because it
        would move ~half the data below zero). The boxsize of each
        axis is scaled identically, so the wrap-around semantics are
        unchanged, and the two axes get the same automatic relative
        weighting as in the non-periodic mode. Default is None (no
        periodic box).
    xy_ratio : float, optional
        The weight of x in the calculation of the distance: after the
        quantile normalization, x is multiplied by xy_ratio, so
        ``d = sqrt((xy_ratio * (x_1 - x_2))**2 + (y_1 - y_2)**2)`` in
        normalized coordinates. Default is 1.
    verbose : bool, optional
        If True, print the resolved number of neighbors. Default is False.
    quiet : bool, optional
        If True, suppress the warning printed for a degenerate
        coordinate axis (q84 == q17). Default is False.

    Attributes
    ----------
    _xnorm : callable
        The transform normalizing the x coordinates.
    _ynorm : callable
        The transform normalizing the y coordinates.
    _xn : ndarray
        The normalized x coordinates of the samples.
    _yn : ndarray
        The normalized y coordinates of the samples.
    _val : ndarray
        The sample values.
    _w : ndarray
        The per-point weights.
    _tree : scipy.spatial.KDTree
        The neighbor search tree built on the normalized coordinates.
    _n_nbr : int
        The resolved number of neighbors.

    Raises
    ------
    ValueError
        If the resolved number of neighbors exceeds the number of points.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        val: np.ndarray,
        n_nbr: float,
        *,
        w: np.ndarray | None = None,
        boxsize: float | np.ndarray | None = None,
        xy_ratio: float = 1,
        verbose: bool = False,
        quiet: bool = False,
    ) -> None:
        """Build the smoother: normalize the coordinates, build the KDTree, resolve n_nbr.

        The parameters are documented in the class docstring. With boxsize,
        the tree is periodic (the boxsize is scaled like the coordinates);
        the normalized coordinates of the samples are cached and n_nbr is
        resolved to an integer count.

        Raises
        ------
        ValueError
            If the resolved number of neighbors exceeds the total number of
            points.
        """
        # Record the transformation for x and y coordinates
        if boxsize is None:
            self._xnorm, _ = self._gen_norm(x, ratio=xy_ratio, axis="x", quiet=quiet)
            self._ynorm, _ = self._gen_norm(y, axis="y", quiet=quiet)
            tree_boxsize: np.ndarray | None = None
        else:
            # Quantile normalization centers ~half the data at negative
            # values, which a periodic KDTree cannot accept, so in a
            # periodic box keep only its scale part: each axis is divided
            # by its q84 - q17 spread (x additionally by xy_ratio). A
            # positive rescale keeps the coordinates inside [0, boxsize)
            # and the wrap-around distances scale the same way, so the
            # boxsize of each axis is scaled identically.
            self._xnorm, sx = self._gen_norm(x, ratio=xy_ratio, axis="x", quiet=quiet, shift=False)
            self._ynorm, sy = self._gen_norm(y, axis="y", quiet=quiet, shift=False)
            tree_boxsize = np.asarray(boxsize) * np.array([sx, sy])
        self._xn = self._xnorm(x)
        self._yn = self._ynorm(y)
        self._val = val.copy()
        self._w = np.ones_like(x) if w is None else w.copy()
        self._tree = KDTree(
            np.column_stack((self._xn, self._yn)), copy_data=True, boxsize=tree_boxsize
        )
        self._n_nbr = int(n_nbr) if n_nbr >= 1 else int(n_nbr * len(x))
        if self._n_nbr > len(x):
            raise ValueError("Number of smoothing neighbors exceeds the total number of points")
        if verbose:
            print(f"# of neighbors for smoothing: {self._n_nbr}")

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate the smoothed value at each query point (x, y).

        The neighbours are looked up in normalized coordinates and their
        values are averaged with tricube weights of the normalized
        distances, further multiplied by the per-point weights w. x and y
        must be 1D arrays of equal length.

        Parameters
        ----------
        x : array_like
            The x coordinates of the query points, shape (n,).
        y : array_like
            The y coordinates of the query points, shape (n,).

        Returns
        -------
        ndarray
            The smoothed values at the query points, shape (n,).
        """
        x_norm = self._xnorm(x)
        y_norm = self._ynorm(y)
        d_nbr, i_nbr = self._tree.query(np.column_stack((x_norm, y_norm)), self._n_nbr)
        d_norm = (d_nbr.T / d_nbr[:, -1]).T
        weight = np.power(1 - np.power(d_norm, 3), 3) * self._w[i_nbr]
        return np.sum(weight * self._val[i_nbr], axis=1) / np.sum(weight, axis=1)

    def _gen_norm(
        self,
        arr: np.ndarray,
        *,
        ratio: float = 1,
        axis: str = "",
        quiet: bool = False,
        shift: bool = True,
    ) -> tuple[Callable[[np.ndarray], np.ndarray], float]:
        """Normalize a coordinate using quantiles rather than the standard deviation.

        Quantiles avoid the impact of outliers. With shift=False only the
        scaling is applied (no median shift), for the periodic mode where
        coordinates must stay in [0, boxsize). Returns the transform
        together with the multiplicative scale it applies, so the caller
        can scale the boxsize identically; a degenerate axis (q84 == q17)
        maps to zero and reports a scale of 1.

        Parameters
        ----------
        arr : array_like
            The coordinate to normalize.
        ratio : float, optional
            The factor applied after the scaling (xy_ratio for the x axis).
            Default is 1.
        axis : str, optional
            The name of the axis, used in the degenerate-axis warning.
            Default is "".
        quiet : bool, optional
            If True, suppress the degenerate-axis warning. Default is False.
        shift : bool, optional
            If True (the default), also subtract the median; otherwise only
            scale.

        Returns
        -------
        callable
            The transform mapping the coordinate to its normalized form,
            ``(arr - median) / (q84 - q17) * ratio`` (without the median
            shift when shift is False).
        float
            The multiplicative scale the transform applies,
            ``ratio / (q84 - q17)``, so the caller can scale the boxsize
            identically.
        """
        xl, x_med, xu = np.quantile(arr, [0.17, 0.5, 0.84])
        if xu == xl:
            # Degenerate coordinate: no spread, the axis contributes no
            # distance (avoids 0/0 -> NaN coordinates for KDTree).
            if not quiet:
                print(
                    f"Warning: the {axis} coordinate is degenerate "
                    "(q84 == q17); it contributes zero distance to the "
                    "neighbor search"
                )
            return lambda x: np.zeros_like(np.asarray(x, dtype=float)), 1
        if shift:
            return lambda x: (x - x_med) / (xu - xl) * ratio, ratio / (xu - xl)
        return lambda x: x / (xu - xl) * ratio, ratio / (xu - xl)


def loess_smooth(
    Z: np.ndarray,
    *,
    W: np.ndarray | None = None,
    n_nbr: float = 0.5,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth a 2D map by LOESS over the pixels selected by mask.

    The pixels where mask is True (default: all) provide the sample
    coordinates (their column index as x and row index as y), values Z and
    weights W of the LOESS2D fit, which is then evaluated at every pixel of
    the map, returning an array with the shape of Z.

    Parameters
    ----------
    Z : array_like
        The 2D map to smooth.
    W : array_like or None, optional
        The weight of each pixel, same shape as Z. Default is None (all
        weights 1).
    n_nbr : float, optional
        The number of neighbours for smoothing, or the fraction w.r.t. the
        number of selected pixels (see LOESS2D). Default is 0.5.
    mask : array_like or None, optional
        The boolean mask of the pixels that enter the fit, same shape as Z.
        Default is None (all pixels).

    Returns
    -------
    ndarray
        The smoothed map, with the shape of Z.
    """

    if W is None:
        W = np.ones_like(Z)
    if mask is None:
        mask = np.ones_like(Z, dtype=bool)

    xx, yy = np.meshgrid(np.arange(Z.shape[1]), np.arange(Z.shape[0]))

    return loess_2d_map(xx[mask], yy[mask], Z[mask], xx, yy, w=W[mask], n_nbr=n_nbr)


def loess_2d_map(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    xnew: np.ndarray,
    ynew: np.ndarray,
    *,
    w: np.ndarray | None = None,
    n_nbr: float = 0.5,
) -> np.ndarray:
    """Interpolate scattered data (x, y, z) onto the grid points (xnew, ynew) by LOESS.

    It takes the x, y, and z values of the original data, the xnew and ynew
    values of the new positions, and the number of neighbors to use in the
    LOESS fit, and returns the z values of the new grid.

    Parameters
    ----------
    x : array_like
        The x-coordinates of the data points, shape (N,).
    y : array_like
        The y-coordinates of the data points, shape (N,).
    z : array_like
        The data to be smoothed, shape (N,).
    xnew : array_like
        The x-coordinates of the points at which to interpolate.
    ynew : array_like
        The y-coordinates of the points at which to interpolate, same shape
        as xnew.
    w : array_like or None, optional
        The weight for each data point. If None, all points are weighted
        equally. Default is None.
    n_nbr : float, optional
        The number of neighbors to use for the LOESS fit: ``int(n_nbr)``
        when ``n_nbr >= 1``, else ``int(n_nbr * N)`` with N the number of
        data points. Default is 0.5.

    Returns
    -------
    ndarray
        The smoothed value at each (xnew, ynew), with the shape of xnew.

    """
    shape = xnew.shape
    x_flat_new = xnew.flatten()
    y_flat_new = ynew.flatten()
    loess = LOESS2D(x, y, z, n_nbr, w=w)
    zout_flat = loess(x_flat_new, y_flat_new)
    return zout_flat.reshape(shape)
