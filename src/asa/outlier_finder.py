"""Outlier detection via density contours of a 2D sample distribution."""

from __future__ import annotations

import logging
from typing import Any

import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np

from asa.binning_methods import contour_levels

logger = logging.getLogger(__name__)


class ContourChecker:
    """The contour line of one level of a 2-D field, and the test of points against it.

    Parameters
    ----------
    X : array_like
        2-D array of the x coordinates (a `np.meshgrid` output usually).
    Y : array_like
        2-D array of the y coordinates (a `np.meshgrid` output usually).
    Z : array_like
        2-D array of the field values at each (x, y) coordinate.
    contour_level : float
        The value of the contour line.

    Attributes
    ----------
    paths : list of matplotlib.path.Path or None
        The closed contour paths; None when the field has no contour at
        `contour_level` (a warning is logged).
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, contour_level: float) -> None:
        """Store the field and the level, and build the contour paths."""
        self.X = X
        self.Y = Y
        self.Z = Z
        self.contour_level = contour_level
        self.paths = self._create_contour_path()

    def _create_contour_path(self) -> list[mpath.Path] | None:
        """Contour the stored field at the stored level in a temporary figure.

        The caller's current figure and axes are left untouched.

        Returns
        -------
        list of matplotlib.path.Path or None
            The paths holding vertices, all of them closed; None when the
            level meets no contour, with a warning logged.

        Raises
        ------
        ValueError
            If a contour path is not closed.
        """
        fig = plt.figure()
        try:
            contour = fig.add_subplot().contour(self.X, self.Y, self.Z, levels=[self.contour_level])

            # get_paths() returns a list of Path objects directly
            paths: list[mpath.Path] = list(contour.get_paths())
        finally:
            plt.close(fig)

        # a level outside the data range yields an empty placeholder path
        # (no vertices, codes=None); only paths with vertices are contours
        paths = [p for p in paths if len(np.asarray(p.vertices))]

        if not paths:
            logger.warning("No contour found at this level. All points will be considered outside.")
            return None

        for p in paths:
            # if not closed; paths without explicit codes are open
            if p.codes is None or np.asarray(p.codes)[-1] != mpath.Path.CLOSEPOLY:
                raise ValueError("Contour path is not closed")
        return paths

    def is_inside(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Test whether the points (x, y) lie inside the contour.

        Parameters
        ----------
        x : array_like
            The x coordinates of the points.
        y : array_like
            The y coordinates of the points, one per x.

        Returns
        -------
        ndarray
            A boolean array, True inside the contour (inside any of the paths),
            False outside; all False when no contour was found.
        """
        if self.paths is None:
            return np.full(x.shape, False)  # All False if no contour

        points = np.column_stack((x, y))  # Create (x, y) pairs

        return np.any([p.contains_points(points) for p in self.paths], axis=0)


def find_contour_outliers(
    x: np.ndarray, y: np.ndarray, level: float, *, return_checker: bool = True, **kwargs: Any
) -> np.ndarray | tuple[np.ndarray, ContourChecker]:
    """Find the samples inside the density contour enclosing a given mass fraction.

    A 2D histogram of the (x, y) samples (kwargs are forwarded to
    np.histogram2d) serves as the density field; the contour value is the
    density-weighted `1 - level` quantile of the histogram
    (asa.binning_methods.contour_levels), so the contour encloses roughly
    `level` of the samples. The outliers are the samples outside it.

    Parameters
    ----------
    x : array_like
        The x coordinates of the samples.
    y : array_like
        The y coordinates of the samples.
    level : float
        Fraction of the samples enclosed by the contour (between 0 and 1).
    return_checker : bool, optional
        If True (default), also return the underlying ContourChecker.
    **kwargs
        Forwarded to np.histogram2d (e.g. bins, range).

    Returns
    -------
    ndarray
        A boolean array, True for the samples inside the contour (the
        outliers are the False entries).
    ContourChecker
        Only when return_checker is True: the checker holding the contour.

    Raises
    ------
    ValueError
        If the histogram carries no mass (no samples inside the range).
    """
    x = np.asarray(x)
    y = np.asarray(y)

    Z, x_edges, y_edges = np.histogram2d(x.flatten(), y.flatten(), **kwargs)
    x_cen = (x_edges[:-1] + x_edges[1:]) / 2
    y_cen = (y_edges[:-1] + y_edges[1:]) / 2
    X, Y = np.meshgrid(x_cen, y_cen)

    level_value = contour_levels(Z, levels=[level])[0]
    logger.info("Contour level: %s", level_value)

    checker = ContourChecker(X, Y, Z.T, level_value)

    if return_checker:
        return checker.is_inside(x, y), checker

    return checker.is_inside(x, y)
