"""Outlier detection via density contours of a 2D sample distribution."""

from __future__ import annotations

import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np

from asa.Bcorner import quantile


class ContourChecker:
    """
    A class to create a contour line from given X, Y, Z data and
    provides a method to check if new data points (x, y) are inside or outside
    the contour.
    """

    def __init__(self,
                 X: np.ndarray,
                 Y: np.ndarray,
                 Z: np.ndarray,
                 contour_level: float) -> None:
        """
        Initializes the ContourChecker with the given data and contour level.

        Args:
            X: 2D array of x-coordinates (from `np.meshgrid` usually).
            Y: 2D array of y-coordinates (from `np.meshgrid` usually).
            Z: 2D array of function values at each (x, y) coordinate.
            contour_level: The value of the contour line to create.
        """
        self.X = X
        self.Y = Y
        self.Z = Z
        self.contour_level = contour_level
        self.paths = self._create_contour_path()

    def _create_contour_path(self) -> list[mpath.Path] | None:
        """
        Creates a matplotlib Path object representing the contour line.
        """
        contour = plt.contour(self.X,
                              self.Y,
                              self.Z,
                              levels=[self.contour_level])

        # get_paths() returns a list of Path objects directly
        paths: list[mpath.Path] = list(contour.get_paths())

        # a level outside the data range yields an empty placeholder path
        # (no vertices, codes=None); only paths with vertices are contours
        paths = [p for p in paths if len(np.asarray(p.vertices))]

        if not paths:
            print(
                "Warning: No contour found at this level. All points will be considered outside."
            )
            plt.close() # Ensure we close the plot even on early return
            return None

        for p in paths:
            # if not closed; paths without explicit codes are open
            if p.codes is None or np.asarray(p.codes)[-1] != mpath.Path.CLOSEPOLY:
                plt.close()
                raise ValueError("Contour path is not closed")
        plt.close()  # Close the figure to avoid displaying the contour plot
        return paths

    def is_inside(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Checks if a given set of points (x, y) are inside the contour line.

        Args:
            x: A numpy array of x-coordinates of the points.
            y: A numpy array of y-coordinates of the points.  Must be the same length as x.

        Returns:
            A numpy array of boolean values, where True indicates the corresponding
            point is inside the contour, and False indicates it is outside.
            Returns a numpy array of all False values if no contour was found
            during initialization.
        """
        if self.paths is None:
            return np.full(x.shape, False)  # All False if no contour

        points = np.column_stack((x, y))  # Create (x, y) pairs

        return np.any([p.contains_points(points) for p in self.paths], axis=0)


def find_contour_outliers(x: np.ndarray,
                          y: np.ndarray,
                          level: float,
                          return_checker: bool = True,
                          **kwargs) -> np.ndarray | tuple[np.ndarray, ContourChecker]:
    """Flag samples outside the density contour enclosing a given mass fraction.

    A 2D histogram of the (x, y) samples (kwargs are forwarded to
    np.histogram2d) serves as the density field; its density-weighted
    1 - level quantile is taken as the contour value, so the contour
    encloses roughly `level` of the samples. The contour level value is
    printed.

    Args:
        x, y: 1D coordinate arrays of the samples.
        level: fraction of the samples enclosed by the contour (between 0
            and 1).
        return_checker: if True (default), also return the underlying
            ContourChecker.
        **kwargs: forwarded to np.histogram2d (e.g. bins, range).

    Returns:
        A boolean array marking the samples inside the contour, plus the
        ContourChecker when return_checker is True.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    Z, x_edges, y_edges = np.histogram2d(x.flatten(), y.flatten(), **kwargs)
    x_cen = (x_edges[:-1] + x_edges[1:]) / 2
    y_cen = (y_edges[:-1] + y_edges[1:]) / 2
    X, Y = np.meshgrid(x_cen, y_cen)

    level_value = quantile(Z.flatten(), 1 - level, weights=Z.flatten())[0]

    print("Contour level:", level_value)

    checker = ContourChecker(X, Y, Z.T, level_value)

    if return_checker:
        return checker.is_inside(x, y), checker

    return checker.is_inside(x, y)
