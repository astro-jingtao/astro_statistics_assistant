import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from asa.outlier_finder import ContourChecker, find_contour_outliers


class TestFindContourOutliers:
    def test_normal(self):
        # Test with a high number of points near each other
        N = 10_000
        x = np.random.normal(loc=0, scale=1, size=N)
        y = np.random.normal(loc=0, scale=1, size=N)
        level = 0.8
        result, checker = find_contour_outliers(x, y, level)

        # Check that result is still a numpy array
        assert isinstance(result, np.ndarray)
        assert result.shape == x.shape  # Should match input shape

        assert checker.is_inside([0], [0])
        assert not checker.is_inside([10], [10])

    def test_no_checker_returned(self):
        np.random.seed(0)
        x = np.random.normal(size=500)
        y = np.random.normal(size=500)
        result = find_contour_outliers(x, y, 0.8, return_checker=False)
        assert isinstance(result, np.ndarray)
        assert result.dtype == bool


class TestContourChecker:
    def make_grid(self):
        x = np.linspace(0, 10, 21)
        y = np.linspace(0, 10, 21)
        X, Y = np.meshgrid(x, y)
        Z = -((X - 5) ** 2) - (Y - 5) ** 2  # dome peaked at (5, 5)
        return X, Y, Z

    def test_inside_outside(self):
        X, Y, Z = self.make_grid()
        checker = ContourChecker(X, Y, Z, contour_level=-2.0)
        assert checker.is_inside(np.array([5.0]), np.array([5.0]))[0]
        assert not checker.is_inside(np.array([0.0]), np.array([0.0]))[0]

    def test_no_contour_at_level(self, capsys):
        X, Y, Z = self.make_grid()
        # level above the maximum: no contour exists
        checker = ContourChecker(X, Y, Z, contour_level=1.0)
        assert "No contour found" in capsys.readouterr().out
        out = checker.is_inside(np.array([5.0]), np.array([5.0]))
        assert not out[0]

    def test_open_contour_raises(self):
        # a planar field produces open contour lines running edge to edge
        x = np.linspace(0, 10, 11)
        y = np.linspace(0, 10, 11)
        X, Y = np.meshgrid(x, y)
        Z = X
        with pytest.raises(ValueError, match="not closed"):
            ContourChecker(X, Y, Z, contour_level=5.0)

    def test_leaves_current_figure_untouched(self):
        # the contour is computed in a private figure: the caller's current
        # figure stays open and its axes stay empty
        X, Y, Z = self.make_grid()
        user_fig, user_ax = plt.subplots()
        n_figures = plt.get_fignums()
        ContourChecker(X, Y, Z, contour_level=-2.0)
        assert plt.get_fignums() == n_figures
        assert plt.fignum_exists(user_fig.number)
        assert not user_ax.lines
        assert not user_ax.collections
        plt.close(user_fig)
