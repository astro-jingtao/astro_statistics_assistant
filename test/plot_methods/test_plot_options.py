import matplotlib

matplotlib.use("Agg")

from matplotlib.container import ErrorbarContainer
import matplotlib.pyplot as plt
import numpy as np
import pytest

from asa.plot_methods import plot_hist, plot_line, plot_log_line


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ax():
    _fig, ax = plt.subplots()
    ax.set_xlim(1, 100)
    ax.set_ylim(1, 100)
    return ax


class TestPlotLogLineMore:
    def test_point_and_slope(self, ax):
        # log10(y) = 3 log10(x) + (2 - 3) through (1, 2)
        plot_log_line(p1=(1, 2), k=3, range=(1, 10), ax=ax)
        line = ax.lines[-1]
        assert np.allclose(line.get_ydata(), line.get_xdata() ** 3 / 10)

    def test_point_and_intercept(self, ax):
        # through (1, 2) with b = 1: k = 1, y = 10 x
        plot_log_line(p1=(1, 2), b=1, range=(1, 10), ax=ax)
        line = ax.lines[-1]
        assert np.allclose(line.get_ydata(), 10 * line.get_xdata())

    def test_range_defaults_to_the_axes_limits(self, ax):
        plot_log_line(k=1, b=0, ax=ax)
        line = ax.lines[-1]
        xx = line.get_xdata()
        assert xx.min() == 1
        assert xx.max() == 100

    def test_uses_the_current_axes(self):
        figure = plt.figure()
        plot_log_line(k=1, b=0, range=(1, 10))
        assert len(figure.gca().lines) == 1


class TestPlotLineDefaultAxes:
    def test_uses_the_current_axes(self):
        figure = plt.figure()
        plot_line(x=1)
        assert len(figure.gca().lines) == 1


class TestPlotHistOptions:
    @staticmethod
    def _x() -> np.ndarray:
        # one far-away sample leaves empty bins with a [0, 0] root-n interval
        rng = np.random.default_rng(5)
        return np.concatenate([rng.normal(size=300), [10.0]])

    @staticmethod
    def _bar_segments(ax: plt.Axes) -> list:
        (container,) = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
        return container.lines[2][0].get_segments()

    def test_hide_zero_errorbar(self, ax):
        n_bins = 20
        _a, _sm, data = plot_hist(
            self._x(),
            bins=n_bins,
            range=(-3, 11),
            interval="root-n",
            hide_zero_errorbar=True,
            ax=ax,
            return_data=True,
        )
        zero = ((data["N"] - data["lower"]) == 0) & ((data["upper"] - data["N"]) == 0)
        assert zero.sum() > 0
        two_point = [seg for seg in self._bar_segments(ax) if len(seg) == 2]
        assert len(two_point) == n_bins - zero.sum()

    def test_zero_errorbars_kept_by_default(self, ax):
        plot_hist(self._x(), bins=20, range=(-3, 11), interval="root-n", ax=ax)
        two_point = [seg for seg in self._bar_segments(ax) if len(seg) == 2]
        assert len(two_point) == 20
        # the zero-error bars are drawn as zero-length segments
        assert sum(1 for seg in two_point if abs(seg[1][1] - seg[0][1]) == 0) > 0

    def test_uses_the_current_axes(self):
        figure = plt.figure()
        plot_hist(np.arange(10.0))
        assert figure.gca().has_data()
