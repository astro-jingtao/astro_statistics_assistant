import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from asa.binning_methods import contour_levels, density_2d
from asa.plot_methods.ax_magic import ax_fill_between, ax_fill_betweenx, plot_line, plot_log_line
from asa.plot_methods.plot_1var import plot_hist
from asa.plot_methods.plot_map import imshow
from asa.plot_methods.plot_methods import (
    _trend_get_lower_upper,
    _trend_get_y_statistic,
    plot_confusion_matrix,
    plot_contour,
    plot_corner,
    plot_errorbar,
    plot_heatmap,
    plot_sample_to_point,
    plot_scatter,
    plot_trend,
    plot_volcano,
)
from asa.plot_methods.plot_utils import (
    ColorCycler,
    FixedJitter,
    GaussianJitter,
    Jitter,
    UniformJitter,
    get_subplots,
    jitter_data,
    split_ax,
    xy2ij_imshow,
)
from asa.utils import prepare_data


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ax():
    _fig, _ax = plt.subplots()
    return _ax


def make_xy(n=500, seed=0, noise=0.3):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = 2 * x + 1 + noise * rng.normal(size=n)
    return x, y


def _bar_segments(container):
    """The segments of the first error-bar LineCollection in an ErrorbarContainer."""
    for item in container:
        for part in item if isinstance(item, (tuple, list)) else [item]:
            if hasattr(part, "get_segments"):
                return part.get_segments()
    raise AssertionError("no error bar collection in the container")


class TestXY2IJImshow:
    def test_lower_origin(self):
        # 10 rows, 20 cols over extent [0, 20] x [0, 10]
        i, j = xy2ij_imshow([5.5], [3.2], (10, 20), (0, 20, 0, 10), "lower")
        assert (i, j) == (3, 5)

    def test_upper_origin(self):
        i, j = xy2ij_imshow([5.5], [3.2], (10, 20), (0, 20, 0, 10), "upper")
        assert (i, j) == (7, 5)


class TestGetSubplots:
    def test_shapes(self):
        _fig, axes = get_subplots(2, 3)
        assert axes.shape == (2, 3)  # squeeze only drops size-1 dims
        _fig, axes = get_subplots(2, 3, squeeze=False)
        assert axes.shape == (2, 3)

    def test_single(self):
        _fig, axes = get_subplots(1, 1)
        assert np.ndim(axes) == 0

    def test_ratios_and_spaces(self):
        _fig, axes = get_subplots(
            1, 3, wspaces=0.1, width_ratios=[1, 2, 3], height_ratios=[1], figsize=(8, 3)
        )
        assert len(axes) == 3
        _fig, axes = get_subplots(2, 2, wspaces=[0.1, 0.1], hspaces=[0.3], squeeze=False)
        assert axes.shape == (2, 2)


class TestSplitAx:
    def test_split(self, ax):
        axes = split_ax(ax, 1, 2)
        assert axes.shape == (2,)
        assert not ax.axison  # original axis switched off


class TestColorCycler:
    def test_cycles_and_per_ax_state(self, ax):
        _fig2, ax2 = plt.subplots()
        cycler = ColorCycler()
        first = cycler.next(ax=ax)
        second = cycler.next(ax=ax)
        assert first != second
        # new axes starts from the beginning again
        assert cycler.next(ax=ax2) == first


class TestJitter:
    def test_gaussian(self):
        np.random.seed(0)
        x = np.zeros(1000)
        out = GaussianJitter(scale=0.5).jitter(x)
        assert np.isclose(out.std(), 0.5, atol=0.1)

    def test_uniform(self):
        x = np.zeros(10000)
        out = UniformJitter(scale=1.0).jitter(x)
        assert out.min() >= -0.5
        assert out.max() <= 0.5

    def test_fixed(self):
        x = np.array([1.0, 2.0])
        assert np.array_equal(FixedJitter(offset=0.5).jitter(x), [1.5, 2.5])

    def test_jitter_data_dispatch(self):
        x = np.array([1.0, 2.0])
        assert np.array_equal(jitter_data(x, None), x)
        assert np.array_equal(jitter_data(x, ("fixed", 0.1)), x + 0.1)
        out = jitter_data(x, ("gaussian", 0.5))
        assert out.shape == x.shape
        out = jitter_data(x, ("uniform", 0.5))
        assert out.shape == x.shape
        with pytest.raises(ValueError, match="Invalid jitter type"):
            jitter_data(x, ("laplace", 0.5))

    def test_base_class_placeholder(self):
        # the base class names the hook the subclasses implement
        assert hasattr(Jitter, "jitter")
        with pytest.raises(NotImplementedError):
            Jitter().jitter(np.array([1.0, 2.0]))


class TestPrepareDataPlotUtils:
    def test_single_arg_unwrapped(self):
        out = prepare_data(np.array([1.0, np.nan, 3.0]))
        assert np.array_equal(out, [1.0, 3.0])

    def test_names_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match"):
            prepare_data(np.array([1.0]), np.array([2.0]), arg_names=["x"])

    def test_empty_raises_with_names(self):
        with pytest.raises(ValueError, match="\\['x'\\]"):
            prepare_data(np.array([np.nan, np.nan]), arg_names=["x"])

    def test_none_arg_allowed(self):
        out = prepare_data(np.array([1.0, 2.0]), None, arg_names=["x", "z"])
        assert np.array_equal(out[0], [1.0, 2.0])
        assert out[1] is None


class TestAxFillBetween:
    def test_fill_between_keeps_xlim(self, ax):
        ax.set_xlim(0, 10)
        ax_fill_between(1, 3, ax=ax)
        assert len(ax.collections) == 1
        assert ax.get_xlim() == (0.0, 10.0)

    def test_fill_betweenx_keeps_ylim(self, ax):
        ax.set_ylim(0, 10)
        ax_fill_betweenx(1, 3, ax=ax)
        assert len(ax.collections) == 1
        assert ax.get_ylim() == (0.0, 10.0)


class TestPlotLine:
    def test_vertical(self, ax):
        plot_line(x=5, ax=ax)
        assert len(ax.lines) == 1

    def test_horizontal(self, ax):
        plot_line(y=5, ax=ax)
        assert len(ax.lines) == 1

    def test_two_points(self, ax):
        plot_line(p1=(0, 0), p2=(1, 1), ax=ax)
        assert len(ax.lines) == 1

    def test_point_and_slope(self, ax):
        plot_line(p1=(0, 0), k=2, ax=ax)
        assert len(ax.lines) == 1

    def test_point_and_intercept(self, ax):
        plot_line(p1=(1, 3), b=1, ax=ax)
        assert len(ax.lines) == 1

    def test_slope_and_intercept(self, ax):
        plot_line(k=2, b=1, ax=ax)
        assert len(ax.lines) == 1

    def test_invalid_raises(self, ax):
        with pytest.raises(ValueError, match="Invalid input"):
            plot_line(ax=ax)


class TestPlotLogLine:
    def test_slope_one_line(self, ax):
        plot_log_line(k=1, b=0, range=(1, 100), ax=ax)
        line = ax.lines[-1]
        assert np.allclose(line.get_ydata(), line.get_xdata())

    def test_from_two_points(self, ax):
        # y = x^2 in log-log: points are already log10 values, slope 2
        plot_log_line(p1=(0, 0), p2=(2, 4), range=(1, 100), ax=ax)
        line = ax.lines[-1]
        xx = line.get_xdata()
        assert np.allclose(line.get_ydata(), xx**2)

    def test_linear_input_converted(self, ax):
        plot_log_line(p1=(10, 100), p2=(100, 10000), is_input_log=False, range=(10, 1000), ax=ax)
        line = ax.lines[-1]
        assert np.allclose(line.get_ydata(), line.get_xdata() ** 2)

    def test_no_input_raises(self, ax):
        with pytest.raises(ValueError, match="p1 is missing"):
            plot_log_line(range=(1, 10), ax=ax)
        with pytest.raises(ValueError, match="need p2 or k or b"):
            plot_log_line(p1=(1, 1), range=(1, 10), ax=ax)


class TestImshow:
    def test_mask_sets_nan(self, ax):
        X = np.arange(12, dtype=float).reshape(3, 4)
        mask = np.ones_like(X, dtype=bool)
        mask[1, 1] = False
        im = imshow(X, ax=ax, mask=mask)
        arr = im.get_array()
        if np.ma.isMaskedArray(arr):
            arr = arr.filled(np.nan)
        assert np.isnan(arr[1, 1])
        assert not np.isnan(arr[0, 0])

    def test_percentile_limits(self, ax):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(50, 50))
        im = imshow(X, ax=ax, pmin=5, pmax=95)
        assert np.isclose(im.get_clim()[0], np.percentile(X, 5))
        assert np.isclose(im.get_clim()[1], np.percentile(X, 95))

    def test_pmin_ignored_when_vmin_given(self, ax, capsys):
        X = np.ones((5, 5))
        imshow(X, ax=ax, pmin=5, vmin=0.0, pmax=95, vmax=2.0)
        assert "pmin is ignored" in capsys.readouterr().out


class TestPlotHist:
    def test_basic(self, ax):
        rng = np.random.default_rng(2)
        out = plot_hist(rng.normal(size=300), ax=ax, return_data=True)
        assert len(out) == 3
        _a, sm, data = out
        assert sm is None
        assert set(data.keys()) == {"N", "edges", "centers", "lower", "upper"}
        assert data["N"].sum() == 300

    def test_z_coloring(self, ax):
        rng = np.random.default_rng(3)
        x = rng.normal(size=300)
        z = x * 2
        _a, sm = plot_hist(x, z=z, cmap="viridis", ax=ax)
        assert sm is not None

    def test_density(self, ax):
        rng = np.random.default_rng(4)
        _a, _sm, data = plot_hist(rng.normal(size=500), ax=ax, density=True, return_data=True)
        # density histogram integrates to ~1
        widths = np.diff(data["edges"])
        assert np.isclose((data["N"] * widths).sum(), 1.0, atol=0.05)


class TestTrendHelpers:
    def test_get_y_statistic_dispatch(self):
        assert _trend_get_y_statistic(None, None) == ([], None)
        assert _trend_get_y_statistic("q", None) == (["q:0.16", "q:0.84"], (0.16, 0.84))
        assert _trend_get_y_statistic("sigma", None) == (["std"], 1)
        assert _trend_get_y_statistic("std_mean", None) == (["std_mean"], 1)
        assert _trend_get_y_statistic("std_median", None) == (["std_median"], 1)
        with pytest.raises(ValueError, match="not supported"):
            _trend_get_y_statistic("mode", None)

    def test_lower_upper_dispatch(self):
        y_bin = np.array([2.0])
        statistic = {
            "y_q:0.16": np.array([1.0]),
            "y_q:0.84": np.array([3.0]),
            "y_std": np.array([1.0]),
            "y_std_mean": np.array([0.5]),
            "y_std_median": np.array([0.7]),
        }
        low, up = _trend_get_lower_upper(y_bin, "q", (0.16, 0.84), statistic)
        assert low[0] == 1.0
        assert up[0] == 3.0

        low, up = _trend_get_lower_upper(y_bin, "s", 2, statistic)
        assert low[0] == 0.0
        assert up[0] == 4.0

        low, up = _trend_get_lower_upper(y_bin, "std_mean", 1, statistic)
        assert low[0] == 1.5
        assert up[0] == 2.5

        low, up = _trend_get_lower_upper(y_bin, "std_median", 1, statistic)
        assert low[0] == pytest.approx(1.3)
        assert up[0] == pytest.approx(2.7)

        # Tukey fences use the quantile VALUES, not the probabilities
        stat_iqr = {"y_q:0.25": np.array([1.0]), "y_q:0.75": np.array([3.0])}
        low, up = _trend_get_lower_upper(y_bin, "iqr", (0.25, 0.75, 1.5), stat_iqr)
        assert low[0] == -2.0
        assert up[0] == 6.0

        with pytest.raises(ValueError, match="not supported"):
            _trend_get_lower_upper(y_bin, "mode", None, statistic)


class TestPlotTrend:
    def test_default(self, ax):
        x, y = make_xy()
        plot_trend(x, y, bins=10, ax=ax)
        assert len(ax.lines) >= 1
        assert len(ax.containers) >= 1  # errorbars

    def test_mean_methods(self, ax):
        x, y = make_xy()
        plot_trend(x, y, bins=10, x_method="mean", y_method="mean", yerr_method="std", ax=ax)
        assert len(ax.lines) >= 1

    def test_fbetween(self, ax):
        x, y = make_xy()
        plot_trend(x, y, bins=10, fbetween_method="quantile", ax=ax)
        assert len(ax.collections) >= 1

    def test_fbetween_bad_policies(self, ax):
        x, y = make_xy()
        plot_trend(x, y, bins=10, fbetween_method="quantile", fbetween_bad_policy="skip", ax=ax)
        plot_trend(x, y, bins=10, fbetween_method="quantile", fbetween_bad_policy="zero", ax=ax)
        with pytest.raises(ValueError, match="not supported"):
            plot_trend(
                x, y, bins=10, fbetween_method="quantile", fbetween_bad_policy="other", ax=ax
            )

    def test_x_interval(self, ax):
        x, y = make_xy()
        plot_trend(x, y, bins=5, is_x_interval=True, ax=ax)
        assert len(ax.containers) >= 1

    def test_x_interval_no_y_method_warns(self, ax, capsys):
        x, y = make_xy()
        plot_trend(x, y, bins=5, is_x_interval=True, y_method=None, yerr_method="quantile", ax=ax)
        assert "skip the yerr plot" in capsys.readouterr().out

    def test_sigma_requires_y_method(self, ax):
        x, y = make_xy()
        with pytest.raises(ValueError, match="y_method is None"):
            plot_trend(x, y, bins=5, y_method=None, yerr_method="sigma", ax=ax)

    def test_bad_x_method(self, ax):
        x, y = make_xy()
        with pytest.raises(ValueError, match="x_method"):
            plot_trend(x, y, bins=5, x_method="mode", ax=ax)

    def test_bad_y_method(self, ax):
        x, y = make_xy()
        with pytest.raises(ValueError, match="y_method"):
            plot_trend(x, y, bins=5, y_method="mode", ax=ax)

    def test_iqr_fences_reasonable(self, ax):
        # end-to-end: IQR fences on standard normal data
        rng = np.random.default_rng(5)
        x = rng.uniform(0, 10, 3000)
        y = rng.normal(0, 1, 3000)
        plot_trend(x, y, bins=5, y_method="median", yerr_method="iqr", ax=ax)


class TestPlotScatter:
    def test_basic(self, ax):
        x, y = make_xy()
        plot_scatter(x, y, ax=ax)
        assert len(ax.collections) == 1

    def test_with_z_colorbar(self, ax):
        rng = np.random.default_rng(6)
        x, y = make_xy(seed=6)
        z = rng.normal(size=x.size)
        plot_scatter(x, y, z=z, ax=ax, with_colorbar=True)
        assert len(ax.collections) == 1  # the scatter
        assert len(ax.figure.axes) == 2  # main axes + colorbar axes

    def test_with_errors(self, ax):
        x, y = make_xy(n=100)
        xerr = np.full_like(x, 0.1)
        yerr = np.full_like(x, 0.2)
        plot_scatter(x, y, xerr=xerr, yerr=yerr, ax=ax)
        assert len(ax.containers) >= 1

    def test_asymmetric_errors_with_z(self, ax):
        # the colored error bars accept the (2, N) convention as well
        x, y = make_xy(n=20, seed=21)
        z = np.linspace(0, 1, 20)
        xerr = np.vstack([np.full(20, 0.1), np.full(20, 0.2)])
        plot_scatter(x, y, z=z, xerr=xerr, ax=ax)
        assert len(ax.containers) == 20  # one errorbar per point

    def test_jitter_and_line(self, ax):
        x, y = make_xy(n=100)
        plot_scatter(x, y, x_jitter=("fixed", 0.05), linestyle="--", ax=ax)
        assert len(ax.lines) >= 1

    def test_kde_z(self, ax):
        rng = np.random.default_rng(7)
        x = rng.normal(size=300)
        y = rng.normal(size=300)
        plot_scatter(x, y, is_z_kde=True, ax=ax, with_colorbar=True)
        assert len(ax.collections) >= 1

    def test_c_and_color_warning(self, ax, capsys):
        x, y = make_xy()
        plot_scatter(x, y, color="red", c="blue", ax=ax)
        assert "c is ignored" in capsys.readouterr().out


class TestPlotCorner:
    def test_corner(self):
        rng = np.random.default_rng(8)
        fig = plot_corner(
            rng.normal(size=(500, 3)),
            labels=["a", "b", "c"],
            show_titles=True,
            quantiles=[0.16, 0.5, 0.84],
        )
        assert fig is not None


class TestPlotContour:
    def test_contour(self, ax):
        rng = np.random.default_rng(9)
        plot_contour(rng.normal(size=500), rng.normal(size=500), ax=ax)
        assert ax.has_data()

    @staticmethod
    def _collections(ax) -> list[str]:
        return [type(c).__name__ for c in ax.collections]

    def test_axes_content(self, ax):
        # data points, the white base fill, the density pcolor and the
        # contour lines; the line levels are the mass-fraction thresholds
        # of the density
        rng = np.random.default_rng(21)
        x, y = rng.normal(size=(2, 500))
        plot_contour(x, y, ax=ax, levels=3)
        assert len(ax.lines) == 1
        kinds = self._collections(ax)
        assert kinds.count("PolyQuadMesh") == 1
        assert kinds.count("QuadContourSet") == 2
        H, x_edges, y_edges = density_2d(x, y, bins=20)
        lines = [c for c in ax.collections if type(c).__name__ == "QuadContourSet"][-1]
        np.testing.assert_allclose(lines.levels, contour_levels(H, levels=3))
        assert ax.get_xlim() == (x_edges[0], x_edges[-1])
        assert ax.get_ylim() == (y_edges[0], y_edges[-1])

    def test_variants(self, ax):
        rng = np.random.default_rng(22)
        x, y = rng.normal(size=(2, 400))
        plot_contour(x, y, ax=ax, fill_contours=True)
        kinds = self._collections(ax)
        assert kinds.count("QuadContourSet") == 3
        assert kinds.count("PolyQuadMesh") == 0
        plt.close(ax.figure)

        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, no_fill_contours=True)
        assert self._collections(ax).count("QuadContourSet") == 1
        plt.close(_fig)

        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, plot_density=False, plot_contours=False)
        assert not ax.collections
        plt.close(_fig)

        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, plot_datapoints=False, kde_smooth=True)
        assert not ax.lines
        assert self._collections(ax).count("PolyQuadMesh") == 1
        plt.close(_fig)

        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, smooth=1.0, levels=[0.2, 0.6], weights=rng.uniform(0.5, 2, 400))
        lines = [c for c in ax.collections if type(c).__name__ == "QuadContourSet"][-1]
        assert len(lines.levels) == 2
        plt.close(_fig)

    def test_validation(self, ax):
        x, y = make_xy(n=100)
        with pytest.raises(ValueError, match="cannot be set at the same time"):
            plot_contour(x, y, ax=ax, kde_smooth=True, smooth=1.0)
        with pytest.raises(ValueError, match=r"len\(weights\)"):
            plot_contour(x, y, ax=ax, weights=np.ones(10))
        with pytest.raises(ValueError, match="No finite samples"):
            plot_contour([np.nan, np.inf], [1.0, 2.0], ax=ax)
        # non-finite samples are dropped, not plotted
        x = x.astype(float)
        x[:5] = np.nan
        plot_contour(x, y, ax=ax)
        assert len(ax.lines[0].get_xdata()) == 95


class TestPlotHeatmap:
    def test_pcolor(self, ax):
        rng = np.random.default_rng(10)
        x, y = make_xy(seed=10)
        z = rng.normal(size=x.size)
        qm = plot_heatmap(x, y, z, ax=ax, bins=8)
        assert qm is not None

    def test_contour_with_clabel(self, ax):
        rng = np.random.default_rng(11)
        x, y = make_xy(seed=11)
        z = rng.normal(size=x.size)
        cont = plot_heatmap(x, y, z, ax=ax, bins=8, map_kind="contour", set_clabel=True)
        assert cont is not None

    def test_bad_map_kind(self, ax):
        x, y = make_xy(n=100)
        with pytest.raises(ValueError, match="map_kind"):
            plot_heatmap(x, y, x, ax=ax, map_kind="wireframe", bins=5)


class TestPlotSampleToPoint:
    def test_mean_std(self, ax):
        x, y = make_xy()
        plot_sample_to_point(x, y, ax=ax)
        assert len(ax.containers) == 1

    def test_median_quantile(self, ax):
        x, y = make_xy()
        plot_sample_to_point(x, y, center_type="median", error_type="quantile", ax=ax)
        assert len(ax.containers) == 1

    def test_bad_center_type(self, ax):
        x, y = make_xy(n=50)
        with pytest.raises(ValueError, match="center_type"):
            plot_sample_to_point(x, y, center_type="mode", ax=ax)

    def test_bad_error_type(self, ax):
        x, y = make_xy(n=50)
        with pytest.raises(ValueError, match="error_type"):
            plot_sample_to_point(x, y, error_type="sem", ax=ax)


class TestPlotErrorbar:
    def test_without_c(self, ax):
        x, y = make_xy(n=50)
        plot_errorbar(x, y, yerr=np.full_like(x, 0.1), ax=ax)
        assert len(ax.containers) == 1

    def test_with_c(self, ax):
        rng = np.random.default_rng(12)
        x, y = make_xy(n=30, seed=12)
        c = rng.normal(size=30)
        _ax_out, sm = plot_errorbar(x, y, c=c, yerr=np.full_like(x, 0.1), with_colorbar=True, ax=ax)
        assert sm is not None

    def test_color_in_kwargs_warns(self, ax, capsys):
        x, y = make_xy(n=10)
        plot_errorbar(x, y, c=x, color="red", ax=ax)
        assert "overridden" in capsys.readouterr().out

    def test_str_norm(self, ax):
        x = np.linspace(0.1, 1, 20)
        y = 2 * x
        # the Normalize of the named scale, bounded by the c extrema
        _ax_out, sm = plot_errorbar(x, y, c=x, norm="log", ax=ax)
        assert isinstance(sm.norm, matplotlib.colors.LogNorm)
        assert (sm.norm.vmin, sm.norm.vmax) == (pytest.approx(0.1), pytest.approx(1))
        # explicit bounds
        _ax_out, sm = plot_errorbar(x, y, c=x, norm="log", vmin=0.2, vmax=0.8, ax=ax)
        assert (sm.norm.vmin, sm.norm.vmax) == (pytest.approx(0.2), pytest.approx(0.8))

    def test_unknown_norm_name(self, ax):
        x = np.linspace(0.1, 1, 20)
        with pytest.raises(ValueError, match="Invalid norm str name"):
            plot_errorbar(x, 2 * x, c=x, norm="nope", ax=ax)

    def test_asymmetric_xerr_with_c(self, ax):
        # the (2, N) convention of the plain ax.errorbar path also works
        # with the per-point colored path
        x = np.arange(5.0)
        low, up = np.full(5, 0.1), np.full(5, 0.2)
        plot_errorbar(x, np.zeros(5), c=x, xerr=np.vstack([low, up]), ax=ax)
        assert len(ax.containers) == 5
        (segments,) = _bar_segments(ax.containers[2])
        np.testing.assert_allclose(segments, [[1.9, 0.0], [2.2, 0.0]])

    def test_bad_xerr_shape_with_c(self, ax):
        x = np.arange(5.0)
        with pytest.raises(ValueError, match=r"\(2, N\) array"):
            plot_errorbar(x, np.zeros(5), c=x, xerr=np.ones((5, 2)), ax=ax)


class TestPlotVolcano:
    def test_volcano(self, ax):
        rng = np.random.default_rng(13)
        y = rng.normal(size=300)
        x_lst = [0.8 * y + 0.3 * rng.normal(size=300) for _ in range(3)]
        plot_volcano(x_lst, y, ax=ax)
        assert ax.get_xlim() == (-1.0, 1.0)
        assert len(ax.collections) >= 1


class TestPlotConfusionMatrix:
    def test_confusion_matrix(self, ax):
        rng = np.random.default_rng(14)
        y_A = rng.integers(0, 2, 100)
        y_B = y_A.copy()
        idx = rng.choice(100, 10, replace=False)
        y_B[idx] = 1 - y_B[idx]  # 10% disagreement
        plot_confusion_matrix(y_A, y_B, labels=["no", "yes"], ax=ax)
        assert ax.has_data()
        assert len(ax.texts) == 12  # 4 main + 8 conditional

    def test_default_labels_and_axis(self):
        rng = np.random.default_rng(15)
        y_A = rng.integers(0, 3, 100)
        plot_confusion_matrix(y_A, y_A)  # current axes, generated labels
        assert plt.gca().has_data()


class TestDefaultAxesBranches:
    """Exercise the ax=None -> plt.gca() defaults of the plotting API."""

    def test_plot_trend_uses_gca(self):
        x, y = make_xy(n=200)
        plot_trend(x, y, bins=5)
        assert plt.gca().has_data()
        plt.close("all")

    def test_plot_trend_median_x_and_statistic_free(self):
        # y_method/yerr/fbetween all disabled: nothing is drawn
        x, y = make_xy(n=300)
        plot_trend(
            x, y, bins=5, x_method="median", y_method=None, yerr_method=None, fbetween_method=None
        )
        assert len(plt.gca().lines) == 0
        plt.close("all")

    def test_plot_scatter_uses_gca_and_c_kwarg(self):
        x, y = make_xy(n=100)
        plot_scatter(x, y, c="blue")
        assert len(plt.gca().collections) == 1
        plt.close("all")

    def test_plot_scatter_kde_ignored_with_z(self, capsys):
        rng = np.random.default_rng(16)
        x, y = make_xy(n=200, seed=16)
        z = rng.normal(size=x.size)
        plot_scatter(x, y, z=z, is_z_kde=True, ax=None)
        assert "is_z_kde is ignored" in capsys.readouterr().out
        plt.close("all")

    def test_plot_scatter_color_ignored_with_z(self, capsys):
        rng = np.random.default_rng(17)
        x, y = make_xy(n=200, seed=17)
        z = rng.normal(size=x.size)
        plot_scatter(x, y, z=z, color="red")
        assert "color is ignored" in capsys.readouterr().out
        plt.close("all")

    def test_plot_scatter_smooth_z(self):
        rng = np.random.default_rng(18)
        x = rng.uniform(0, 10, 200)
        y = rng.uniform(0, 10, 200)
        z = 2 * x + y
        plot_scatter(x, y, z=z, if_smooth_z=True, n_smooth=10)
        assert len(plt.gca().collections) == 1
        plt.close("all")

    def test_other_gca_defaults(self):
        rng = np.random.default_rng(19)
        x, y = make_xy(n=200, seed=19)
        plot_contour(x, y)
        assert plt.gca().has_data()
        plt.close("all")

        plot_heatmap(x, y, x, bins=5)
        assert plt.gca().has_data()
        plt.close("all")

        plot_sample_to_point(x, y, center_type="median", error_type="quantile")
        assert len(plt.gca().containers) == 1
        plt.close("all")

        plot_errorbar(x, y)
        assert len(plt.gca().containers) == 1
        plt.close("all")

        y_flat = rng.normal(size=200)
        plot_volcano([0.8 * y_flat + 0.2 * rng.normal(size=200)], y_flat)
        assert plt.gca().has_data()
        plt.close("all")

    def test_ax_magic_uses_gca(self):
        plt.figure()
        ax_fill_between(1, 2)
        ax_fill_betweenx(1, 2)
        assert len(plt.gca().collections) == 2
        plt.close("all")

    def test_plot_map_uses_gca(self):
        plt.figure()
        im = imshow(np.random.default_rng(20).normal(size=(5, 5)))
        assert im is not None
        plt.close("all")


class TestJitterSeeding:
    def test_gaussian_jitter_random_state(self):
        x = np.arange(10, dtype=float)
        a = GaussianJitter(scale=0.5, random_state=0).jitter(x)
        b = GaussianJitter(scale=0.5, random_state=0).jitter(x)
        np.testing.assert_array_equal(a, b)

    def test_uniform_jitter_random_state(self):
        x = np.arange(10, dtype=float)
        a = UniformJitter(scale=0.5, random_state=0).jitter(x)
        b = UniformJitter(scale=0.5, random_state=0).jitter(x)
        np.testing.assert_array_equal(a, b)
