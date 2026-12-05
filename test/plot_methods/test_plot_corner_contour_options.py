from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")

import astropy.units as u
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

from asa.binning_methods import contour_levels, density_2d
from asa.dataset import Dataset
from asa.plot_methods import plot_contour, plot_corner
from asa.weighted_statistic import quantile

TOO_FEW_POINTS = "Too few points to create valid contours"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def samples3():
    return np.random.default_rng(0).normal(size=(500, 3))


@pytest.fixture
def samples2(samples3):
    return samples3[:, :2]


def axes_grid(fig, K: int) -> np.ndarray:
    """The K*K panels of a corner plot, indexed [row i, column j]."""
    return np.array(fig.axes).reshape((K, K))


def histogram_values(ax) -> np.ndarray:
    """The bin densities of the step histogram on a diagonal panel."""
    return ax.patches[0].get_xy()[1:-1:2, 1]


def is_vline(line) -> bool:
    """Whether a Line2D is an axvline (two points of equal x, no marker)."""
    x = np.asarray(line.get_xdata())
    return x.size == 2 and x[0] == x[1] and line.get_marker() == "None"


def is_hline(line) -> bool:
    """Whether a Line2D is an axhline (two points of equal y, no marker)."""
    y = np.asarray(line.get_ydata())
    return y.size == 2 and y[0] == y[1] and line.get_marker() == "None"


def vlines(ax) -> list[float]:
    """The x positions of the vertical reference lines of ax."""
    return [float(line.get_xdata()[0]) for line in ax.lines if is_vline(line)]


def hlines(ax) -> list[float]:
    """The y positions of the horizontal reference lines of ax."""
    return [float(line.get_ydata()[0]) for line in ax.lines if is_hline(line)]


def dashed_xs(ax) -> list[float]:
    """The x positions of the dashed lines of ax."""
    return [float(line.get_xdata()[0]) for line in ax.lines if line.get_linestyle() == "--"]


def markers(ax, marker: str) -> np.ndarray:
    """The points of the marker-only lines of ax drawn with `marker`."""
    points = [line.get_xydata() for line in ax.lines if line.get_marker() == marker]
    return np.vstack(points) if points else np.empty((0, 2))


def contour_sets(ax) -> list:
    """The contour sets of ax in draw order."""
    return [c for c in ax.collections if type(c).__name__ == "QuadContourSet"]


def meshes(ax) -> list:
    """The pcolor meshes of ax."""
    return [c for c in ax.collections if type(c).__name__ == "PolyQuadMesh"]


def quantile_title(x: np.ndarray, label: str | None, fmt_spec: str) -> str:
    """The title plot_corner builds from the 16 / 50 / 84 % quantiles of x."""
    fmt = f"{{0:{fmt_spec}}}".format
    q_16, q_50, q_84 = quantile(x, q=[0.16, 0.5, 0.84])
    title = rf"${{{fmt(q_50)}}}_{{-{fmt(q_50 - q_16)}}}^{{+{fmt(q_84 - q_50)}}}$"
    return title if label is None else f"{label} = {title}"


def panel_levels(fig) -> np.ndarray:
    """The contour-line levels of the lower-left 2-D panel of a corner figure."""
    return np.asarray(contour_sets(fig.axes[2])[-1].levels)


class TestCornerLabels:
    def test_labels_are_the_axis_labels(self, samples2):
        grid = axes_grid(plot_corner(samples2, labels=["a", "b"]), 2)
        assert grid[1, 0].get_xlabel() == "a"
        assert grid[1, 0].get_ylabel() == "b"
        # the last diagonal carries its own label as an x label
        assert grid[1, 1].get_xlabel() == "b"
        assert grid[0, 0].get_xlabel() == ""
        # no titles unless asked for
        assert grid[0, 0].get_title() == ""

    def test_labels_as_titles(self, samples3):
        grid = axes_grid(
            plot_corner(samples3, labels=["p", "q", "r"], show_titles=True, title_fmt=None), 3
        )
        assert [grid[i, i].get_title() for i in range(3)] == ["p", "q", "r"]

    def test_titles_with_the_quantile_errors(self, samples3):
        grid = axes_grid(plot_corner(samples3, labels=["p", "q", "r"], show_titles=True), 3)
        for i, label in enumerate(["p", "q", "r"]):
            assert grid[i, i].get_title() == quantile_title(samples3[:, i], label, ".2f")
        assert grid[0, 0].get_title() == "p = ${-0.13}_{-0.92}^{+0.95}$"
        # without labels the title is the number alone
        grid = axes_grid(plot_corner(samples3, show_titles=True, title_fmt=".1f"), 3)
        assert [grid[i, i].get_title() for i in range(3)] == [
            quantile_title(samples3[:, i], None, ".1f") for i in range(3)
        ]

    def test_title_and_label_kwargs(self, samples2):
        grid = axes_grid(
            plot_corner(
                samples2,
                labels=["a", "b"],
                label_kwargs={"fontsize": 9, "color": "r"},
                show_titles=True,
                title_kwargs={"fontsize": 14},
            ),
            2,
        )
        for ax in (grid[1, 0], grid[1, 1]):
            assert ax.xaxis.label.get_fontsize() == 9
            assert mcolors.same_color(ax.xaxis.label.get_color(), "r")
        assert grid[0, 0].title.get_fontsize() == 14

    def test_dataframe_columns_are_the_default_labels(self, samples2):
        frame = pd.DataFrame({"m": samples2[:, 0], "s": samples2[:, 1]})
        fig = plot_corner(frame, show_titles=True, title_fmt=None)
        grid = axes_grid(fig, 2)
        assert [grid[i, i].get_title() for i in range(2)] == ["m", "s"]
        assert grid[1, 1].get_xlabel() == "s"
        # explicit labels win over the columns
        grid = axes_grid(plot_corner(frame, labels=["p", "q"], show_titles=True, title_fmt=None), 2)
        assert [grid[i, i].get_title() for i in range(2)] == ["p", "q"]

    def test_1d_sample_with_a_label(self, samples2):
        fig = plot_corner(samples2[:, 0], labels=["a"], show_titles=True)
        grid = axes_grid(fig, 1)
        assert grid[0, 0].get_title() == quantile_title(samples2[:, 0], "a", ".2f")

    def test_labels_too_short_raise(self, samples3):
        with pytest.raises(ValueError, match="Dimension mismatch"):
            plot_corner(samples3, labels=["a", "b"])

    def test_labels_too_long_raise(self, samples2):
        with pytest.raises(ValueError, match="Dimension mismatch"):
            plot_corner(samples2, labels=["a", "b", "c"])


class TestCornerFacadeUnits:
    def test_dataset_labels_carry_the_units(self, samples2):
        ds = Dataset(samples2, ["x0", "x1"], ["x0 label", "x1 label"], units={"x0": u.km})
        grid = axes_grid(ds.corner(["x0", "x1"]), 2)
        assert grid[1, 0].get_xlabel() == "x0 label $\\mathrm{km}$"
        assert grid[1, 0].get_ylabel() == "x1 label"
        fig = ds.corner(["x0", "x1"], show_titles=True, title_fmt=None)
        grid = axes_grid(fig, 2)
        assert [grid[i, i].get_title() for i in range(2)] == ["x0 label $\\mathrm{km}$", "x1 label"]


class TestCornerTruths:
    def test_one_truth_line_per_dimension(self, samples2):
        truths = [0.3, -0.2]
        grid = axes_grid(plot_corner(samples2, truths=truths), 2)
        for i, truth in enumerate(truths):
            line = grid[i, i].lines[0]
            assert vlines(grid[i, i]) == [truth]
            assert mcolors.same_color(line.get_color(), "#4682b4")
            assert line.get_linestyle() == "-"

    def test_truth_marker_and_lines_in_the_panels(self, samples3):
        truths = [0.1, None, -0.2]
        grid = axes_grid(plot_corner(samples3, truths=truths, truth_color="C1"), 3)
        # the None entry: no line on its diagonal
        assert vlines(grid[1, 1]) == []
        # a panel needs both truths for the marker, each truth for its own line
        panel_10 = grid[1, 0]
        assert markers(panel_10, "s").size == 0
        assert vlines(panel_10) == [0.1]
        assert hlines(panel_10) == []
        panel_20 = grid[2, 0]
        np.testing.assert_array_equal(markers(panel_20, "s"), [[0.1, -0.2]])
        assert vlines(panel_20) == [0.1]
        assert hlines(panel_20) == [-0.2]
        for line in panel_20.lines[1:]:
            assert mcolors.same_color(line.get_color(), "C1")


class TestCornerQuantiles:
    def test_quantile_lines(self, samples2):
        quantiles = [0.1, 0.5, 0.9]
        grid = axes_grid(plot_corner(samples2, quantiles=quantiles), 2)
        for i in range(2):
            np.testing.assert_allclose(dashed_xs(grid[i, i]), quantile(samples2[:, i], q=quantiles))
        # only the diagonals carry them
        assert dashed_xs(grid[1, 0]) == []
        # none unless asked for
        grid = axes_grid(plot_corner(samples2), 2)
        assert dashed_xs(grid[0, 0]) == []
        assert len(grid[0, 0].lines) == 0

    def test_quantile_lines_follow_the_weights(self, samples2):
        weights = np.where(samples2[:, 0] < 0, 10.0, 0.01)
        weighted = axes_grid(plot_corner(samples2, weights=weights, quantiles=[0.5]), 2)[0, 0]
        plain = axes_grid(plot_corner(samples2, quantiles=[0.5]), 2)[0, 0]
        assert dashed_xs(weighted)[0] < -0.3
        assert abs(dashed_xs(plain)[0]) < 0.3


class TestCornerRange:
    def test_pairs_per_dimension(self, samples2):
        grid = axes_grid(plot_corner(samples2, range=[(-3, 3), (0, 6)]), 2)
        assert grid[0, 0].get_xlim() == (-3.0, 3.0)
        assert grid[1, 1].get_xlim() == (0.0, 6.0)
        assert grid[1, 0].get_xlim() == (-3.0, 3.0)
        assert grid[1, 0].get_ylim() == (0.0, 6.0)
        # a reversed pair is sorted
        grid = axes_grid(plot_corner(samples2, range=[(3, -3), None]), 2)
        assert grid[0, 0].get_xlim() == (-3.0, 3.0)

    def test_mixed_entries(self, samples2):
        grid = axes_grid(plot_corner(samples2, range=["auto", None]), 2)
        np.testing.assert_allclose(grid[0, 0].get_xlim(), np.percentile(samples2[:, 0], [1, 99]))
        np.testing.assert_allclose(
            grid[1, 1].get_xlim(), [samples2[:, 1].min(), samples2[:, 1].max()]
        )

    def test_fraction_entries(self, samples2):
        grid = axes_grid(plot_corner(samples2, range=[0.5, 0.9]), 2)
        np.testing.assert_allclose(grid[0, 0].get_xlim(), np.percentile(samples2[:, 0], [25, 75]))
        np.testing.assert_allclose(grid[1, 1].get_xlim(), np.percentile(samples2[:, 1], [5, 95]))

    def test_a_single_pair_is_not_a_range_form(self, samples2):
        # one [min, max] pair for all dimensions is not a form the docstring
        # offers; for K=2 it reads as two fractions and is rejected
        with pytest.raises(ValueError, match="Quantiles must be between 0 and 1"):
            plot_corner(samples2, range=[-3, 3])


class TestCornerBins:
    def test_int_and_per_dimension_bins(self, samples2):
        grid = axes_grid(plot_corner(samples2, bins=8), 2)
        assert histogram_values(grid[0, 0]).size == 8
        assert histogram_values(grid[1, 1]).size == 8
        grid = axes_grid(plot_corner(samples2, bins=[5, 12]), 2)
        assert histogram_values(grid[0, 0]).size == 5
        assert histogram_values(grid[1, 1]).size == 12
        # the 2-D panel grid follows the pair: (rows, columns) = (bins of y, bins of x)
        assert np.asarray(meshes(grid[1, 0])[0].get_array()).shape == (12, 5)

    def test_hist_bin_factor_multiplies_the_1d_bins_only(self, samples2):
        grid = axes_grid(plot_corner(samples2, bins=10, hist_bin_factor=2), 2)
        assert histogram_values(grid[0, 0]).size == 20
        assert np.asarray(meshes(grid[1, 0])[0].get_array()).shape == (10, 10)
        grid = axes_grid(plot_corner(samples2, bins=10, hist_bin_factor=[1, 3]), 2)
        assert histogram_values(grid[0, 0]).size == 10
        assert histogram_values(grid[1, 1]).size == 30

    def test_hist_bin_factor_leaves_the_smoothed_density_on_bins(self, samples2):
        # the KDE / smoothed 1-D curves are built on `bins`; the factor scales the step histogram only
        ax = axes_grid(plot_corner(samples2, smooth1d=1.0, bins=10, hist_bin_factor=2), 2)[0, 0]
        assert len(ax.lines[0].get_ydata()) == 2 * 10
        ax = axes_grid(plot_corner(samples2, kde_smooth1d=True, bins=10, hist_bin_factor=2), 2)[
            0, 0
        ]
        assert len(ax.lines[0].get_ydata()) == 2 * 10

    @pytest.mark.parametrize("bins", [0, -1, [0, 5]])
    def test_non_positive_bins_raise(self, samples2, bins):
        with pytest.raises(ValueError, match="must be positive"):
            plot_corner(samples2, bins=bins)


class TestCornerSmoothing:
    @pytest.mark.parametrize("kwargs", [{}, {"smooth": 1.0}, {"kde_smooth": True}])
    def test_panel_levels_follow_the_density(self, samples2, kwargs):
        x, y = samples2[:, 0], samples2[:, 1]
        fig = plot_corner(samples2, **kwargs)
        H, _, _ = density_2d(x, y, range=[[x.min(), x.max()], [y.min(), y.max()]], **kwargs)
        np.testing.assert_array_equal(panel_levels(fig), contour_levels(H, levels=5))

    def test_smoothing_changes_the_panel_levels(self, samples2):
        plain = panel_levels(plot_corner(samples2))
        assert not np.array_equal(panel_levels(plot_corner(samples2, smooth=1.0)), plain)
        assert not np.array_equal(panel_levels(plot_corner(samples2, kde_smooth=True)), plain)

    def test_smooth1d_and_kde_smooth1d_curves(self, samples2):
        x = samples2[:, 0]
        ax = axes_grid(plot_corner(samples2, smooth1d=1.0, bins=10), 2)[0, 0]
        assert len(ax.patches) == 0
        assert len(ax.lines) == 1
        n, _edges = np.histogram(x, bins=10, range=(x.min(), x.max()), density=True)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), np.repeat(gaussian_filter(n, 1.0), 2))
        ax = axes_grid(plot_corner(samples2, kde_smooth1d=True, bins=10), 2)[0, 0]
        _n, edges = np.histogram(x, bins=10, range=(x.min(), x.max()))
        kde = gaussian_kde(x)((edges[:-1] + edges[1:]) / 2)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), np.repeat(kde, 2))

    def test_kde_smooth_with_smooth_raises(self, samples2):
        with pytest.raises(ValueError, match="cannot be set at the same time"):
            plot_corner(samples2, kde_smooth=True, smooth=1.0)


class TestCornerLayout:
    def test_reverse_moves_the_wide_margin(self, samples3):
        def margins(fig) -> tuple[float, float]:
            fig.canvas.draw()
            positions = [ax.get_position() for ax in fig.axes]
            return min(p.x0 for p in positions), 1 - max(p.x1 for p in positions)

        left, right = margins(plot_corner(samples3))
        left_rev, right_rev = margins(plot_corner(samples3, reverse=True))
        # the labelled side (bottom-left, or top-right when reversed) is wide
        assert left > right
        assert left_rev < right_rev
        assert left_rev == pytest.approx(right)
        assert right_rev == pytest.approx(left)

    def test_reverse_panel_positions(self, samples2):
        grid = axes_grid(plot_corner(samples2, labels=["a", "b"], reverse=True), 2)
        top_right = grid[0, 1]
        assert len(top_right.lines) == 1
        assert len(contour_sets(top_right)) == 2
        assert top_right.get_xlabel() == "a"
        assert top_right.get_ylabel() == "b"
        assert top_right.xaxis.get_ticks_position() == "top"
        assert top_right.yaxis.get_ticks_position() == "right"
        # the lower triangle is blank; the last dimension's histogram sits top left
        assert not grid[1, 0].get_frame_on()
        assert grid[0, 0].get_title() == "b"
        np.testing.assert_allclose(
            grid[1, 1].get_xlim(), [samples2[:, 0].min(), samples2[:, 0].max()]
        )

    def test_figure_size_and_dpi(self, samples2, samples3):
        fig = plot_corner(samples2, dpi=50)
        assert fig.dpi == 50
        # 2-inch square panels, 5 % gaps and a 1.0 / 0.4-inch margin pair
        np.testing.assert_allclose(fig.get_size_inches(), [5.5, 5.5])
        fig = plot_corner(samples3)
        assert fig.dpi == plt.rcParams["figure.dpi"]
        np.testing.assert_allclose(fig.get_size_inches(), [7.6, 7.6])

    def test_max_n_ticks(self, samples2):
        default = axes_grid(plot_corner(samples2), 2)[1, 0]
        few = axes_grid(plot_corner(samples2, max_n_ticks=2), 2)[1, 0]
        assert 0 < len(few.get_xticks()) < len(default.get_xticks())
        none = axes_grid(plot_corner(samples2, max_n_ticks=0), 2)[1, 0]
        assert len(none.get_xticks()) == 0
        assert len(none.get_yticks()) == 0

    def test_top_ticks(self, samples3):
        grid = axes_grid(plot_corner(samples3, top_ticks=True), 3)
        grid[0, 0].figure.canvas.draw()
        diag = grid[0, 0]
        assert diag.xaxis.get_ticks_position() == "top"
        assert all(label.get_text() != "" for label in diag.get_xticklabels())
        assert {label.get_rotation() for label in diag.get_xticklabels()} == {45.0}
        grid = axes_grid(plot_corner(samples3), 3)
        grid[0, 0].figure.canvas.draw()
        assert grid[0, 0].xaxis.get_ticks_position() == "bottom"
        assert all(label.get_text() == "" for label in grid[0, 0].get_xticklabels())
        # the labelled axes always rotate their x tick labels
        grid[1, 2].figure.canvas.draw()
        assert {label.get_rotation() for label in grid[2, 2].get_xticklabels()} == {45.0}

    def test_use_math_text(self, samples2):
        grid = axes_grid(plot_corner(samples2 * 1e6 + 1e7, use_math_text=True), 2)
        grid[1, 1].figure.canvas.draw()
        labels = [label.get_text() for label in grid[1, 1].get_xticklabels()]
        assert labels
        assert all("\\mathdefault{" in text for text in labels)
        grid = axes_grid(plot_corner(samples2 * 1e6 + 1e7), 2)
        grid[1, 1].figure.canvas.draw()
        labels = [label.get_text() for label in grid[1, 1].get_xticklabels()]
        assert labels
        assert all("\\mathdefault{" not in text for text in labels)

    def test_scale_hist(self, samples2):
        ax = axes_grid(plot_corner(samples2, scale_hist=True), 2)[0, 0]
        top = histogram_values(ax).max()
        assert ax.get_ylim() == pytest.approx((-0.1 * top, 1.1 * top))
        ax = axes_grid(plot_corner(samples2), 2)[0, 0]
        assert ax.get_ylim() == pytest.approx((0.0, 1.1 * histogram_values(ax).max()))


class TestCornerOverplot:
    def test_fig_adds_to_the_same_figure(self, samples2):
        fig = plot_corner(samples2, dpi=50)
        grid = axes_grid(fig, 2)
        before = (len(grid[0, 0].patches), len(grid[1, 0].lines), len(grid[1, 0].collections))
        out = plot_corner(samples2 + 1.0, fig=fig, dpi=200, color="C2")
        assert out is fig
        assert fig.dpi == 50
        grid = axes_grid(fig, 2)
        after = (len(grid[0, 0].patches), len(grid[1, 0].lines), len(grid[1, 0].collections))
        assert after == tuple(2 * n for n in before)
        assert mcolors.same_color(grid[1, 0].lines[-1].get_color(), "C2")


class TestCornerHooks:
    def test_hook_order_and_axes(self, samples3):
        calls: list[dict] = []

        def plot_add(x, y, ax, i, j) -> None:
            calls.append({"kind": "2d", "i": i, "j": j, "ax": ax})

        def plot_add_1d(x, ax, i, **kw) -> None:
            calls.append({"kind": "1d", "i": i, "j": i, "ax": ax, **kw})

        weights = np.full(samples3.shape[0], 2.0)
        grid = axes_grid(
            plot_corner(samples3, weights=weights, plot_add=plot_add, plot_add_1d=plot_add_1d), 3
        )
        # every diagonal and every lower-triangle panel once, dimension by dimension
        assert [(c["kind"], c["i"], c["j"]) for c in calls] == [
            ("1d", 0, 0),
            ("1d", 1, 1),
            ("2d", 1, 0),
            ("1d", 2, 2),
            ("2d", 2, 0),
            ("2d", 2, 1),
        ]
        for call in calls:
            assert call["ax"] is grid[call["i"], call["j"]]
        first = calls[0]
        assert first["bins"] == 20
        assert first["range"] == [samples3[:, 0].min(), samples3[:, 0].max()]
        np.testing.assert_array_equal(first["weights"], weights)

    def test_hooks_in_the_reversed_layout(self, samples3):
        calls: list[dict] = []
        fig = plot_corner(
            samples3,
            reverse=True,
            plot_add=lambda x, y, ax, i, j: calls.append({"i": i, "j": j, "ax": ax}),
        )
        grid = axes_grid(fig, 3)
        assert [(c["i"], c["j"]) for c in calls] == [(1, 0), (2, 0), (2, 1)]
        for call in calls:
            assert call["ax"] is grid[2 - call["i"], 2 - call["j"]]

    def test_hook_content_precedes_the_density(self, samples2):
        fig = plot_corner(
            samples2, plot_add=lambda x, y, ax, i, j: ax.plot([0, 1], [0, 1], color="r")
        )
        panel = axes_grid(fig, 2)[1, 0]
        assert len(panel.lines) == 2
        assert mcolors.same_color(panel.lines[0].get_color(), "r")
        assert panel.lines[0].get_marker() == "None"

    def test_no_numeric_return_leaves_the_ylim(self, samples2):
        with_hook = axes_grid(plot_corner(samples2, plot_add_1d=lambda x, ax, i, **kw: None), 2)[
            0, 0
        ]
        without = axes_grid(plot_corner(samples2), 2)[0, 0]
        assert with_hook.get_ylim() == without.get_ylim()


class TestCornerWeights:
    def test_weights_shape_the_diagonal_histogram(self, samples2):
        x = samples2[:, 0]
        weights = np.where(x < 0, 10.0, 0.01)
        ax = axes_grid(plot_corner(samples2, weights=weights, bins=8), 2)[0, 0]
        expected, edges = np.histogram(x, bins=8, weights=weights, density=True)
        np.testing.assert_allclose(histogram_values(ax), expected)
        assert (0.5 * (edges[:-1] + edges[1:]))[np.argmax(expected)] < 0
        ax = axes_grid(plot_corner(samples2, bins=8), 2)[0, 0]
        n, edges = np.histogram(x, bins=8, density=True)
        np.testing.assert_allclose(histogram_values(ax), n)
        peak = (0.5 * (edges[:-1] + edges[1:]))[np.argmax(n)]
        assert abs(peak) <= edges[1] - edges[0]


class TestCornerColors:
    def test_color_reaches_every_artist(self, samples2):
        grid = axes_grid(plot_corner(samples2, color="C0", quantiles=[0.5]), 2)
        assert mcolors.same_color(grid[1, 0].lines[0].get_color(), "C0")  # data points
        assert mcolors.same_color(grid[0, 0].patches[0].get_edgecolor(), "C0")  # histogram
        assert mcolors.same_color(grid[0, 0].lines[0].get_color(), "C0")  # quantile line
        np.testing.assert_allclose(
            contour_sets(grid[1, 0])[-1].get_edgecolors()[0], mcolors.to_rgba("C0")
        )
        grid = axes_grid(plot_corner(samples2), 2)
        assert mcolors.same_color(grid[1, 0].lines[0].get_color(), "k")

    def test_hist_kwargs_override_the_histogram_style(self, samples2):
        grid = axes_grid(
            plot_corner(samples2, hist_kwargs={"color": "C3", "lw": 3, "linestyle": "--"}), 2
        )
        patch = grid[0, 0].patches[0]
        assert mcolors.same_color(patch.get_edgecolor(), "C3")
        assert patch.get_linewidth() == 3
        # the reference goes through the same ax.hist path: matplotlib versions return
        # either the style name or the resolved dash pattern
        _fig, ref_ax = plt.subplots()
        reference = ref_ax.hist([0.0, 1.0], histtype="step", linestyle="--")[2][0]
        assert patch.get_linestyle() == reference.get_linestyle()

    def test_contour_kwargs_are_forwarded(self, samples2):
        fig = plot_corner(
            samples2,
            levels=[0.2, 0.6],
            plot_datapoints=False,
            plot_density=False,
            fill_contours=True,
        )
        panel = axes_grid(fig, 2)[1, 0]
        assert len(panel.lines) == 0
        assert meshes(panel) == []
        sets = contour_sets(panel)
        assert [s.filled for s in sets] == [True, True, False]
        assert len(sets[-1].levels) == 2


class TestCornerSamples:
    def test_non_finite_samples(self, samples2):
        samples = samples2.copy()
        samples[:10, 0] = np.nan
        samples[20:25, 1] = np.inf
        grid = axes_grid(plot_corner(samples), 2)
        for i, ax in enumerate((grid[0, 0], grid[1, 1])):
            good = np.isfinite(samples[:, i])
            np.testing.assert_allclose(
                ax.get_xlim(), [samples[good, i].min(), samples[good, i].max()]
            )
        both = np.isfinite(samples).all(axis=1)
        assert len(grid[1, 0].lines[0].get_xdata()) == both.sum()

    def test_transposed_and_empty_samples_are_rejected(self, samples2):
        with pytest.raises(ValueError, match="more dimensions than samples"):
            plot_corner(samples2.T)
        with pytest.raises(ValueError, match="more dimensions than samples"):
            plot_corner(np.array([]))


class TestContourAxes:
    def test_draws_into_the_given_axes_and_returns_none(self, samples2):
        _fig, ax = plt.subplots()
        other = ax.figure.add_subplot(2, 1, 2)  # the current axes
        assert plot_contour(samples2[:, 0], samples2[:, 1], ax=ax) is None
        assert len(ax.collections) == 3
        assert len(ax.lines) == 1
        assert len(other.collections) == 0

    def test_default_axes_is_the_current_axes(self, samples2):
        _fig, ax = plt.subplots()
        plot_contour(samples2[:, 0], samples2[:, 1])
        assert len(ax.collections) == 3

    def test_range_forms(self, samples2):
        x, y = samples2[:, 0], samples2[:, 1]
        limits = {}
        for spec in ("auto", None):
            _fig, ax = plt.subplots()
            plot_contour(x, y, ax=ax, range=spec)
            limits[spec] = ax.get_xlim()
        np.testing.assert_allclose(limits["auto"], np.percentile(x, [1, 99]))
        np.testing.assert_allclose(limits[None], [x.min(), x.max()])
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, range="auto", auto_p=[5, 95])
        np.testing.assert_allclose(ax.get_xlim(), np.percentile(x, [5, 95]))
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, range=[[-1, 1], [-2, 2]])
        assert ax.get_xlim() == (-1.0, 1.0)
        assert ax.get_ylim() == (-2.0, 2.0)
        # every sample is drawn; the limits only clip the view
        assert len(ax.lines[0].get_xdata()) == x.size

    def test_bins_pair_sets_the_grid(self, samples2):
        x, y = samples2[:, 0], samples2[:, 1]
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, bins=[10, 15])
        assert np.asarray(meshes(ax)[0].get_array()).shape == (15, 10)
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, bins=7)
        assert np.asarray(meshes(ax)[0].get_array()).shape == (7, 7)

    def test_layer_switches(self, samples2):
        x, y = samples2[:, 0], samples2[:, 1]

        def layers(**kwargs) -> list[tuple[str, bool | None]]:
            _fig, ax = plt.subplots()
            plot_contour(x, y, ax=ax, **kwargs)
            return [(type(c).__name__, getattr(c, "filled", None)) for c in ax.collections]

        # white base fill, density pcolor, contour lines
        assert layers() == [
            ("QuadContourSet", True),
            ("PolyQuadMesh", None),
            ("QuadContourSet", False),
        ]
        assert layers(plot_density=False) == [("QuadContourSet", True), ("QuadContourSet", False)]
        assert layers(plot_contours=False) == [("QuadContourSet", True), ("PolyQuadMesh", None)]
        assert layers(no_fill_contours=True) == [("PolyQuadMesh", None), ("QuadContourSet", False)]
        assert layers(no_fill_contours=True, plot_density=False) == [("QuadContourSet", False)]
        assert layers(fill_contours=True) == [
            ("QuadContourSet", True),
            ("QuadContourSet", True),
            ("QuadContourSet", False),
        ]

    def test_levels(self, samples2):
        x, y = samples2[:, 0], samples2[:, 1]
        extent = [np.percentile(x, [1, 99]), np.percentile(y, [1, 99])]
        H, _, _ = density_2d(x, y, range=extent)
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, levels=3)
        levels = contour_sets(ax)[-1].levels
        assert len(levels) == 3
        np.testing.assert_allclose(levels, contour_levels(H, levels=3))
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, levels=[0.2, 0.5, 0.9])
        levels = contour_sets(ax)[-1].levels
        assert len(levels) == 3
        np.testing.assert_allclose(levels, contour_levels(H, levels=[0.2, 0.5, 0.9]))

    def test_color_and_data_kwargs(self, samples2):
        x, y = samples2[:, 0], samples2[:, 1]
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax)
        line = ax.lines[0]
        assert mcolors.same_color(line.get_color(), "k")
        assert line.get_markersize() == 2.0
        assert line.get_alpha() == 0.1
        assert line.get_rasterized()
        assert line.get_zorder() == -1
        assert line.get_markeredgecolor() == "none"
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, color="C0", data_kwargs={"ms": 5, "alpha": 0.5})
        assert mcolors.same_color(ax.lines[0].get_color(), "C0")
        assert ax.lines[0].get_markersize() == 5
        assert ax.lines[0].get_alpha() == 0.5
        np.testing.assert_allclose(contour_sets(ax)[-1].get_edgecolors()[0], mcolors.to_rgba("C0"))
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, plot_datapoints=False)
        assert len(ax.lines) == 0

    def test_weights_set_the_levels_and_drop_non_finite_ones(self, samples2):
        x, y = samples2[:, 0], samples2[:, 1]
        weights = np.random.default_rng(5).uniform(0.5, 2, x.size)
        extent = [np.percentile(x, [1, 99]), np.percentile(y, [1, 99])]
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, weights=weights)
        H, _, _ = density_2d(x, y, range=extent, weights=weights)
        np.testing.assert_array_equal(np.asarray(contour_sets(ax)[-1].levels), contour_levels(H))
        assert len(ax.lines[0].get_xdata()) == x.size
        weights[:7] = np.nan
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, weights=weights)
        assert len(ax.lines[0].get_xdata()) == x.size - 7

    @pytest.mark.parametrize("kwargs", [{"smooth": 1.0}, {"kde_smooth": True}])
    def test_density_estimator_sets_the_levels(self, samples2, kwargs):
        x, y = samples2[:, 0], samples2[:, 1]
        extent = [np.percentile(x, [1, 99]), np.percentile(y, [1, 99])]
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, **kwargs)
        H, _, _ = density_2d(x, y, range=extent, **kwargs)
        np.testing.assert_allclose(contour_sets(ax)[-1].levels, contour_levels(H))
        H0, _, _ = density_2d(x, y, range=extent)
        assert not np.allclose(contour_sets(ax)[-1].levels, contour_levels(H0))

    def test_artist_kwargs(self, samples2):
        x, y = samples2[:, 0], samples2[:, 1]
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, contour_kwargs={"colors": "white", "linestyles": "dashed"})
        lines = contour_sets(ax)[-1]
        np.testing.assert_allclose(lines.get_edgecolors()[0], [1, 1, 1, 1])
        assert lines.get_linestyles()[0][1] is not None  # a dash pattern
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, contour_kwargs={"colors": "white"})
        lines = contour_sets(ax)[-1]
        assert lines.get_linestyles()[0][1] is None  # solid by default
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, fill_contours=True, contourf_kwargs={"alpha": 0.5})
        assert contour_sets(ax)[1].get_alpha() == 0.5
        _fig, ax = plt.subplots()
        plot_contour(x, y, ax=ax, pcolor_kwargs={"alpha": 0.3})
        assert meshes(ax)[0].get_alpha() == 0.3


class TestContourWarnings:
    def test_too_few_points_is_logged(self, caplog):
        x, y = np.random.default_rng(3).normal(size=(2, 40))
        _fig, ax = plt.subplots()
        with caplog.at_level(logging.WARNING, logger="asa.binning_methods"):
            plot_contour(x, y, ax=ax)
        assert TOO_FEW_POINTS in caplog.text
        assert all(record.name == "asa.binning_methods" for record in caplog.records)
        # the equal thresholds are spread, the contours are drawn
        levels = np.asarray(contour_sets(ax)[-1].levels)
        assert len(levels) == 5
        assert np.all(np.diff(levels) > 0)

    def test_corner_panels_log_it_too(self, caplog):
        with caplog.at_level(logging.WARNING, logger="asa.binning_methods"):
            plot_corner(np.random.default_rng(4).normal(size=(40, 2)))
        # K=2: one 2-D panel
        assert caplog.text.count(TOO_FEW_POINTS) == 1

    def test_very_few_points_warn_instead_of_raising(self, caplog):
        # one sample inside the auto range: the single occupied bin gives
        # equal thresholds (the warning), not an undefined weighted quantile
        x, y = np.random.default_rng(3).normal(size=(2, 4))
        _fig, ax = plt.subplots()
        with caplog.at_level(logging.WARNING, logger="asa.binning_methods"):
            plot_contour(x, y, ax=ax)
        assert TOO_FEW_POINTS in caplog.text
        levels = np.asarray(contour_sets(ax)[-1].levels)
        assert np.all(np.diff(levels) > 0)

    def test_single_occupied_bin_levels(self):
        H = np.zeros((4, 4))
        H[1, 2] = 3.0
        levels = contour_levels(H, levels=3)
        assert np.all(np.diff(levels) > 0)
        assert np.all((levels > 0) & (levels < 3.0))

    def test_coincident_thresholds_spread_inside_the_field(self, caplog):
        H = np.zeros((10, 10))
        H.ravel()[:40] = 1.0  # most of the mass in a plateau ...
        H.ravel()[40:50] = np.arange(2, 12)  # ... below a thin tail
        with caplog.at_level(logging.WARNING, logger="asa.binning_methods"):
            levels = contour_levels(H, levels=5)
        assert TOO_FEW_POINTS in caplog.text
        assert np.all(np.diff(levels) > 0)
        assert levels.min() >= 1.0
        assert levels.max() <= H.max()

    def test_uniform_field_raises(self):
        with pytest.raises(ValueError, match="no density contrast"):
            contour_levels(np.ones((4, 4)), levels=3)

    def test_constant_column_collapses_the_axis(self):
        _fig, ax = plt.subplots()
        with pytest.warns(UserWarning, match="identical low and high") as record:
            plot_contour(np.full(50, 1.0), np.random.default_rng(6).normal(size=50), ax=ax)
        # no asa warning here (plot_corner has one): matplotlib expands the
        # singular axis itself
        assert any("xlim" in str(warning.message) for warning in record)
        assert ax.get_xlim()[0] < ax.get_xlim()[1]
