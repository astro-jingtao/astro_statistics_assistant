import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from asa.dataset import Dataset
from asa.dataset.plot_dataset import auto_subplots


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ds():
    rng = np.random.default_rng(0)
    n = 400
    x0 = rng.uniform(0, 10, n)
    x1 = rng.normal(size=n)
    y0 = 2 * x0 + 0.3 * rng.normal(size=n)
    y1 = x1 + 0.3 * rng.normal(size=n)
    w = rng.uniform(0.5, 1.5, n)
    x0_err = np.full(n, 0.1)
    return Dataset(
        np.c_[x0, x1, y0, y1, w, x0_err],
        ["x0", "x1", "y0", "y1", "w", "x0_err"],
        ["x0 label", "x1 label", "y0 label", "y1 label", "w label", "x0 err label"],
        ranges={"x0": [1, 9]},
    )


def drawn_count(axes):
    return sum(ax.has_data() for ax in axes.flatten())


class TestAutoSubplots:
    def test_single(self):
        _fig, axes = auto_subplots(1)
        assert axes.shape == (1,)

    def test_square_layout(self):
        _fig, axes = auto_subplots(5)
        assert axes.size == 9  # 3x3 grid for 5 panels

    def test_grid(self):
        _fig, axes = auto_subplots(2, 3)
        assert axes.shape == (3, 2)  # (vertical, horizontal)

    def test_figshape_override(self):
        _fig, axes = auto_subplots(4, figshape=(1, 4), figsize=(10, 3))
        assert axes.shape == (4,)


class TestTrendFacade:
    def test_single(self, ds):
        _fig, axes = ds.trend("x0", "y0")
        ax = axes.flatten()[0]
        assert len(ax.lines) >= 1
        assert ax.get_xlabel() == "x0 label"
        assert ax.get_ylabel() == "y0 label"
        # range from dataset.ranges is applied to the axis
        assert ax.get_xlim() == (1.0, 9.0)

    def test_broadcast_y(self, ds):
        _fig, axes = ds.trend("x0", ["y0", "y1"])
        # square grid (2x2) holds the two drawn panels
        assert axes.size == 4
        assert drawn_count(axes) == 2

    def test_broadcast_xy(self, ds):
        _fig, axes = ds.trend(["x0", "x1"], ["y0", "y1"])
        assert axes.size == 4
        assert drawn_count(axes) == 4

    def test_no_broadcast(self, ds):
        _fig, axes = ds.trend(["x0", "x1"], ["y0", "y1"], broadcast=False)
        assert axes.size == 4
        assert drawn_count(axes) == 2

    def test_no_broadcast_length_mismatch(self, ds):
        with pytest.raises(ValueError, match="different length"):
            ds.trend(["x0", "x1", "x0"], ["y0", "y1"], broadcast=False)

    def test_each_kwargs(self, ds):
        # per-panel bins via _each suffix
        _fig, axes = ds.trend("x0", ["y0", "y1"], bins_each=[5, 15])
        assert drawn_count(axes) == 2

    def test_weights_by_name(self, ds):
        _fig, axes = ds.trend("x0", "y0", weights="w")
        assert axes.size == 1

    def test_legend_from_errorbar_label(self, ds):
        _fig, axes = ds.trend("x0", "y0", errorbar_kwargs={"label": "trend"})
        ax = axes.flatten()[0]
        assert ax.get_legend() is not None

    def test_ax_properties_overrides(self, ds):
        _fig, axes = ds.trend(
            "x0", "y0", xlabel="custom x", ylabel=False, title="my title", xlim=[2, 8], ylim=[0, 25]
        )
        ax = axes.flatten()[0]
        assert ax.get_xlabel() == "custom x"
        assert ax.get_ylabel() == ""
        assert ax.get_title() == "my title"
        assert ax.get_xlim() == (2.0, 8.0)
        assert ax.get_ylim() == (0.0, 25.0)

    def test_subsample(self, ds):
        ds["sel"] = np.zeros(ds.shape[0], dtype=bool)
        ds[:100, "sel"] = True
        _fig, axes = ds.trend("x0", "y0", subsample="sel")
        assert axes.size == 1


class TestScatterFacade:
    def test_single_with_z(self, ds):
        _fig, axes = ds.scatter("x0", "y0", z_name="x1")
        assert axes.size == 1

    def test_with_err_names(self, ds):
        _fig, axes = ds.scatter("x0", "y0", xerr_name="x0_err")
        ax = axes.flatten()[0]
        assert len(ax.containers) >= 1

    def test_broadcast_xy(self, ds):
        _fig, axes = ds.scatter(["x0", "x1"], ["y0", "y1"])
        assert axes.size == 4

    def test_label_legend(self, ds):
        _fig, axes = ds.scatter("x0", "y0", label="points")
        ax = axes.flatten()[0]
        assert ax.get_legend() is not None


class TestContourFacade:
    def test_contour(self, ds):
        _fig, axes = ds.contour("x0", "y0")
        ax = axes.flatten()[0]
        assert ax.has_data()

    def test_default_range_from_data(self, ds):
        # x1 has no declared range: default comes from the data itself
        _fig, axes = ds.contour("x1", "y1")
        assert axes.size == 1


class TestHeatmapFacade:
    def test_heatmap_with_z(self, ds):
        _fig, axes = ds.heatmap("x0", "y0", z_name="x1", bins=8)
        ax = axes.flatten()[0]
        assert ax.has_data()
        # title defaults to the z label
        assert ax.get_title() == "x1 label"

    def test_heatmap_without_z_warns(self, ds, capsys):
        _fig, _axes = ds.heatmap("x0", "y0", z_name=None, bins=8)
        assert "z_name is not specified" in capsys.readouterr().out


class TestSampleToPointFacade:
    def test_sample_to_point(self, ds):
        _fig, axes = ds.sample_to_point("x0", "y0")
        ax = axes.flatten()[0]
        assert len(ax.containers) == 1

    def test_broadcast(self, ds):
        _fig, axes = ds.sample_to_point("x0", ["y0", "y1"])
        assert drawn_count(axes) == 2


class TestCornerFacade:
    def test_corner_default_labels(self, ds):
        fig = ds.corner(["x0", "x1"])
        assert fig is not None

    def test_corner_more_names(self, ds):
        fig = ds.corner(["x0", "x1", "y0"])
        assert len(fig.axes) == 9

    def test_corner_constant_column_warns_and_plots(self, ds, caplog):
        # x0_err has no dynamic range: a warning is logged and the
        # dimension gets the default range instead of raising
        with caplog.at_level("WARNING", logger="asa.plot_methods.plot_methods"):
            fig = ds.corner(["x0", "x0_err"])
        assert len(fig.axes) == 4
        assert any("no dynamic range" in record.getMessage() for record in caplog.records)

    def test_corner_all_names_by_default(self, ds):
        fig = ds.corner()
        assert len(fig.axes) == 36

    def test_corner_with_existing_axes(self, ds):
        # the axes parameter is the overplot path: reuse a figure that
        # already carries a corner layout of the same shape
        fig = ds.corner(["x0", "x1"])
        out = ds.corner(["x0", "x1"], axes=fig.axes[0])
        assert out is not None


class TestFacadeVariants:
    def test_all_facades_broadcast_false(self, ds):
        for method in [ds.trend, ds.contour, ds.scatter, ds.heatmap, ds.sample_to_point]:
            kwargs = {}
            if method == ds.heatmap:
                kwargs["z_name"] = "x1"
                kwargs["bins"] = 5
            _fig, axes = method(["x0", "x1"], ["y0", "y1"], broadcast=False, **kwargs)
            assert drawn_count(axes) == 2

    def test_axes_provided(self, ds):
        fig, axes = plt.subplots(2, 2)
        fig2, _axes2 = ds.scatter(["x0", "x1"], ["y0", "y1"], axes=axes)
        assert drawn_count(axes) == 4
        assert fig2 is fig

        single = fig.add_subplot(2, 2, 4)
        _fig3, axes3 = ds.trend("x0", "y0", axes=single)
        assert drawn_count(axes3) == 1

    def test_no_broadcast_each_kwargs(self, ds):
        _fig, axes = ds.trend(["x0", "x1"], ["y0", "y1"], broadcast=False, bins_each=[5, 15])
        assert drawn_count(axes) == 2

    def test_scatter_err_names_as_list(self, ds):
        rng = np.random.default_rng(20)
        ds["x0_err_lo"] = np.abs(rng.normal(size=ds.shape[0]) * 0.05)
        ds["x0_err_hi"] = np.abs(rng.normal(size=ds.shape[0]) * 0.07)
        _fig, axes = ds.scatter("x0", "y0", xerr_name=["x0_err_lo", "x0_err_hi"])
        ax = axes.flatten()[0]
        assert len(ax.containers) >= 1
