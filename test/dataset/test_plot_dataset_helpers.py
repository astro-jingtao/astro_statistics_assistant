import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from asa.dataset.plot_dataset import (
    _panel_axes,
    _panel_kwargs,
    _scatter_shape,
    _set_lim,
    _set_text,
    _split_each_kwargs,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class _Recorder:
    """Setter stand-in recording every call."""

    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, value) -> None:
        self.calls.append(value)


class TestSetText:
    def test_convention(self):
        setter = _Recorder()
        _set_text(setter, False, "default")
        assert setter.calls == []
        _set_text(setter, None, "default")
        assert setter.calls == ["default"]
        _set_text(setter, "given", "default")
        assert setter.calls == ["default", "given"]
        # only the bool False skips; other falsy values are set
        _set_text(setter, 0, "default")
        assert setter.calls == ["default", "given", 0]

    def test_on_real_axes(self):
        ax = plt.subplots()[1]
        _set_text(ax.set_xlabel, False, "d")
        assert ax.get_xlabel() == ""
        _set_text(ax.set_xlabel, None, "from default")
        assert ax.get_xlabel() == "from default"
        _set_text(ax.set_xlabel, "given", "from default")
        assert ax.get_xlabel() == "given"


class TestSetLim:
    def test_convention(self):
        setter = _Recorder()
        _set_lim(setter, False, (0, 1))
        _set_lim(setter, None, None)
        assert setter.calls == []
        _set_lim(setter, None, (0, 1))
        assert setter.calls == [(0, 1)]
        _set_lim(setter, (2, 3), (0, 1))
        assert setter.calls == [(0, 1), (2, 3)]

    def test_on_real_axes(self):
        ax = plt.subplots()[1]
        ax.set_xlim(5, 6)
        _set_lim(ax.set_xlim, None, None)
        assert ax.get_xlim() == (5.0, 6.0)
        _set_lim(ax.set_xlim, [0, 1], None)
        assert ax.get_xlim() == (0.0, 1.0)


class TestSplitEachKwargs:
    def test_plain(self):
        same, each = _split_each_kwargs({"color": "r", "xlabel_each": ["a", "b"]})
        assert same == {"color": "r"}
        assert each == {"xlabel": ["a", "b"]}

    def test_to_2d(self):
        _same, each = _split_each_kwargs(
            {"xlabel_each": ["a", "b"], "range_each": [[1, 2], [3, 4]]}, to_2d=True
        )
        # a flat list becomes one row; a list of lists is taken as already 2D
        assert each == {"xlabel": [["a", "b"]], "range": [[1, 2], [3, 4]]}

    def test_no_each(self):
        assert _split_each_kwargs({"a": 1}) == ({"a": 1}, {})


class TestScatterShape:
    @pytest.mark.parametrize(
        ("n_x", "n_y", "expected"), [(3, 3, "xy"), (3, 1, "x"), (1, 3, "y"), (1, 1, "single")]
    )
    def test_shapes(self, n_x, n_y, expected):
        assert _scatter_shape(n_x, n_y) == expected


class TestPanelKwargs:
    SAME = {"color": "r"}
    EACH = {"xlabel": [["a", "b"], ["c", "d"]]}

    def test_xy(self):
        out = _panel_kwargs(self.SAME, self.EACH, "xy", 1, 0)
        assert out == {"color": "r", "xlabel": "c"}

    def test_x_single_and_y(self):
        assert _panel_kwargs(self.SAME, self.EACH, "x", 7, 1)["xlabel"] == "b"
        assert _panel_kwargs(self.SAME, self.EACH, "single", 0, 0)["xlabel"] == "a"
        # only y varies: the entry is indexed [0][i]
        assert _panel_kwargs(self.SAME, self.EACH, "y", 1, 7)["xlabel"] == "b"

    def test_shared_kwargs_are_copied(self):
        same = {"color": "r"}
        out = _panel_kwargs(same, {"color": [["g"]]}, "single", 0, 0)
        assert out == {"color": "g"}
        assert same == {"color": "r"}


class TestPanelAxes:
    def test_creates_grid(self):
        fig, axes = _panel_axes(None, (2, 3), {"dpi": 72})
        assert axes.shape == (3, 2)
        assert axes.flat[0].figure is fig
        assert fig.dpi == 72

    def test_single_axes_is_wrapped(self):
        fig, ax = plt.subplots()
        out_fig, axes = _panel_axes(ax, (1,), {})
        assert axes.shape == (1,)
        assert axes[0] is ax
        assert out_fig is fig

    def test_existing_array_is_kept(self):
        fig, axes = plt.subplots(2, 2)
        out_fig, out_axes = _panel_axes(axes, (2, 2), {})
        assert out_axes is axes
        assert out_fig is fig

    def test_creates_square_grid_for_flat_shape(self):
        _fig, axes = _panel_axes(None, (4,), {"dpi": 72})
        assert axes.shape == (2, 2)
