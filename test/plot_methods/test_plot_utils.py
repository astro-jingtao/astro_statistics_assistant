import matplotlib

matplotlib.use("Agg")

from cycler import cycler
import matplotlib.pyplot as plt
import pytest

import asa.plot_methods as asapm
from asa.plot_methods.plot_utils import ColorCycler, get_color_cycle


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


class TestPublicApi:
    def test_all_names_resolve(self):
        for name in asapm.__all__:
            assert hasattr(asapm, name), name
            assert getattr(asapm, name) is not None, name

    def test_internal_names_stay_in_their_modules(self):
        for name in ("ColorCycler", "trend_color_cycle", "scatter_color_cycle", "prepare_data"):
            assert name not in asapm.__all__, name

    def test_plot_utils_helpers_are_exported(self):
        for name in ("get_subplots", "split_ax", "get_color_cycle", "jitter_data", "resolve_cmap"):
            assert name in asapm.__all__, name


class TestGetColorCycle:
    def test_follows_rcparams(self):
        default = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        assert list(get_color_cycle()) == list(default)

        with matplotlib.rc_context({"axes.prop_cycle": cycler("color", ["red", "green", "blue"])}):
            assert list(get_color_cycle()) == ["red", "green", "blue"]
            cycler_instance = ColorCycler()
            ax = plt.gca()
            assert cycler_instance.next(ax=ax) == "red"
            assert cycler_instance.next(ax=ax) == "green"
            assert cycler_instance.next(ax=ax) == "blue"
            assert cycler_instance.next(ax=ax) == "red"
            # the position is tracked per axes
            assert cycler_instance.next(ax=plt.subplots()[1]) == "red"

    def test_style_change_after_import(self):
        default = list(get_color_cycle())
        with matplotlib.rc_context():
            plt.style.use("grayscale")
            gray = list(get_color_cycle())
        assert gray != default
        assert list(get_color_cycle()) == default
