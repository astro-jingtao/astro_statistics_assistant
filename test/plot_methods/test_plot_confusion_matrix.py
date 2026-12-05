import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from asa.plot_methods import plot_confusion_matrix

# counts: rows (true) a, b, c against columns (pred) a, b, c
CM = np.array([[3, 1, 0], [0, 2, 1], [1, 1, 1]])


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def data():
    y_true = np.array(["a"] * 4 + ["b"] * 3 + ["c"] * 3)
    y_pred = np.array(["a", "a", "a", "b", "b", "b", "c", "c", "b", "a"])
    return y_true, y_pred


def cell_texts(ax) -> list[str]:
    """The centered cell texts in row-major order (the side texts sit off the cell centers)."""
    return [
        t.get_text()
        for t in ax.texts
        if float(t.get_position()[0]).is_integer() and float(t.get_position()[1]).is_integer()
    ]


def cell_text_objects(ax) -> list:
    return [
        t
        for t in ax.texts
        if float(t.get_position()[0]).is_integer() and float(t.get_position()[1]).is_integer()
    ]


def percents(text: str) -> float:
    return float(text.split("\n")[0].rstrip("%")) / 100


class TestCellValues:
    def test_default_shows_the_counts(self, data):
        ax = plot_confusion_matrix(*data)
        assert cell_texts(ax) == [str(v) for v in CM.ravel()]

    def test_default_image_is_the_count_matrix(self, data):
        ax = plot_confusion_matrix(*data)
        np.testing.assert_array_equal(np.asarray(ax.images[0].get_array()), CM)

    def test_normalize_true_rows_sum_to_one(self, data):
        ax = plot_confusion_matrix(*data, normalize="true", show_counts=False)
        values = np.array([percents(t) for t in cell_texts(ax)]).reshape(3, 3)
        np.testing.assert_allclose(values.sum(axis=1), 1.0, atol=1e-4)
        np.testing.assert_allclose(values, CM / CM.sum(axis=1, keepdims=True), atol=1e-4)

    def test_normalize_pred_columns_sum_to_one(self, data):
        ax = plot_confusion_matrix(*data, normalize="pred", show_counts=False)
        values = np.array([percents(t) for t in cell_texts(ax)]).reshape(3, 3)
        np.testing.assert_allclose(values.sum(axis=0), 1.0, atol=1e-4)
        np.testing.assert_allclose(values, CM / CM.sum(axis=0, keepdims=True), atol=1e-4)

    def test_normalize_all_sums_to_one(self, data):
        ax = plot_confusion_matrix(*data, normalize="all", show_counts=False)
        values = np.array([percents(t) for t in cell_texts(ax)])
        assert values.sum() == pytest.approx(1.0, abs=1e-4)

    def test_normalized_view_keeps_the_count_by_default(self, data):
        ax = plot_confusion_matrix(*data, normalize="true")
        assert cell_texts(ax)[0] == "75.00%\n(3)"

    def test_show_counts_false_drops_the_count(self, data):
        ax = plot_confusion_matrix(*data, normalize="all", show_counts=False)
        assert cell_texts(ax)[0] == "30.00%"

    def test_text_color_follows_the_cell_shade(self, data):
        ax = plot_confusion_matrix(*data, normalize="true", show_counts=False)
        texts = cell_text_objects(ax)
        assert texts[0].get_color() == "white"  # 0.75, the darkest cell
        assert texts[1].get_color() == "black"  # 0.25
        assert texts[2].get_color() == "black"  # 0

    def test_text_color_threshold_follows_vmax(self, data):
        ax = plot_confusion_matrix(*data, normalize="true", show_counts=False, vmax=2.0)
        # 0.75 is below half of the color range
        assert cell_text_objects(ax)[0].get_color() == "black"


class TestLabels:
    def test_sorted_unique_labels_by_default(self, data):
        ax = plot_confusion_matrix(*data)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b", "c"]

    def test_labels_fix_the_order(self, data):
        ax = plot_confusion_matrix(*data, labels=["c", "b", "a"])
        assert [t.get_text() for t in ax.get_xticklabels()] == ["c", "b", "a"]
        np.testing.assert_array_equal(np.asarray(ax.images[0].get_array()), CM[::-1, ::-1])

    def test_absent_class_keeps_a_zero_row_and_column(self, data):
        ax = plot_confusion_matrix(*data, labels=["a", "b", "c", "z"])
        assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b", "c", "z"]
        expected = np.pad(CM, ((0, 1), (0, 1)))
        np.testing.assert_array_equal(np.asarray(ax.images[0].get_array()), expected)
        assert cell_texts(ax)[3::4] == ["0"] * 4  # the z column

    def test_show_marginals_on_the_tick_labels(self, data):
        ax = plot_confusion_matrix(*data, show_marginals=True)
        # columns a, b, c hold 4, 4, 2 samples; rows a, b, c hold 4, 3, 3
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            "a (40.0%)",
            "b (40.0%)",
            "c (20.0%)",
        ]
        assert [t.get_text() for t in ax.get_yticklabels()] == [
            "a (40.0%)",
            "b (30.0%)",
            "c (30.0%)",
        ]

    def test_no_marginals_by_default(self, data):
        ax = plot_confusion_matrix(*data)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]

    def test_2d_inputs_are_flattened(self, data):
        y_true, y_pred = data
        ax = plot_confusion_matrix(y_true.reshape(2, 5), y_pred.reshape(5, 2))
        assert cell_texts(ax) == [str(v) for v in CM.ravel()]


class TestConditionals:
    def test_two_side_texts_per_cell(self, data):
        ax = plot_confusion_matrix(*data, show_conditionals=True)
        side = [t for t in ax.texts if t not in cell_text_objects(ax)]
        assert len(side) == 2 * CM.size
        assert all(t.get_fontsize() == 7 for t in side)
        # bottom left of the cell: P(true | pred); bottom right: P(pred | true)
        assert side[0].get_text() == "75.0%"  # P(true=a | pred=a) = 3/4
        assert side[1].get_text() == "75.0%"  # P(pred=a | true=a) = 3/4
        assert side[8].get_text() == "50.0%"  # P(true=b | pred=b) = 2/4
        assert side[9].get_text() == "66.7%"  # P(pred=b | true=b) = 2/3
        assert side[0].get_position() == (-0.22, 0.34)
        assert side[1].get_position() == (0.22, 0.34)
        assert side[2].get_position() == (0.78, 0.34)  # cell (0, 1)

    def test_no_side_texts_by_default(self, data):
        ax = plot_confusion_matrix(*data)
        assert len(ax.texts) == CM.size

    def test_conditionals_on_an_empty_class(self, data):
        ax = plot_confusion_matrix(*data, labels=["a", "b", "c", "z"], show_conditionals=True)
        side = [t for t in ax.texts if t not in cell_text_objects(ax)]
        # the z row: P(true=z | pred=.) and P(pred=z | true=.) are both 0
        assert [t.get_text() for t in side[3 * 8 : 4 * 8]] == ["0.0%"] * 8


class TestLift:
    def test_lift_line_per_populated_cell(self, data):
        ax = plot_confusion_matrix(*data, normalize="all", show_lift=True, show_counts=False)
        texts = cell_texts(ax)
        assert texts[0] == "30.00%\nlift 1.88"  # 10 * 3 / (4 * 4)
        assert texts[6] == "10.00%\nlift 0.83"  # 10 * 1 / (3 * 4)
        assert texts[8] == "10.00%\nlift 1.67"  # 10 * 1 / (3 * 2)

    def test_lift_skipped_on_an_empty_class(self, data):
        ax = plot_confusion_matrix(
            *data, labels=["a", "b", "c", "z"], normalize="all", show_lift=True
        )
        assert all("lift" not in t for t in cell_texts(ax)[3::4])
        assert all("lift" not in t for t in cell_texts(ax)[12:])

    def test_no_lift_by_default(self, data):
        ax = plot_confusion_matrix(*data, normalize="all")
        assert all("lift" not in t for t in cell_texts(ax))


class TestAxes:
    def test_given_axes_is_returned_and_reused(self, data):
        _fig, ax = plt.subplots()
        out = plot_confusion_matrix(*data, ax=ax)
        assert out is ax
        assert ax.images

    def test_current_axes_by_default(self, data):
        _fig, ax = plt.subplots()
        assert plot_confusion_matrix(*data) is ax

    def test_colorbar_adds_one_axes(self, data):
        fig, ax = plt.subplots()
        plot_confusion_matrix(*data, ax=ax)
        assert len(fig.axes) == 2

    def test_no_colorbar(self, data):
        fig, ax = plt.subplots()
        plot_confusion_matrix(*data, ax=ax, colorbar=False)
        assert len(fig.axes) == 1

    def test_vmin_vmax_reach_the_image(self, data):
        ax = plot_confusion_matrix(*data, normalize="true", vmin=0.2, vmax=0.9)
        assert ax.images[0].get_clim() == (0.2, 0.9)

    def test_default_clim_is_zero_to_max(self, data):
        ax = plot_confusion_matrix(*data, normalize="true")
        assert ax.images[0].get_clim() == (0.0, pytest.approx(0.75))

    def test_axis_texts(self, data):
        ax = plot_confusion_matrix(*data, xlabel="method A", ylabel="method B", title="agreement")
        assert ax.get_xlabel() == "method A"
        assert ax.get_ylabel() == "method B"
        assert ax.get_title() == "agreement"

    def test_default_axis_texts(self, data):
        ax = plot_confusion_matrix(*data)
        assert ax.get_xlabel() == "predicted"
        assert ax.get_ylabel() == "true"
        assert ax.get_title() == ""

    def test_none_leaves_the_axis_texts_untouched(self, data):
        _fig, ax = plt.subplots()
        ax.set_xlabel("kept")
        plot_confusion_matrix(*data, ax=ax, xlabel=None, ylabel=None)
        assert ax.get_xlabel() == "kept"
        assert ax.get_ylabel() == ""

    def test_cmap_by_name_and_by_object(self, data):
        ax = plot_confusion_matrix(*data, cmap="Reds")
        assert ax.images[0].get_cmap().name == "Reds"
        cmap = plt.get_cmap("PuBuGn")
        ax = plot_confusion_matrix(*data, cmap=cmap, ax=ax)
        assert ax.images[1].get_cmap() is cmap

    def test_square_cells(self, data):
        ax = plot_confusion_matrix(*data)
        assert ax.get_aspect() == 1.0

    def test_empty_sample(self):
        ax = plot_confusion_matrix([], [], labels=["a", "b"])
        np.testing.assert_array_equal(np.asarray(ax.images[0].get_array()), np.zeros((2, 2)))
        ax = plot_confusion_matrix([], [], labels=["a", "b"], normalize="all")
        np.testing.assert_array_equal(np.asarray(ax.images[0].get_array()), np.zeros((2, 2)))


class TestValidation:
    def test_bad_normalize(self, data):
        with pytest.raises(ValueError, match="normalize should be"):
            plot_confusion_matrix(*data, normalize="rows")

    def test_duplicate_labels(self, data):
        with pytest.raises(ValueError, match="duplicates"):
            plot_confusion_matrix(*data, labels=["a", "a"])

    def test_length_mismatch(self, data):
        y_true, y_pred = data
        with pytest.raises(ValueError, match="same length"):
            plot_confusion_matrix(y_true, y_pred[:-1])

    def test_display_labels_length(self, data):
        with pytest.raises(ValueError, match="one entry per class"):
            plot_confusion_matrix(*data, display_labels=["only one"])


class TestDisplayLabels:
    def test_names_on_the_ticks(self):
        # integer class labels 0, 1 named on the ticks
        y = np.array([0, 0, 0, 1, 1, 1, 1])
        ax = plot_confusion_matrix(y, y, display_labels=["no", "yes"])
        assert [t.get_text() for t in ax.get_xticklabels()] == ["no", "yes"]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["no", "yes"]

    def test_integer_labels_are_named_by_value_by_default(self):
        y = np.array([2, 2, 1, 1, 0])
        ax = plot_confusion_matrix(y, y)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["0", "1", "2"]

    def test_display_labels_follow_the_label_order(self, data):
        ax = plot_confusion_matrix(*data, labels=["c", "b", "a"], display_labels=["C", "B", "A"])
        assert [t.get_text() for t in ax.get_xticklabels()] == ["C", "B", "A"]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["C", "B", "A"]

    def test_display_labels_with_marginals(self, data):
        ax = plot_confusion_matrix(*data, display_labels=["A", "B", "C"], show_marginals=True)
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            "A (40.0%)",
            "B (40.0%)",
            "C (20.0%)",
        ]
