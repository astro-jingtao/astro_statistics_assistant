import astropy.units as u
import numpy as np
import pandas as pd
import pytest

from asa.dataset import Dataset, Labels
from asa.dataset.inequality_utlis import parse_and_or, parse_inequality, parse_op
from asa.dataset.labels import _get_label_by_name
import asa.uncertainty as unc


def gen_dataset():
    x = np.arange(10)
    y = np.arange(10) * 2
    z = np.arange(10) * 3
    dataset = Dataset(np.array([x, y, z]).T, ["x", "y", "z"], ["x label", "y label", "z label"])
    return dataset, x, y, z


class TestDataset:
    def test_getitem(self):
        dataset, x, y, z = gen_dataset()

        assert np.array_equal(dataset[0], np.array([x[0], y[0], z[0]]))
        assert np.array_equal(dataset[:, :], np.array([x, y, z]).T)
        assert np.array_equal(dataset[:, 0], x)
        assert np.array_equal(dataset[:, ["x", "y"]], np.array([x, y]).T)
        assert np.array_equal(dataset[:, "x"], x)
        assert np.array_equal(dataset[["x", "y"]], np.array([x, y]).T)

        with pytest.raises(ValueError, match=r"^key should be a tuple of length 2$"):
            dataset[0, 0, 0]

        with pytest.raises(ValueError, match=r"^key\[0\] can not be string or list of string$"):
            dataset["x", 0]

    def test_check_same_length(self):

        _, x, y, z = gen_dataset()

        # this error is handled by pd.DataFrame
        with pytest.raises(
            ValueError,
            match=r"^Shape of passed values is \(10, 3\), indices "
            r"imply \(10, 2\)$",
        ):
            Dataset(np.array([x, y, z]).T, ["x", "y"], ["x label", "y label", "z label"])

        with pytest.raises(IndexError) as excinfo:
            Dataset(np.array([x, y, z]).T, ["x", "y", "z"], ["x label", "y label"])
        assert str(excinfo.value) == "list index out of range"

        Dataset(np.array([x, y, z]).T, ["x", "y", "z"], ["x label", "y label", "z label"])

    def test_setitem(self):

        dataset, x, y, _z = gen_dataset()
        dataset["x"] = x * 2
        assert np.array_equal(dataset["x"], x * 2)
        dataset[["x", "y"]] = np.array([x * 2, y * 3]).T
        assert np.array_equal(dataset["x"], x * 2)
        assert np.array_equal(dataset["y"], y * 3)

        dataset, x, y, _z = gen_dataset()
        dataset[:, "x"] = x * 2
        assert np.array_equal(dataset["x"], x * 2)

        dataset, x, y, _z = gen_dataset()
        dataset[:, ["x", "y"]] = np.array([x * 2, y * 3]).T
        assert np.array_equal(dataset["x"], x * 2)
        assert np.array_equal(dataset["y"], y * 3)

        dataset, x, y, _z = gen_dataset()
        dataset["x2"] = x * 2
        assert np.array_equal(dataset["x2"], x * 2)
        # two new columns
        dataset[["x3", "x4"]] = np.array([x * 2, y * 3]).T
        assert np.array_equal(dataset["x3"], x * 2)
        assert np.array_equal(dataset["x4"], y * 3)
        # new column and update
        dataset[["x3", "x5"]] = np.array([x, y]).T
        assert np.array_equal(dataset["x3"], x)
        assert np.array_equal(dataset["x5"], y)

        dataset["t"] = list(x)
        assert np.array_equal(dataset["t"], x)

        # not contiguous index
        dataset_nc = Dataset(dataset.data.iloc[[0, 2, 4, 6, 8]])
        dataset_nc["kk"] = np.array([0, 2, 4, 6, 8])
        assert dataset_nc.shape[0] == 5
        assert np.array_equal(dataset_nc["kk"], [0, 2, 4, 6, 8])

    def test_construct(self):
        _, x, y, z = gen_dataset()

        # label as dict
        dataset = Dataset(
            np.array([x, y, z]).T,
            names=["x", "y", "z"],
            labels={"x": "x_label", "y": "y_label", "z": "z_label"},
        )
        assert dataset.labels == {"x": "x_label", "y": "y_label", "z": "z_label"}

        dataset = Dataset(
            np.array([x, y, z]).T, names=["x", "y", "z"], labels={"x": "x_label", "y": "y_label"}
        )
        assert dataset.labels == {"x": "x_label", "y": "y_label"}

    def test_update(self):

        dataset, x, y, z = gen_dataset()
        assert dataset.labels == {"x": "x label", "y": "y label", "z": "z label"}

        dataset.update_labels({"x": "xxx", "y": "yyy"})
        assert dataset.labels == {"x": "xxx", "y": "yyy", "z": "z label"}

        dataset.update_names({"x": "x1"})
        assert np.array_equal(dataset.names, np.array(["x1", "y", "z"]))
        assert np.array_equal(np.asarray(dataset.data.columns), dataset.names)
        assert np.array_equal(dataset["x1"], x)

        dataset.update_names({"x1": "777", "y": "I_love_u", "z": "good"})
        assert np.array_equal(dataset.names, np.array(["777", "I_love_u", "good"]))
        assert np.array_equal(np.asarray(dataset.data.columns), dataset.names)
        assert np.array_equal(dataset["777"], x)
        assert np.array_equal(dataset["I_love_u"], y)
        assert np.array_equal(dataset["good"], z)

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")  # np.log10(0)
    def test_get_range_by_name(self):

        _, x, y, z = gen_dataset()
        dataset = Dataset(
            np.array([x, y, z]).T,
            ["x", "y", "z"],
            ["x label", "y label", "z label"],
            ranges={"x": [0, 9]},
        )

        assert dataset.get_range_by_name("x") == [0, 9]
        assert dataset.get_range_by_name("log10@x") is None
        assert dataset.get_range_by_name("y") is None

        dataset = Dataset(
            np.array([x, y, z]).T,
            ["x", "y", "z"],
            ["x label", "y label", "z label"],
            ranges={"x": [1, 9]},
        )

        assert dataset.get_range_by_name("log10@x") == [np.log10(1), np.log10(9)]

    def test_get_data_by_name(self):

        dataset, x, y, _z = gen_dataset()

        assert np.array_equal(dataset.get_data_by_name("x"), x)
        assert np.array_equal(dataset.get_data_by_names(["x", "y"]), np.array([x, y]).T)

        x = np.arange(10) + 1
        x_err = (np.arange(10) + 1) * 0.1
        dataset = Dataset(np.array([x, x_err]).T, ["x", "x_err"])
        assert np.array_equal(dataset.get_data_by_name("x"), x)

        # --- with unit
        assert np.array_equal(dataset.get_data_by_name("x", with_unit=True), x)
        dataset.update_units({"x": u.cm})
        assert np.array_equal(dataset.get_data_by_name("x", with_unit=True), x * u.cm)
        # do not with unit for err, snr, or op
        assert np.array_equal(dataset.get_data_by_name("x_err", with_unit=True), x_err)
        assert np.array_equal(dataset.get_data_by_name("x_snr", with_unit=True), np.abs(x / x_err))
        assert np.array_equal(dataset.get_data_by_name("log10@x", with_unit=True), np.log10(x))

        assert np.array_equal(dataset.get_data_by_name("x_err"), x_err)
        assert np.allclose(dataset.get_data_by_name("x_snr"), np.abs(x / x_err))

        assert np.allclose(dataset.get_data_by_name("log10@x"), np.log10(x))

        assert np.allclose(dataset.get_data_by_name("x_snr"), np.abs(x / x_err))
        assert np.allclose(dataset.get_data_by_name("log10@x_err"), unc.log10(x, x_err))
        assert np.allclose(
            dataset.get_data_by_name("log10@x_snr"), np.abs(np.log10(x) / unc.log10(x, x_err))
        )

        dataset = Dataset(np.array([x, x_err]).T, ["x", "x_errerr"], err_postfix="errerr")
        assert np.array_equal(dataset.get_data_by_name("x_errerr"), x_err)

        with pytest.raises(ValueError, match=r"^'x_err' is not in list$"):
            dataset.get_data_by_name("x_err")

        x_snr = x / x_err
        dataset = Dataset(np.array([x, x_snr]).T, ["x", "x_snr"])
        assert np.array_equal(dataset.get_data_by_name("x_snr"), x_snr)
        assert np.allclose(dataset.get_data_by_name("x_err"), x_err)
        assert np.allclose(dataset.get_data_by_name("log10@x_snr"), unc.log10_snr(x, x_snr))
        assert np.allclose(dataset.get_data_by_name("log10@x_err"), unc.log10(x, x_err))

        # potential false positive
        dataset = Dataset(np.array([x, x_snr, x, x]).T, ["x", "x_snr", "snr_x", "xsnr"])
        assert np.array_equal(dataset.get_data_by_name("snr_x"), x)
        assert np.array_equal(dataset.get_data_by_name("xsnr"), x)

    def test_remove_postfix(self):
        dataset, _x, _y, _z = gen_dataset()
        assert dataset.remove_snr_postfix("x_snr") == "x"
        with pytest.raises(ValueError, match=r"^x does not end with _snr$"):
            dataset.remove_snr_postfix("x")

        assert dataset.remove_err_postfix("x_err") == "x"
        with pytest.raises(ValueError, match=r"^x does not end with _err$"):
            dataset.remove_err_postfix("x")

    def test_is_legal_name(self):
        dataset, _x, _y, _z = gen_dataset()
        assert dataset.is_legal_name("x")
        assert dataset.is_legal_name("y")
        assert dataset.is_legal_name("z")
        assert dataset.is_legal_name("x_err")
        assert dataset.is_legal_name("x_snr")
        assert dataset.is_legal_name("log10@x")
        assert dataset.is_legal_name("log10@x_err")

        assert not dataset.is_legal_name("t")
        assert not dataset.is_legal_name("t_err")
        assert not dataset.is_legal_name("t_snr")
        assert not dataset.is_legal_name("log10@t")
        assert not dataset.is_legal_name("log10@t_err")

    def test_random_subsample(self):
        dataset, x, _y, _z = gen_dataset()
        assert len(dataset.random_subsample(5)) == 5
        assert dataset.random_subsample(5, as_bool=True).sum() == 5

        assert len(dataset.random_subsample(0.5)) == 5

        for _ in range(10):
            subsample = dataset.random_subsample(3, input_subsample="x<5")
            assert len(subsample) == 3
            assert np.all(x[subsample] < 5)

    def test_get_label_by_name(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.unit_labels = {"x": "a"}
        assert dataset.get_label_by_name("x") == "x label a"
        assert dataset.get_label_by_name("y") == "y label"
        assert dataset.get_label_by_name("x", with_unit=False) == "x label"
        assert dataset.get_label_by_name("log10@x") == r"$\log$x label a"

        assert dataset.get_label_by_name("log10@x", op_bracket="[{label}]") == r"$\log$[x label] a"
        assert dataset.get_label_by_name("log10@x", op_bracket="({label})") == r"$\log$(x label) a"

        dataset.update_labels({"log10@x": "log10x"})
        assert dataset.get_label_by_name("log10@x", with_unit=False) == "log10x"

    def test_get_unit_by_name(self):
        dataset, _x, _y, _z = gen_dataset()
        assert dataset.get_unit_by_name("x") == 1
        assert dataset.get_unit_by_name("y") == 1

        dataset.update_units({"x": u.cm})
        assert dataset.get_unit_by_name("x") == u.cm

    def test_add_col_scalar(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.add_col(5, "t")
        assert np.all(dataset["t"] == 5)

        # with unit
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"t": u.cm, "u": u.m})
        dataset.add_col(5 * u.m, "t")
        assert np.all(dataset["t"] == 500)
        dataset.add_col(5 * u.m, "u")
        assert np.all(dataset["u"] == 5)

    def test_add_col_1d(self):
        # ndarray
        dataset, x, _y, _z = gen_dataset()
        dataset.add_col(x * 2, "t")
        assert np.array_equal(dataset["t"], x * 2)

        # list
        dataset, x, _y, _z = gen_dataset()
        dataset.add_col(list(x * 2), "t")
        assert np.array_equal(dataset["t"], x * 2)

        # with unit
        dataset, x, _y, _z = gen_dataset()
        dataset.update_units({"t": u.cm, "u": u.m})
        dataset.add_col(x * 2 * u.km, "t")
        assert np.array_equal(dataset["t"], x * 2 * 1000 * 100)
        dataset.add_col(x * 2 * u.cm, "u")
        assert np.array_equal(dataset["u"], x * 2 / 100)

    def test_add_col_2d(self):
        # 2D array
        dataset, x, y, _z = gen_dataset()
        dataset.add_col(np.c_[x * 2, y * 3], ["t", "u"])
        assert np.array_equal(dataset["t"], x * 2)
        assert np.array_equal(dataset["u"], y * 3)

        # list of scalars or 1D arrays
        dataset, x, y, _z = gen_dataset()
        dataset.add_col([x * 2, y * 3], ["t", "u"])
        assert np.array_equal(dataset["t"], x * 2)
        assert np.array_equal(dataset["u"], y * 3)

    def test_add_col_errors(self):
        # names already exist
        dataset, x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="x already exists"):
            dataset.add_col(x * 2, "x")

        # scalar for multiple columns
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="scalar if new_names"):
            dataset.add_col(5, ["t", "u"])

        # n_features not match - 1D array
        dataset, x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="1 columns, but 2 names"):
            dataset.add_col(x * 2, ["t", "u"])

        # n_features not match - 2D array
        dataset, x, y, z = gen_dataset()
        with pytest.raises(ValueError, match="3 columns, but 2 names"):
            dataset.add_col(np.c_[x * 2, y * 3, z * 4], ["t", "u"])

        # length not match - 1D array
        dataset, x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="9, but the dataset has 10"):
            dataset.add_col(x[:-1] * 2, "t")

        # length not match - 2D array
        dataset, x, y, z = gen_dataset()
        with pytest.raises(ValueError, match="9 rows, but the dataset has 10"):
            dataset.add_col(np.c_[x[:-1] * 2, y[:-1] * 3, z[:-1] * 4], ["t", "u", "v"])

        # wrong dimension
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="Unexpected ndim of new_cols"):
            dataset.add_col(np.ones((2, 3, 2)), "t")

    def test_add_col_registers_quantity_unit(self):
        dataset, x, _y, _z = gen_dataset()
        dataset.add_col(x * u.cm, "t")
        assert dataset.units["t"] == u.cm
        np.testing.assert_array_equal(dataset.gdn("t"), x)

    def test_short_name(self):
        dataset, _x, _y, _z = gen_dataset()
        assert np.array_equal(dataset.gdn("x"), dataset.get_data_by_name("x"))
        assert np.array_equal(dataset.gdns(["x", "y"]), dataset.get_data_by_names(["x", "y"]))
        assert dataset.gln("x") == dataset.get_label_by_name("x")
        assert dataset.glns(["x", "y"]) == dataset.get_labels_by_names(["x", "y"])

    def test_get_subsample(self):
        dataset, x, _y, z = gen_dataset()
        # should raise error if subsample name not exist
        with pytest.raises(ValueError, match="dd is not a legal name or inequality"):
            dataset.get_subsample("dd", debug=False)

        with pytest.raises(ValueError, match="dd is not an inequality"):
            dataset.get_subsample("dd & [x > 3]", debug=False)

        with pytest.raises(NameError, match="name 'dd' is not defined"):
            dataset.get_subsample("dd + 5 > 3", debug=True)

        dataset["x"] = x > 5
        dataset["y"] = z < 10

        assert np.array_equal(dataset.get_subsample("x & y"), np.array((x > 5) & (z < 10)))


class TestDatasetInequality:
    def test_inequality_to_subsample(self):

        dataset, x, y, z = gen_dataset()

        debug = False

        assert np.array_equal(dataset.inequality_to_subsample("x<5", debug=debug), np.array(x < 5))
        assert np.array_equal(
            dataset.inequality_to_subsample("x<=5", debug=debug), np.array(x <= 5)
        )
        assert np.array_equal(dataset.inequality_to_subsample("x>y", debug=debug), np.array(x > y))
        assert np.array_equal(
            dataset.inequality_to_subsample("x==y", debug=debug), np.array(x == y)
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("x==5", debug=debug), np.array(x == 5)
        )

        dataset["t"] = x + 2
        assert np.array_equal(
            dataset.inequality_to_subsample("log10@t<np.log10(5)", debug=debug),
            np.array(np.log10(x + 2) < np.log10(5)),
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("square@t<3", debug=debug),
            np.array(np.square(x + 2) < 3),
        )

        # operation
        assert np.array_equal(
            dataset.inequality_to_subsample("x<=3+2", debug=debug), np.array(x <= 5)
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("x<=(z+y)/2", debug=debug), np.array(x <= (z + y) / 2)
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("x<=(1+2)*2", debug=debug), np.array(x <= 6)
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("x<=1+2*2", debug=debug), np.array(x <= 5)
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("x/5<=1", debug=debug), np.array(x <= 5)
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("(x + 1)/5<=1", debug=debug), np.array(x <= 4)
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("((x + 1) + 2)/5<=1", debug=debug), np.array(x <= 2)
        )
        assert not np.array_equal(
            dataset.inequality_to_subsample("x + 1/5<=1", debug=debug), np.array(x <= 4)
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("x + y<=5", debug=debug), np.array((x + y) <= 5)
        )

        # and, or
        assert np.array_equal(
            dataset.inequality_to_subsample("x > 3 & y > 5", debug=debug),
            np.array((x > 3) & (y > 5)),
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("x > 3 | y > 5", debug=debug),
            np.array((x > 3) | (y > 5)),
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("x > 3 | y == 1", debug=debug),
            np.array((x > 3) | (y == 1)),
        )
        assert np.array_equal(
            dataset.inequality_to_subsample("[x > 3 & [ y > 5 | z < 2]]", debug=debug),
            np.array((x > 3) & ((y > 5) | (z < 2))),
        )

        # complex
        assert np.array_equal(
            dataset.inequality_to_subsample("[(x + 1)/2 > 3 & [ y > 5/2 | z < 2+1]]", debug=debug),
            np.array((x > 5) & ((y > 2.5) | (z < 3))),
        )

        # bool
        dataset["x_bool"] = x > 5
        dataset["y_bool"] = y > 5
        assert np.array_equal(
            dataset.inequality_to_subsample("x_bool & y_bool", debug=debug),
            np.array((x > 5) & (y > 5)),
        )

        # bool and binary
        dataset["x_bin"] = dataset["x_bool"].astype(int)
        dataset["y_bin"] = dataset["y_bool"].astype(int)
        assert np.array_equal(
            dataset.inequality_to_subsample("x_bool & y_bin", debug=debug),
            np.array((x > 5) & (y > 5)),
        )

        # ~
        assert np.array_equal(
            dataset.inequality_to_subsample("~(x > 5)", debug=debug), np.array(x <= 5)
        )

        assert np.array_equal(
            dataset.inequality_to_subsample("(x > 5) & ~(y > 5)", debug=debug),
            np.array((x > 5) & ~(y > 5)),
        )

        assert np.array_equal(
            dataset.inequality_to_subsample(
                "[(x > 5) | (y > 5)] & ~[(x > 5) & (y > 5)]", debug=debug
            ),
            dataset.inequality_to_subsample(
                "[(x > 5) & (y <= 5)] | [(x <= 5) & (y > 5)]", debug=debug
            ),
        )

        assert np.array_equal(
            dataset.inequality_to_subsample("x_bool & ~y_bool", debug=debug),
            np.array((x > 5) & ~(y > 5)),
        )

        # (10 > a > 5) will raise error
        # not a bug, we require the user to use [10 > a] & [a > 5]
        # () is for nonlogical operation, [] is for logical operation
        assert np.array_equal(
            dataset.inequality_to_subsample("[10 > x > 5]", debug=debug),
            np.array((x > 5) & (x < 10)),
        )

    def test_parse(self):

        # parse_inequality
        assert parse_inequality("1<=2<=x") == ["1", "<=", "2", "<=", "x"]
        assert parse_inequality("1>2>=x") == ["1", ">", "2", ">=", "x"]
        assert parse_inequality("1 <= 2 <= x") == ["1", "<=", "2", "<=", "x"]
        assert parse_inequality("10<20>30>=40<=50") == [
            "10",
            "<",
            "20",
            ">",
            "30",
            ">=",
            "40",
            "<=",
            "50",
        ]
        assert parse_inequality("5<=10") == ["5", "<=", "10"]
        assert parse_inequality("15>=5") == ["15", ">=", "5"]
        assert parse_inequality("100<200") == ["100", "<", "200"]
        assert parse_inequality("30>20") == ["30", ">", "20"]
        assert parse_inequality("x<100") == ["x", "<", "100"]
        assert parse_inequality("a>=b") == ["a", ">=", "b"]

        # parse_and_or
        assert parse_and_or("[x > 3 & [ y > 5 | z < 2]]") == [
            "[",
            "x>3",
            "&",
            "[",
            "y>5",
            "|",
            "z<2",
            "]",
            "]",
        ]

        # parse_op
        assert parse_op("(x + (1 + z / x))") == [
            "(",
            "x",
            "+",
            "(",
            "1",
            "+",
            "z",
            "/",
            "x",
            ")",
            ")",
        ]


class TestBasicDatasetMore:
    def test_construct_from_dataframe(self):
        _, x, y, z = gen_dataset()
        df = pd.DataFrame(np.array([x, y, z]).T)
        dataset = Dataset(df)
        # DataFrame int columns are cast to strings by names
        assert list(dataset.names) == ["0", "1", "2"]

        dataset = Dataset(df, names=["x", "y", "z"])
        assert list(dataset.names) == ["x", "y", "z"]

        # auto names when names is None for array input
        dataset = Dataset(np.array([x, y, z]).T)
        assert list(dataset.names) == ["x0", "x1", "x2"]

    def test_init_parameter_bad_type(self):
        _, x, y, z = gen_dataset()
        with pytest.raises(ValueError, match="labels should be dict or list"):
            Dataset(np.array([x, y, z]).T, ["x", "y", "z"], labels=5)

    def test_iteration_and_contains(self):
        dataset, _x, _y, _z = gen_dataset()
        assert list(dataset) == ["x", "y", "z"]
        assert "x" in dataset
        assert "not_in" not in dataset

    def test_setitem_error_and_index(self):
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="tuple of length 2"):
            dataset[0, 0, 0] = 1
        with pytest.raises(ValueError, match="key\\[0\\] can not be string"):
            dataset["x", 0] = 1

        # integer second key
        dataset[0:2, 1] = [99, 99]
        assert np.array_equal(dataset["y"][:2], [99, 99])

        # pure integer indexing
        dataset[0] = [1, 2, 3]
        assert np.array_equal(dataset[0], [1, 2, 3])

    def test_repr_and_str(self):
        dataset, _x, _y, _z = gen_dataset()
        text = repr(dataset)
        assert "Dataset summary" in text
        assert "Data shape" in text
        assert "x label" in text

    def test_update_unit_labels_and_ranges(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_unit_labels({"x": "[cm]"})
        dataset.update_ranges({"x": [0, 5]})

        assert dataset.unit_labels["x"] == "[cm]"
        assert dataset.get_range_by_name("x") == [0, 5]

    def test_summary_with_stats(self, capsys):
        dataset, _x, _y, _z = gen_dataset()
        dataset.summary(stats_info=True)
        out = capsys.readouterr().out
        assert "Dataset summary" in out
        assert "mean" in out  # describe() output

    def test_add_row(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.add_row([100, 200, 300])
        assert dataset.shape[0] == 11
        assert np.array_equal(dataset[-1], [100, 200, 300])

    def test_add_col_multiple_quantity_raises(self):
        dataset, x, y, _z = gen_dataset()
        with pytest.raises(ValueError, match="Multiple columns with unit"):
            dataset.add_col(np.c_[x, y] * u.cm, ["t", "u"])

    def test_del_col_by_name_and_index(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.del_col("x")
        assert list(dataset.names) == ["y", "z"]

        dataset, _x, _y, _z = gen_dataset()
        dataset.del_col(["x", "y"])
        assert list(dataset.names) == ["z"]

        dataset, _x, _y, _z = gen_dataset()
        dataset.del_col(0)
        assert list(dataset.names) == ["y", "z"]

    def test_del_row(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.del_row([0, 1])
        assert dataset.shape[0] == 8
        # index is reset after deletion
        assert np.array_equal(dataset[0], [2, 4, 6])

    def test_get_snr_err_not_found_raises(self):
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="can not find err_name"):
            dataset.get_data_by_name("x_snr")
        with pytest.raises(ValueError, match="can not find err_name"):
            dataset.get_data_by_name("x_err")

    def test_get_range_by_name_op_names(self):
        _, x, y, z = gen_dataset()
        dataset = Dataset(
            np.array([x, y, z]).T, ["x", "y", "z"], ranges={"log10@x": [0, 1], "y": None}
        )

        # explicit op-name range wins over transforming the base range
        assert dataset.get_range_by_name("log10@x") == [0, 1]
        # no base range -> None
        assert dataset.get_range_by_name("log10@z") is None
        assert dataset.get_range_by_name("z") is None

    def test_get_subsample_array_and_int_index(self):
        dataset, _x, _y, _z = gen_dataset()
        bool_mask = np.array([True] + [False] * 9)
        assert np.array_equal(dataset.get_subsample(bool_mask), bool_mask)

        int_index = np.array([0, 2, 4])
        out = dataset.get_subsample(int_index)
        assert out.dtype == bool
        assert out.sum() == 3

    def test_random_subsample_too_large_raises(self):
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="N should not be larger"):
            dataset.random_subsample(11)
        # ...but only w.r.t. the input subsample
        with pytest.raises(ValueError, match="N should not be larger"):
            dataset.random_subsample(5, input_subsample="x<3")

    def test_get_subsample_each_bin_1d(self):
        rng = np.random.default_rng(0)
        data = rng.normal(size=200)
        dataset = Dataset(np.c_[data, data * 2], ["x", "y"], ["x label", "y label"])

        subsample_each, title_each = dataset.get_subsample_each_bin_by_name("x", bins=4)
        assert len(subsample_each) == 4
        assert len(title_each) == 4
        total = np.zeros(200, dtype=bool)
        for sub in subsample_each:
            total |= sub
        # bins cover all non-nan points
        assert total.sum() == 200
        assert "[0.00," in title_each[0] or "[" in title_each[0]

    def test_get_subsample_each_bin_1d_list_shape(self):
        rng = np.random.default_rng(1)
        data = rng.normal(size=100)
        dataset = Dataset(np.c_[data], ["x"])
        subsample_each, title_each = dataset.get_subsample_each_bin_by_name(
            "x", bins=4, list_shape=(2, 2)
        )
        assert len(subsample_each) == 2
        assert len(subsample_each[0]) == 2
        assert len(title_each[0]) == 2

    def test_get_subsample_each_bin_2d(self):
        rng = np.random.default_rng(2)
        xx = rng.normal(size=300)
        yy = rng.normal(size=300)
        dataset = Dataset(np.c_[xx, yy], ["x", "y"])

        subsample_each, _title_each, edges = dataset.get_subsample_each_bin_by_name(
            ["x", "y"], bins=3, return_edges=True
        )
        assert len(subsample_each) == 9
        assert len(edges) == 2

        total = np.zeros(300, dtype=bool)
        for sub in subsample_each:
            total |= sub
        assert total.sum() == 300

    def test_get_subsample_each_bin_too_many_names(self):
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="more than two names"):
            dataset.get_subsample_each_bin_by_name(["x", "y", "z"])

    def test_get_linear_combination_string(self):
        dataset, _x, _y, _z = gen_dataset()
        s = dataset.get_linear_combination_string([1.234, -2.0, 0.5], ["x", "y", "z"])
        assert "x label" in s
        assert "1.23" in s
        assert "- 2.00" in s
        assert "z label" in s

    def test_get_func_combination_string(self):
        dataset, _x, _y, _z = gen_dataset()
        s = dataset.get_func_combination_string(["x", "y"], "RF")
        assert s == "RF(x label, y label)"

    def test_inequality_debug_prints(self, capsys):
        dataset, x, _y, _z = gen_dataset()
        out = dataset.inequality_to_subsample("x > 3 & y > 5", debug=True)
        captured = capsys.readouterr().out
        assert "command:" in captured
        assert out.sum() == (x > 3).sum()  # y > 5 never true for y in 0..18

    def test_inequality_single_debug_prints(self, capsys):
        dataset, _x, _y, _z = gen_dataset()
        dataset.inequality_to_subsample_single("x > 5", debug=True)
        captured = capsys.readouterr().out
        assert "inequality_to_subsample_single begin" in captured
        assert "inequality_to_subsample_single end" in captured

    def test_get_label_by_name(self):
        labels = Labels({"x": "x label", "y": "y label", "z": "z label"}, units={"x": "a"})

        assert labels.get("x") == "x label a"
        assert labels.get("y") == "y label"
        assert labels.get("x", with_unit=False) == "x label"
        assert labels.get("log10@x") == r"$\log$x label a"

        assert labels.get("log10@x", op_bracket="[{label}]") == r"$\log$[x label] a"
        assert labels.get("log10@x", op_bracket="({label})") == r"$\log$(x label) a"

        labels.labels["log10@x"] = "log10x"
        assert labels.get("log10@x", with_unit=False) == "log10x"

    def test_dict_like_interface(self):
        labels = Labels({"x": "x label", "y": "y label"}, units={"x": "[a]"})
        assert labels["x"] == "x label"
        labels["z"] = "z label"
        assert labels["z"] == "z label"
        assert set(labels.keys()) == {"x", "y", "z"}
        assert "x label" in list(labels.values())
        assert ("x", "x label") in list(labels.items())


class TestUnits:
    """Unit-model behavior of the dataset (documented in
    docs/dataset-units.md): data are plain numbers, units are metadata."""

    def test_with_unit_returns_quantity_only_for_declared(self):
        dataset, x, _y, _z = gen_dataset()
        # undeclared column: get_unit_by_name is the int 1, so the
        # multiplication is a no-op and the result stays a plain ndarray
        out = dataset.get_data_by_name("x", with_unit=True)
        assert not isinstance(out, u.Quantity)

        dataset.update_units({"x": u.cm})
        out = dataset.get_data_by_name("x", with_unit=True)
        assert isinstance(out, u.Quantity)
        assert out.unit == u.cm
        np.testing.assert_array_equal(out.value, x)

    def test_derived_names_drop_units(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"y": u.cm})
        dataset["y_err"] = np.ones(10)
        assert not isinstance(dataset.get_data_by_name("log10@y", with_unit=True), u.Quantity)
        assert not isinstance(dataset.get_data_by_name("y_err", with_unit=True), u.Quantity)

    def test_setitem_existing_column_converts_quantity_to_declared(self):
        # like add_col, assigning a Quantity to an existing column converts
        # it to the column's declared unit before the values are stored
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"x": u.cm})
        dataset["x"] = u.Quantity(np.arange(10), u.m)
        np.testing.assert_allclose(dataset.gdn("x"), np.arange(10) * 100)

    def test_setitem_existing_column_quantity_undeclared_raises(self):
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="unit of x is not specified"):
            dataset["x"] = u.Quantity(np.arange(10), u.m)

    def test_setitem_existing_column_plain_array_unchanged(self):
        # plain arrays pass through without inspection, like add_col
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"x": u.cm})
        dataset["x"] = np.arange(10)
        np.testing.assert_array_equal(dataset.gdn("x"), np.arange(10))

    def test_unit_label_falls_back_to_declared_unit_tex(self):
        # no unit_labels entry: the declared astropy unit is rendered as
        # inline LaTeX and appended to the label
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"x": u.km / u.s})
        assert dataset.get_label_by_name("x") == r"x label $\mathrm{km\,s^{-1}}$"
        assert dataset.get_label_by_name("log10@x") == r"$\log$x label $\mathrm{km\,s^{-1}}$"

    def test_unit_label_entry_beats_declared_unit(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"x": u.cm})
        dataset.update_unit_labels({"x": "cm (comoving)"})
        assert dataset.get_label_by_name("x") == "x label cm (comoving)"

    def test_unit_label_absent_everywhere_is_label_only(self):
        dataset, _x, _y, _z = gen_dataset()
        assert dataset.get_label_by_name("x") == "x label"

    def test_unit_label_dimensionless_declared_unit_appends_nothing(self):
        # a dimensionless unit renders as an empty math environment;
        # nothing is appended in that case
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"x": u.dimensionless_unscaled})
        assert dataset.get_label_by_name("x") == "x label"

    def test_add_col_new_key_registers_quantity_unit(self):
        # a Quantity added under a NEW, undeclared name registers its own
        # unit instead of raising
        dataset, x, _y, _z = gen_dataset()
        dataset.add_col(u.Quantity(x, u.kg), "m")
        assert dataset.units["m"] == u.kg
        np.testing.assert_array_equal(dataset.gdn("m"), x)

        out = dataset.get_data_by_name("m", with_unit=True)
        assert isinstance(out, u.Quantity)
        assert out.unit == u.kg

    def test_setitem_new_key_registers_quantity_unit(self):
        # the same rule through __setitem__'s add path (str and list keys)
        dataset, x, y, _z = gen_dataset()
        dataset["m"] = u.Quantity(x, u.M_sun)
        assert dataset.units["m"] == u.M_sun
        np.testing.assert_array_equal(dataset.gdn("m"), x)

        dataset, x, y, _z = gen_dataset()
        dataset[["m", "n"]] = np.c_[x, y] * u.m
        assert dataset.units["m"] == u.m
        assert dataset.units["n"] == u.m
        np.testing.assert_array_equal(dataset.gdn("n"), y)

    def test_setitem_list_mixed_update_and_add_with_quantity(self):
        # existing column converts to its declared unit, new column
        # registers the Quantity's unit — both through the two canonical
        # column entries
        dataset, x, y, _z = gen_dataset()
        dataset.update_units({"x": u.cm})
        dataset[["x", "m"]] = np.c_[x, y] * u.m
        np.testing.assert_allclose(dataset.gdn("x"), x * 100)
        assert dataset.units["m"] == u.m
        np.testing.assert_array_equal(dataset.gdn("m"), y)

    def test_add_col_declared_unit_still_wins(self):
        # a declared unit converts the Quantity; nothing is re-registered
        dataset, x, _y, _z = gen_dataset()
        dataset.update_units({"m": u.cm})
        dataset.add_col(u.Quantity(x, u.m), "m")
        assert dataset.units["m"] == u.cm
        np.testing.assert_allclose(dataset.gdn("m"), x * 100)

    def test_add_col_scalar_quantity_new_key_registers(self):
        dataset, _x, _y, _z = gen_dataset()
        dataset.add_col(5 * u.m, "m")
        assert dataset.units["m"] == u.m
        assert np.all(dataset["m"] == 5)

    def test_add_col_quantity_sequence_same_unit_registers(self):
        # a new, undeclared column of Quantity scalars with one unit: that
        # unit is registered and plain values are stored
        dataset, _x, _y, _z = gen_dataset()
        dataset.add_col([v * u.kg for v in range(10)], "m")
        assert dataset.units["m"] == u.kg
        np.testing.assert_array_equal(dataset.gdn("m"), np.arange(10))

        # units are told apart as written (by hash): kg and 1000 g are two
        # units even though astropy's == calls them equal
        dataset, _x, _y, _z = gen_dataset()
        values = [1 * u.kg, (1 * u.kg).to(u.Unit(1000 * u.g))] + [3 * u.kg] * 8
        with pytest.raises(ValueError, match=r"different units \(kg, 1000 g\)"):
            dataset.add_col(values, "m")
        assert "m" not in dataset.units

        # separately built composite units with the same written form are
        # still one unit
        dataset, _x, _y, _z = gen_dataset()
        dataset.add_col([1 * (u.km / u.s), 2 * u.Unit("km/s")] + [3 * (u.km / u.s)] * 8, "m")
        assert dataset.units["m"] == u.km / u.s
        np.testing.assert_array_equal(dataset.gdn("m"), [1, 2] + [3] * 8)

    def test_add_col_quantity_sequence_mixed_units_undeclared_raises(self):
        # kg + g would be merged by astropy into a common unit; without a
        # declared unit that silent choice is rejected
        dataset, _x, _y, _z = gen_dataset()
        values = [1 * u.kg, 2000 * u.g] + [3 * u.kg] * 8
        with pytest.raises(ValueError, match="different units \\(kg, g\\)"):
            dataset.add_col(values, "m")
        assert "m" not in dataset.names

        # non-convertible units are rejected the same way
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="different units \\(kg, s\\)"):
            dataset.add_col([1 * u.kg, 2 * u.s] + [3 * u.kg] * 8, "m")

        # the same through an object ndarray
        with pytest.raises(ValueError, match="different units"):
            dataset.add_col(np.array([1 * u.kg, 2 * u.s] + [3 * u.kg] * 8, dtype=object), "m")

        # an element without a unit is not a unit mix but still an error
        with pytest.raises(ValueError, match="must be a Quantity"):
            dataset.add_col([1 * u.kg, 2] + [3 * u.kg] * 8, "m")

    def test_add_col_quantity_sequence_mixed_units_declared_converts(self):
        # with a declared unit there is nothing to choose: every element is
        # converted to it, convertible or not is told apart by the conversion
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"m": u.g})
        dataset.add_col([1 * u.kg, 2000 * u.g] + [3 * u.kg] * 8, "m")
        assert dataset.units["m"] == u.g
        np.testing.assert_allclose(dataset.gdn("m"), [1000, 2000] + [3000] * 8)

        # an element the declared unit cannot absorb is still an error
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"n": u.g})
        with pytest.raises(ValueError, match="non-convertible units"):
            dataset.add_col([1 * u.kg, 2 * u.s] + [3 * u.kg] * 8, "n")

    def test_setitem_existing_column_quantity_sequence(self):
        # a sequence of Quantity scalars follows the modify-existing-column
        # rule: converted to the declared unit, or rejected when undeclared
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"x": u.g})
        dataset["x"] = [v * u.kg for v in range(10)]
        np.testing.assert_array_equal(dataset.gdn("x"), np.arange(10) * 1000)

        # mixed but convertible elements convert to the declared unit
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"x": u.g})
        dataset["x"] = [1 * u.kg, 2000 * u.g] + [3 * u.kg] * 8
        np.testing.assert_allclose(dataset.gdn("x"), [1000, 2000] + [3000] * 8)

        # ...also through an object ndarray
        dataset, _x, _y, _z = gen_dataset()
        dataset.update_units({"x": u.g})
        dataset["x"] = np.array([v * u.kg for v in range(10)], dtype=object)
        np.testing.assert_array_equal(dataset.gdn("x"), np.arange(10) * 1000)

        # undeclared: rejected whatever the units
        dataset, _x, _y, _z = gen_dataset()
        with pytest.raises(ValueError, match="unit of x is not specified"):
            dataset["x"] = [v * u.kg for v in range(10)]
        with pytest.raises(ValueError, match="unit of x is not specified"):
            dataset["x"] = np.array([v * u.kg for v in range(10)], dtype=object)

    def test_constructor_dataframe_quantity_columns(self):
        # pd.DataFrame keeps a list of Quantity scalars as an object column;
        # the constructor registers the unit and stores plain values
        df = pd.DataFrame(
            {
                "x": np.arange(10),
                "m": [v * u.kg for v in np.arange(10)],
            }
        )
        dataset = Dataset(df)
        assert dataset.units["m"] == u.kg
        np.testing.assert_array_equal(dataset.gdn("m"), np.arange(10))

    def test_constructor_declared_unit_converts_quantity_columns(self):
        df = pd.DataFrame({"m": [v * u.m for v in np.arange(10)]})
        dataset = Dataset(df, units={"m": u.cm})
        assert dataset.units["m"] == u.cm
        np.testing.assert_allclose(dataset.gdn("m"), np.arange(10) * 100)

        # a mixed column converts to the declared unit
        df = pd.DataFrame({"m": [1 * u.kg, 2000 * u.g] + [3 * u.kg] * 8})
        dataset = Dataset(df, units={"m": u.g})
        np.testing.assert_allclose(dataset.gdn("m"), [1000, 2000] + [3000] * 8)

    def test_constructor_mixed_quantity_column_undeclared_raises(self):
        df = pd.DataFrame({"m": [1 * u.kg, 2000 * u.g] + [3 * u.kg] * 8})
        with pytest.raises(ValueError, match="different units \\(kg, g\\)"):
            Dataset(df)

        df = pd.DataFrame({"m": [1 * u.kg, 2 * u.s, 3 * u.kg]})
        with pytest.raises(ValueError, match="different units"):
            Dataset(df)


class TestGetLabelByNameHelper:
    def test_default_op_map(self):
        # no explicit op_map_label: the module default is used
        out = _get_label_by_name("log10@x", {"x": "x label"}, "")
        assert out == r"$\log$x label"

    def test_unknown_name_falls_back_to_name(self):
        out = _get_label_by_name("unknown", {}, "")
        assert out == "unknown"

    def test_custom_op_map_label(self):
        # the op_map_label argument governs the op prefix of '@' names
        out = _get_label_by_name(
            "ln@x", {"x": "x label"}, "", op_map_label={"ln": r"$\ln$", "log10": "L"}
        )
        assert out == r"$\ln$x label"
        # an exact label for the full name still wins
        out = _get_label_by_name(
            "ln@x", {"x": "x label", "ln@x": "custom"}, "", op_map_label={"ln": r"$\ln$"}
        )
        assert out == "custom"


class TestRandomSubsampleSeeding:
    @pytest.fixture(autouse=True)
    def _restore_global_rng(self):
        """Keep the global np.random stream where it was for later tests."""
        state = np.random.get_state()
        yield
        np.random.set_state(state)

    def test_random_state_reproducible(self):
        dataset, _x, _y, _z = gen_dataset()
        s1 = dataset.random_subsample(5, random_state=0)
        s2 = dataset.random_subsample(5, random_state=0)
        np.testing.assert_array_equal(s1, s2)

    def test_global_stream_untouched(self):
        dataset, _x, _y, _z = gen_dataset()
        np.random.seed(11)
        before = np.random.get_state()[1].copy()
        dataset.random_subsample(4, random_state=0)
        np.testing.assert_array_equal(before, np.random.get_state()[1])
