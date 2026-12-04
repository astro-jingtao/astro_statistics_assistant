import sys

import numpy as np
import pytest

from asa.utils import (
    all_subsample,
    auto_set_range,
    balance_class,
    deduplicate,
    ensure_parameter_spec,
    get_kwargs_each,
    get_ndim,
    get_shape,
    is_bool,
    is_float,
    is_int,
    is_real_number,
    list_reshape,
    prepare_data,
    remove_bad,
    set_default_kwargs,
    to_little_endian,
)


class TestUtils:
    def test_list_reshape(self):
        lst = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        shape = (3, 3)
        expected_output = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        assert list_reshape(lst, shape) == expected_output

        lst = [1, 2, 3, 4, 5, 6, 7, 8]
        shape = (2, 4)
        expected_output = [[1, 2, 3, 4], [5, 6, 7, 8]]
        assert list_reshape(lst, shape) == expected_output

    def test_is_bool(self):
        assert not is_bool(0.1)
        assert not is_bool(np.float32(0.1))
        assert not is_bool(np.float64(0.1))
        assert not is_bool(np.array([0.1, 0.2, 0.3], dtype=np.float32))
        assert not is_bool([0.1, 0.2, 0.3])

        assert not is_bool(1)
        assert not is_bool(np.int32(1))
        assert not is_bool([1, 2, 3])

        assert not is_bool("a")
        assert not is_bool(np.array(["a", "b", "c"]))
        assert not is_bool([True, 0.1])

        assert is_bool(True)
        assert is_bool(np.bool_(True))
        assert is_bool(np.ones(10, dtype=bool))
        assert is_bool([True, False, True])
        assert is_bool((True, False))

        # kind restricts the check like is_float / is_int
        assert is_bool(True, kind="scalar")
        assert not is_bool(np.ones(10, dtype=bool), kind="scalar")
        assert is_bool(np.ones(10, dtype=bool), kind="array-like")
        assert not is_bool(True, kind="array-like")
        with pytest.raises(ValueError, match="kind should be"):
            is_bool(True, kind="other")

    def test_balance_class(self):

        x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        y = np.array([0, 1, 2])

        x_balanced, y_balanced = balance_class(x, y, random_state=0)

        assert x_balanced.shape == (3, 3)
        assert y_balanced.shape == (3,)

        x = np.random.normal(size=(100, 10))
        y = np.random.randint(0, 4, size=(100,))
        y[y == 3] = 2

        x_balanced, y_balanced = balance_class(x, y, random_state=0)

        _, counts = np.unique(y, return_counts=True)

        assert x_balanced.shape == (3 * counts.min(), 10)
        assert y_balanced.shape == (3 * counts.min(),)

        for i in range(3):
            assert (y_balanced == i).sum() == (y_balanced == 0).sum()

        # random_state draws reproducibly and never seeds the global stream
        x1, _ = balance_class(x, y, random_state=0)
        x2, _ = balance_class(x, y, random_state=0)
        np.testing.assert_array_equal(x1, x2)

        state = np.random.get_state()
        np.random.seed(5)
        before = np.random.get_state()[1].copy()
        balance_class(x, y, random_state=0)
        np.testing.assert_array_equal(before, np.random.get_state()[1])
        np.random.set_state(state)


class _ArrayLike:
    """Minimal array-like protocol object (anything np.asarray accepts)."""

    def __init__(self, values: object) -> None:
        self.values = values

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        return np.asarray(self.values, dtype=dtype)


class TestIsFloat:
    def test_any(self):
        assert is_float(0.1)
        assert is_float(np.float16(0.1))
        assert is_float(np.float32(0.1))
        assert is_float(np.float64(0.1))
        assert is_float(np.array([0.1, 0.2, 0.3], dtype=np.float32))
        assert is_float(np.array([0.1, 0.2, 0.3], dtype=np.float64))
        assert is_float([0.1, 0.2, 0.3])
        assert is_float((0.1, 0.2, 0.3))
        assert is_float(np.array(0.5))

        assert not is_float(1)
        assert not is_float(np.int32(1))
        assert not is_float(np.int64(1))
        assert not is_float(np.array([1, 2, 3], dtype=np.int32))

        assert not is_float("a")
        assert not is_float(np.array(["a", "b", "c"]))
        assert not is_float([0.1, 0.2, "a"])
        assert not is_float(None)
        assert not is_float({"a": 1})
        assert not is_float(1 + 2j)

        assert not is_float(np.ones(10, dtype=bool))
        assert not is_float(np.zeros(10, dtype=str))
        # a ragged sequence is not an array-like np.asarray can read
        assert not is_float([[1.0, 2.0], [3.0]])

    def test_scalar(self):
        assert is_float(0.1, kind="scalar")
        assert is_float(np.float32(0.1), kind="scalar")
        assert is_float(np.float64(0.1), kind="scalar")
        assert not is_float(np.array([0.1, 0.2, 0.3], dtype=np.float32), kind="scalar")
        assert not is_float([0.1, 0.2, 0.3], kind="scalar")
        assert not is_float(np.array(0.5), kind="scalar")

    def test_array_like(self):
        assert not is_float(0.1, kind="array-like")
        assert not is_float(np.float32(0.1), kind="array-like")
        assert is_float(np.array([0.1, 0.2, 0.3], dtype=np.float32), kind="array-like")
        assert is_float([0.1, 0.2, 0.3], kind="array-like")
        assert is_float((0.1, 0.2), kind="array-like")
        assert is_float(_ArrayLike([0.1, 0.2]), kind="array-like")
        # an int/float mix is a float array
        assert is_float([1, 2.0], kind="array-like")
        # an object array is judged element by element
        assert is_float(np.array([1.0, 2.0], dtype=object), kind="array-like")
        assert not is_float(np.array([1.0, "a"], dtype=object), kind="array-like")
        # an empty array-like counts
        assert is_float([], kind="array-like")


class TestIsInt:
    def test_any(self):
        assert not is_int(0.1)
        assert not is_int(np.float32(0.1))
        assert not is_int(np.float64(0.1))
        assert not is_int(np.array([0.1, 0.2, 0.3], dtype=np.float32))
        assert not is_int([0.1, 0.2, 0.3])
        assert not is_int([1, 2.0])

        assert is_int(1)
        assert is_int(10**30)
        assert is_int(np.int32(1))
        assert is_int(np.int64(1))
        assert is_int(np.uint8(1))
        assert is_int(np.array([1, 2, 3], dtype=np.int32))
        assert is_int(np.array([1, 2, 3], dtype=np.uint64))
        assert is_int([1, 2, 3])
        assert is_int((1, 2, 3))
        assert is_int(range(3))
        assert is_int(np.array(1))

        # a bool is not an integer
        assert not is_int(True)
        assert not is_int(np.bool_(True))
        assert not is_int([True, False])
        assert not is_int(np.array([True, False]))

        assert not is_int("a")
        assert not is_int(np.array(["a", "b", "c"]))
        assert not is_int([0.1, 0.2, "a"])
        assert not is_int(np.zeros(10, dtype=str))

    def test_scalar(self):
        assert is_int(1, kind="scalar")
        assert is_int(np.int32(1), kind="scalar")
        assert is_int(np.int64(1), kind="scalar")
        assert not is_int(np.array([1, 2, 3], dtype=np.int32), kind="scalar")
        assert not is_int([1, 2, 3], kind="scalar")
        assert not is_int(True, kind="scalar")

    def test_array_like(self):
        assert not is_int(1, kind="array-like")
        assert not is_int(np.int32(1), kind="array-like")
        assert is_int(np.array([1, 2, 3], dtype=np.int32), kind="array-like")
        assert is_int(np.array([1, 2, 3], dtype=np.int64), kind="array-like")
        assert is_int([1, 2, 3], kind="array-like")
        assert is_int(_ArrayLike([1, 2]), kind="array-like")
        assert not is_int(np.array([True]), kind="array-like")


class TestIsRealNumber:
    def test_any(self):
        assert is_real_number(1)
        assert is_real_number(0.5)
        assert is_real_number(np.float32(0.5))
        assert is_real_number([1, 2.0])
        assert is_real_number((1, 0.5))
        assert is_real_number(np.array([1, 2]))

        assert not is_real_number(True)
        assert not is_real_number(np.bool_(False))
        assert not is_real_number([True, False])
        assert not is_real_number("a")
        assert not is_real_number(None)
        assert not is_real_number([1, "a"])

    def test_kind(self):
        assert is_real_number(1, kind="scalar")
        assert not is_real_number([1], kind="scalar")
        assert is_real_number([1], kind="array-like")
        assert not is_real_number(1, kind="array-like")


class TestIsKindValidation:
    @pytest.mark.parametrize("predicate", [is_float, is_int, is_bool, is_real_number])
    def test_bad_kind(self, predicate):
        with pytest.raises(ValueError, match="kind should be None, 'scalar' or 'array-like'"):
            predicate(1, kind="number")

    def test_old_type_keyword_is_gone(self):
        with pytest.raises(TypeError):
            is_float(1.0, _type="bad")


class TestAutoSetRange:
    def test_2d_minmax(self):
        assert np.array_equal(
            auto_set_range([1, 2, 3], [4, 5, 6], _range=None, auto_p=None), [[1, 3], [4, 6]]
        )

    def test_2d_preset_1drange(self):
        assert np.array_equal(
            auto_set_range([1, 2, 3], [4, 5, 6], _range=[1, 3], auto_p=None), [[1, 3], [1, 3]]
        )

    def test_2d_partial_preset(self):
        assert np.array_equal(
            auto_set_range([1, 2, 3], [4, 5, 6], _range=[[2, 8], None], auto_p=None),
            [[2, 8], [4, 6]],
        )

    def test_2d_auto_p(self):
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        _range = auto_set_range(x, y, _range="auto", auto_p=(1, 99))
        assert np.array_equal(_range, [np.percentile(x, [1, 99]), np.percentile(y, [1, 99])])

    def test_2d_partial_auto_p(self):
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        _range = auto_set_range(x, y, _range=[[1, 4], "auto"], auto_p=(1, 99))
        assert np.array_equal(_range, [[1, 4], np.percentile(y, [1, 99])])

    def test_2d_single(self):

        assert np.array_equal(
            auto_set_range([1], [4], _range=None, auto_p=None), [[0.5, 1.5], [3.5, 4.5]]
        )

    def test_2d_empty(self):
        assert np.array_equal(auto_set_range([], [], _range=None, auto_p=None), [[0, 1], [0, 1]])

    def test_1d_minmax(self):
        assert np.array_equal(auto_set_range([1, 2, 3], _range=None, auto_p=None), [1, 3])

    def test_1d_preset(self):
        assert np.array_equal(auto_set_range([1, 2, 3], _range=[10, 20], auto_p=None), [10, 20])

    def test_3d_minmax(self):
        assert np.array_equal(
            auto_set_range([1, 2, 3], [4, 5, 6], [7, 8, 9], _range=None, auto_p=None),
            [[1, 3], [4, 6], [7, 9]],
        )


class TestToLittle:
    expected_byteorder = "=" if sys.byteorder == "little" else "<"

    def test_big_endian_input(self):  # sourcery skip: class-extract-method
        # Test input with big-endian byte order
        arr = np.array([1, 2, 3], dtype=">f")
        result = to_little_endian(arr)
        # Verify that the byte order is converted to little-endian
        assert result.dtype.byteorder == "<"

    def test_little_endian_input(self):
        # Test input that is already in little-endian format
        arr = np.array([1, 2, 3], dtype="<f")
        result = to_little_endian(arr)
        # Check if the byte order remains unchanged
        assert result.dtype.byteorder == self.expected_byteorder

    def test_native_endian_input(self):
        # Test input using the system's default byte order when the system is little-endian
        arr = np.array([1, 2, 3], dtype="=f")
        result = to_little_endian(arr)
        # Check if the byte order is set correctly based on system's endianess
        assert result.dtype.byteorder == self.expected_byteorder

    def test_single_byte_dtype(self):
        # Test with a single-byte data type where byte order is irrelevant
        arr = np.array([1, 2, 3], dtype="uint8")
        result = to_little_endian(arr)
        # Ensure that the byte order remains unchanged ('|' indicates not applicable)
        assert result.dtype.byteorder == "|"


class TestAllSubsample:
    def test_empty_list(self):
        # Test with an empty list
        xs = []
        idx = 0
        assert all_subsample(xs, idx) == []

    def test_none_element(self):
        # Test with a list containing None
        xs = [None]
        idx = 0
        assert all_subsample(xs, idx) == [None]

    def test_1d_array(self):
        # Test with a list containing a 1D numpy array
        xs = [np.array([1, 2, 3])]
        idx = [0, 2]
        assert np.array_equal(all_subsample(xs, idx)[0], np.array([1, 3]))

    def test_2d_array(self):
        # Test with a list containing a 2D numpy array
        xs = [np.array([[1, 2], [3, 4], [5, 6]])]
        idx = [0, 1]
        expected = [np.array([[1, 2], [3, 4]])]
        result = all_subsample(xs, idx)

        assert len(result) == 1
        assert np.allclose(result[0], expected[0])


class TestRemoveBad:
    def test_nan(self):
        x = np.random.normal(size=100)
        x[10:14] = np.nan
        assert np.array_equal(remove_bad([x])[0], x[~np.isnan(x)])

    def test_inf(self):
        x = np.random.normal(size=100)
        x[10:14] = np.inf
        assert np.array_equal(remove_bad([x])[0], x[~np.isinf(x)])

    def test_mixed(self):
        x = np.random.normal(size=100)
        x[10:14] = np.nan
        y = np.random.normal(size=100)
        y[80:84] = np.inf
        _x, _y = remove_bad([x, y])
        assert np.array_equal(_x, x[~np.isnan(x) & ~np.isinf(y)])
        assert np.array_equal(_y, y[~np.isnan(x) & ~np.isinf(y)])

    def test_2d_array(self):
        X = np.random.normal(size=(100, 10))
        X[10:14, 0] = np.nan
        assert np.array_equal(remove_bad([X])[0], X[~np.isnan(X[:, 0])])

    def test_none_element(self):
        x = np.random.normal(size=100)
        y = np.random.normal(size=100)
        y[80:84] = np.nan
        z = None
        _x, _y, _z = remove_bad([x, y, z])
        assert np.array_equal(_x, x[~np.isnan(y)])
        assert np.array_equal(_y, y[~np.isnan(y)])
        assert _z is None

    def test_none_first(self):
        # the sample count comes from the first non-None entry
        x = np.random.normal(size=100)
        x[80:84] = np.nan
        y = np.random.normal(size=100)
        _z, _x, _y = remove_bad([None, x, y])
        assert _z is None
        assert np.array_equal(_x, x[~np.isnan(x)])
        assert np.array_equal(_y, y[~np.isnan(x)])

    def test_transpose(self):
        x = np.random.normal(size=100)
        X = np.random.normal(size=(100, 10))
        X[10:14, 0] = np.nan
        X = X.T
        _x, _X = remove_bad([x, X], to_transpose=[1])
        is_good = ~np.isnan(X[0, :])
        assert np.array_equal(_x, x[is_good])
        assert np.array_equal(_X, X[:, is_good])


class TestDeduplicate:
    def test_small_difference(self):
        x_dedup = deduplicate([1.0, 1.0, 1.0, 1.05], max_dx=0.1)
        assert np.all(np.diff(x_dedup) > 0)

    def test_all_same(self):
        x_dedup = deduplicate([1.0, 1.0, 1.0, 1.0], max_dx=0.1)
        assert np.all(np.diff(x_dedup) > 0)

    def test_not_sorted(self):
        with pytest.raises(ValueError, match="Input array must be sorted"):
            deduplicate([1.0, 2.0, 1.0, 3.0])


class TestUtilsMore:
    def test_is_float_bad_type(self):
        with pytest.raises(ValueError, match="kind should be"):
            is_float(1.0, kind="bad")

    def test_auto_set_range_auto_p_per_arg(self):
        x = np.arange(100, dtype=float)
        y = np.arange(100, dtype=float) * 2
        out = auto_set_range(x, y, _range="auto", auto_p=[None, (5, 95)])
        assert len(out) == 2
        assert np.isclose(out[1][0], np.percentile(y, 5))

    def test_auto_set_range_bad_auto_p(self):
        x = np.arange(10, dtype=float)
        y = np.arange(10, dtype=float)
        with pytest.raises(ValueError, match="auto_p"):
            auto_set_range(x, y, _range="auto", auto_p=[1, 2, 3])

    def test_auto_set_range_bad_range_element(self):
        x = np.arange(10, dtype=float)
        y = np.arange(10, dtype=float)
        with pytest.raises(ValueError, match="_range element"):
            auto_set_range(x, y, _range=[[0, 1], "xx"])

    def test_auto_set_range_bad_range(self):
        x = np.arange(10, dtype=float)
        y = np.arange(10, dtype=float)
        with pytest.raises(ValueError, match="_range"):
            auto_set_range(x, y, _range=[0, 1, 2])

    def test_get_kwargs_each(self):
        fixed = {"a": 1}
        changed = {"b": [[1, 2], [3, 4]]}
        out = get_kwargs_each(fixed, changed, (2, 2))
        assert out == [[{"a": 1, "b": 1}, {"a": 1, "b": 2}], [{"a": 1, "b": 3}, {"a": 1, "b": 4}]]

    def test_remove_bad_report(self, capsys):
        x = np.array([1.0, np.nan, 3.0])
        remove_bad([x], report=True)
        assert "Bad sample detected" in capsys.readouterr().out

    def test_get_ndim_and_shape(self):
        assert get_ndim([[1, 2], [3, 4]]) == 2
        assert get_shape([[1, 2], [3, 4]]) == (2, 2)

    def test_set_default_kwargs(self):
        out = set_default_kwargs(None, color="red")
        assert out == {"color": "red"}
        out = set_default_kwargs({"color": "blue", "ls": "-"}, color="red")
        assert out == {"color": "blue", "ls": "-"}
        with pytest.raises(TypeError, match="dict-like"):
            set_default_kwargs(["not", "a", "mapping"])

    def test_ensure_parameter_spec(self):
        def f(a, b=5):
            return a, b

        ensure_parameter_spec(f, "b")
        ensure_parameter_spec(f, "b", expected_default=5)
        with pytest.raises(ValueError, match="missing the required parameter"):
            ensure_parameter_spec(f, "c")
        with pytest.raises(ValueError, match="default value"):
            ensure_parameter_spec(f, "b", expected_default=7)


class TestPrepareData:
    def test_single_argument_is_unwrapped(self):
        out = prepare_data(np.array([1.0, np.nan, 3.0]))
        assert isinstance(out, np.ndarray)
        np.testing.assert_array_equal(out, [1.0, 3.0])

    def test_joint_removal_and_none_passthrough(self):
        x, y, w = prepare_data(np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0]), None)
        np.testing.assert_array_equal(x, [1.0, 3.0])
        np.testing.assert_array_equal(y, [1.0, 3.0])
        assert w is None

    def test_to_transpose(self):
        # X is given features-by-samples; to_transpose applies the sample mask
        # along its other axis
        x, X = prepare_data(
            np.array([1.0, 2.0, 3.0]),
            np.array([[1.0, 2.0, 4.0], [np.nan, 3.0, 5.0]]),
            to_transpose=[1],
        )
        np.testing.assert_array_equal(x, [2.0, 3.0])
        np.testing.assert_array_equal(X, [[2.0, 4.0], [3.0, 5.0]])

    def test_empty_and_arg_names(self):
        with pytest.raises(ValueError, match="Some data are empty"):
            prepare_data(np.array([np.nan, np.nan]))
        with pytest.raises(ValueError, match="does not match the number of data"):
            prepare_data(np.ones(3), np.ones(3), arg_names=["x"])
        # the removal is joint, so every named argument is empty together
        with pytest.raises(ValueError, match=r"are empty after removing bad values: \['x', 'z'\]"):
            prepare_data(np.ones(3), np.full(3, np.nan), arg_names=["x", "z"])
