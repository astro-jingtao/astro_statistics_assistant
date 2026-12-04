"""Assorted helpers used across the asa package: type checks, range resolution, removal of non-finite samples, array helpers and kwargs utilities."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import inspect
import sys
from typing import Any, Final, cast

import numpy as np

_range = range


def flag_bad(x: np.ndarray) -> np.ndarray:
    """
    It returns True if the input is NaN or Inf, and False otherwise

    :param x: the input data
    :return: A boolean array of the same shape as x, where True indicates
    that the corresponding element of x is NaN or +/-inf.
    """
    return np.isnan(x) | np.isinf(x)


# TODO: move to sklearn_tools
def balance_class(
    x: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Balance the classes in a dataset by randomly removing data points from the majority class(es).

    :param x: the input data
    :param y: the labels
    :param random_state: None, int or np.random.Generator; seed for the
        draws. The global np.random stream is never seeded nor consumed.
    :return: the balanced data and labels
    """
    rng = np.random.default_rng(random_state)
    unique, counts = np.unique(y, return_counts=True)
    min_count = np.min(counts)
    idx = np.concatenate(
        [rng.choice(np.where(y == u)[0], min_count, replace=False) for u in unique]
    )
    return x[idx], y[idx]


_FLOAT_SCALARS: Final = (float, np.floating)
_INT_SCALARS: Final = (int, np.integer)
_BOOL_SCALARS: Final = (bool, np.bool_)


def _validate_kind(kind: str | None) -> None:
    """Raise ValueError unless kind is None, 'scalar' or 'array-like'."""
    if kind not in (None, "scalar", "array-like"):
        raise ValueError(f"kind should be None, 'scalar' or 'array-like', got {kind}")


def _is_array_like_of(
    x: object, scalar_types: tuple[type, ...], dtype_kinds: str, exclude: tuple[type, ...]
) -> bool:
    """Check whether x is an array-like (anything np.asarray accepts: ndarray,
    list, tuple, pandas/jax arrays, ...) whose values all are scalars of
    scalar_types (and none of `exclude`); an empty array-like counts."""
    try:
        arr = np.asarray(x)
    except (TypeError, ValueError):
        return False
    # a scalar object is not an array-like, although np.asarray makes a 0-d
    # array of it (a real 0-d ndarray still is one)
    if arr.ndim == 0 and not isinstance(x, np.ndarray):
        return False
    if arr.size == 0:
        return True
    if arr.dtype.kind in dtype_kinds:
        return True
    if arr.dtype.kind == "O":
        return all(isinstance(v, scalar_types) and not isinstance(v, exclude) for v in arr.ravel())
    return False


def _is_of_scalar_type(
    x: object,
    scalar_types: tuple[type, ...],
    dtype_kinds: str,
    *,
    kind: str | None,
    exclude: tuple[type, ...] = (),
) -> bool:
    """Base check behind is_float / is_int / is_bool / is_real_number.

    A scalar matches through isinstance(x, scalar_types); an array-like
    matches when its dtype kind is in dtype_kinds (object arrays are checked
    element by element). `kind` selects which of the two may match.
    """
    _validate_kind(kind)
    if kind != "array-like" and isinstance(x, scalar_types) and not isinstance(x, exclude):
        return True
    return kind != "scalar" and _is_array_like_of(x, scalar_types, dtype_kinds, exclude)


def is_float(x: object, *, kind: str | None = None) -> bool:
    """Check whether x is a float or an array-like of floats.

    Accepts the built-in float, every numpy floating type, and any
    array-like (ndarray, list, tuple, pandas or jax arrays, ...) whose
    values all are floats.

    Parameters
    ----------
    x : object
        The object to check.
    kind : str or None, optional
        Restricts the check: ``'scalar'`` accepts only a single number,
        ``'array-like'`` only an array-like; None (the default) accepts
        both.

    Returns
    -------
    bool
        Whether x matches.

    Raises
    ------
    ValueError
        If kind is not None, ``'scalar'`` or ``'array-like'``.
    """
    return _is_of_scalar_type(x, _FLOAT_SCALARS, "f", kind=kind)


def is_int(x: object, *, kind: str | None = None) -> bool:
    """Check whether x is an integer or an array-like of integers.

    Accepts the built-in int, every numpy integer type (signed and
    unsigned), and any array-like whose values all are integers. A bool is
    not an integer here.

    Parameters
    ----------
    x : object
        The object to check.
    kind : str or None, optional
        Restricts the check: ``'scalar'`` accepts only a single number,
        ``'array-like'`` only an array-like; None (the default) accepts
        both.

    Returns
    -------
    bool
        Whether x matches.

    Raises
    ------
    ValueError
        If kind is not None, ``'scalar'`` or ``'array-like'``.
    """
    return _is_of_scalar_type(x, _INT_SCALARS, "iu", kind=kind, exclude=_BOOL_SCALARS)


def is_bool(x: object, *, kind: str | None = None) -> bool:
    """Check whether x is a bool or an array-like of bools.

    Accepts the built-in bool, numpy's bool_, and any array-like whose
    values all are bools.

    Parameters
    ----------
    x : object
        The object to check.
    kind : str or None, optional
        Restricts the check: ``'scalar'`` accepts only a single boolean,
        ``'array-like'`` only an array-like; None (the default) accepts
        both.

    Returns
    -------
    bool
        Whether x matches.

    Raises
    ------
    ValueError
        If kind is not None, ``'scalar'`` or ``'array-like'``.
    """
    return _is_of_scalar_type(x, _BOOL_SCALARS, "b", kind=kind)


def is_real_number(x: object, *, kind: str | None = None) -> bool:
    """Check whether x is a float or an integer, or an array-like of them.

    A bool is not a real number here.

    Parameters
    ----------
    x : object
        The object to check.
    kind : str or None, optional
        Restricts the check: ``'scalar'`` accepts only a single number,
        ``'array-like'`` only an array-like; None (the default) accepts
        both.

    Returns
    -------
    bool
        Whether x matches.

    Raises
    ------
    ValueError
        If kind is not None, ``'scalar'`` or ``'array-like'``.
    """
    return _is_of_scalar_type(
        x, _FLOAT_SCALARS + _INT_SCALARS, "fiu", kind=kind, exclude=_BOOL_SCALARS
    )


def string_to_list(string: str | list[str]) -> list[str]:
    """Wrap a bare string in a one-element list; return other inputs unchanged."""
    return [string] if isinstance(string, str) else string


def is_string_or_list_of_string(x: object) -> bool:
    """Check if x is a string or a list of strings."""
    return isinstance(x, str) or (isinstance(x, list) and all(isinstance(y, str) for y in x))


def list_reshape(lst: list, shape: Sequence[int]) -> list[list]:
    """
    Reshape a list into a list of lists
    :param lst: the input list
    :param shape: the shape of the output list
    :return: a list of lists
    """
    return [lst[i : i + shape[1]] for i in _range(0, len(lst), shape[1])]


def set_range_default(x: np.ndarray) -> list[float]:
    """Return a default [min, max] range of x: [0, 1] when x is empty, a +/- 0.5 window around a single value, or the extrema of x."""
    if len(x) == 0:
        return [0, 1]
    if len(x) == 1:
        return [x[0] - 0.5, x[0] + 0.5]
    return [np.min(x), np.max(x)]


_DEFAULT_AUTO_P: Final = (1, 99)


def _is_1d_range(lst: Sequence) -> bool:
    """Check whether lst is a valid [min, max] pair with min <= max."""
    if len(lst) != 2:
        return False
    return (
        is_real_number(lst[0], kind="scalar")
        and is_real_number(lst[1], kind="scalar")
        and lst[0] <= lst[1]
    )


def _expand_auto_p(auto_p: list | None, n_arg: int) -> list:
    """auto_p normalized to one [p_min, p_max] entry (the default where None)
    per array."""
    if auto_p is None:
        return [_DEFAULT_AUTO_P for _ in range(n_arg)]
    if _is_1d_range(auto_p):
        return [auto_p for _ in range(n_arg)]
    if len(auto_p) == n_arg:
        return [p if p is not None else _DEFAULT_AUTO_P for p in auto_p]
    raise ValueError(f"auto_p ({auto_p}) can not be parsed")


def _percentile_range(x: np.ndarray, p: Sequence) -> list[float]:
    """The [p_min, p_max] percentile range of x."""
    return [np.percentile(x, p[0]), np.percentile(x, p[1])]


def _range_spec_entry(r: Any, x: np.ndarray, p: Sequence, i: int) -> list:
    """One array's range from its _range entry: None gives the plain extrema,
    'auto' the percentile range, otherwise the [min, max] pair itself."""
    if r is None:
        return set_range_default(x)
    if isinstance(r, str) and r == "auto":
        return _percentile_range(x, p)
    if _is_1d_range(r):
        return r
    raise ValueError(f"_range element {i} ({r}) can not be parsed")


def _range_spec_each(spec: str | list, args: Sequence[np.ndarray], auto_p: list) -> list:
    """Per-array ranges from a _range spec: 'auto' (percentile range of every
    array), one [min, max] for every array, or one entry (None, 'auto' or
    [min, max]) per array; auto_p supplies the percentiles."""
    n_arg = len(args)
    if spec == "auto":
        return [_percentile_range(x, p) for x, p in zip(args, auto_p)]
    if _is_1d_range(spec):
        return [spec for _ in range(n_arg)]
    if len(spec) == n_arg and not isinstance(spec, str):
        return [_range_spec_entry(r, args[i], auto_p[i], i) for i, r in enumerate(spec)]
    raise ValueError(f"_range ({spec}) can not be parsed")


def auto_set_range(
    *args: np.ndarray,
    _range: str | list | None = None,
    auto_p: list | None = None,
) -> list:
    """
    Resolve a [min, max] range for each input sample array.

    :param args: sample arrays; one range is resolved per array
    :param _range: None, 'auto', a single [min, max], or a list with one
        entry per array (each None, 'auto' or [min, max]). None uses the
        plain extrema of each array; 'auto' uses percentiles (see auto_p).
    :param auto_p: percentiles for 'auto' ranges: None for the default
        (1, 99), a single [p_min, p_max] applied to every array, or a list
        with one [p_min, p_max] (or None, for the default) entry per array
    :return: one [min, max] pair per array, unwrapped to a single pair when
        only one array is given
    :raises ValueError: if _range or auto_p cannot be parsed
    """
    if _range is None:
        range_each = [set_range_default(x) for x in args]
    else:
        range_each = _range_spec_each(_range, args, _expand_auto_p(auto_p, len(args)))

    if len(range_each) == 1:
        return range_each[0]

    return range_each


def get_kwargs_each(
    fixed_kwargs: dict[str, Any], changed_kwargs: dict[str, Any], shape: tuple[int, int]
) -> list[list[dict[str, Any]]]:
    """
    Get a list of kwargs for each element in a 2D array

    :param fixed_kwargs: a dictionary of fixed kwargs
    :param changed_kwargs: a dictionary of changed kwargs
    :param shape: the shape of the 2D array
    :return: a list of kwargs
    """
    kwargs_each: list[list[dict[str, Any]]] = []
    for i in _range(shape[0]):
        kwargs_each.append([])
        for j in _range(shape[1]):
            kwargs_each[-1].append({})
            for key, value in fixed_kwargs.items():
                kwargs_each[-1][-1][key] = value
            for key, value in changed_kwargs.items():
                kwargs_each[-1][-1][key] = value[i][j]
    return kwargs_each


def remove_bad(
    xs: list[np.ndarray], *, report: bool = False, to_transpose: list[int] | None = None
) -> list[np.ndarray | None]:
    """
    Remove samples with non-finite values from a list of arrays.

    A sample is marked bad when any array in xs is NaN or +/-inf at that
    sample (for 2D arrays, when any column of the row is bad); the same mask
    is then applied to every array. Entries listed in to_transpose are
    transposed before masking and restored afterwards, so the mask is
    applied along their other axis. None entries pass through unchanged.

    :param xs: list of arrays (or None) sharing the same sample axis
    :param report: if True, print the indices of the removed samples
    :param to_transpose: indices of the entries in xs to transpose around the masking
    :return: list of arrays with the bad samples removed (None entries kept as None)
    """

    if to_transpose is None:
        to_transpose = []

    first = next(x for x in xs if x is not None)
    n_sample = len(first) if first.ndim == 1 else first.shape[0]
    bad = np.zeros(n_sample, dtype=bool)

    for i, x in enumerate(xs):
        if x is None:
            continue
        x_used = x.T if i in to_transpose else x
        if x_used.ndim == 1:
            bad |= flag_bad(x_used)
        else:
            bad |= flag_bad(x_used).any(axis=1)
    if report and np.any(bad):
        print(f"Bad sample detected: {np.where(bad)[0]}")

    res_lst = []
    for i, x in enumerate(xs):
        if x is None:
            res_lst.append(None)
        elif i in to_transpose:
            res_lst.append(x.T[~bad].T)
        else:
            res_lst.append(x[~bad])

    return res_lst


def all_asarray(xs: list[np.ndarray | None]) -> list[np.ndarray | None]:
    """Convert every non-None entry of xs with np.asarray, keeping None entries as None."""
    return [np.asarray(x) if x is not None else None for x in xs]


def prepare_data(
    *args: np.ndarray | None,
    arg_names: list[str] | None = None,
    to_transpose: list[int] | None = None,
) -> Any:
    """Prepare sample arrays together: np.asarray, drop bad samples jointly, check emptiness.

    Every argument is converted with np.asarray; a sample that is NaN or
    +/-inf in any argument is removed from all of them (see remove_bad);
    an argument left empty by that raises ValueError. None entries pass
    through unchanged. One common entry for the regression and plotting
    layers.

    Parameters
    ----------
    *args : array-like or None
        The sample arrays, sharing the same sample axis.
    arg_names : list of str, optional
        Names of the arguments, checked against their number and used in
        the error messages.
    to_transpose : list of int, optional
        Indices of the arguments to transpose around the masking (see
        remove_bad).

    Returns
    -------
    list of ndarray or ndarray
        The prepared arrays (None entries kept as None); the single array
        itself when exactly one argument was given.

    Raises
    ------
    ValueError
        If arg_names does not match the number of arguments, or if an
        argument is empty after removing bad samples.
    """
    arrays: list[np.ndarray | None] = all_asarray(list(args))
    # cast: remove_bad handles None entries but is annotated without them
    arrays = remove_bad(cast("list[np.ndarray]", arrays), to_transpose=to_transpose)

    if arg_names is None:
        if any_empty(arrays):
            raise ValueError("Some data are empty after removing bad values.")
    elif len(arg_names) != len(args):
        raise ValueError(f"Number of {arg_names} does not match the number of data.")
    else:
        empty_lst = [
            name for arr, name in zip(arrays, arg_names) if arr is not None and is_empty(arr)
        ]
        if empty_lst:
            raise ValueError(f"Some {arg_names} are empty after removing bad values: {empty_lst}.")

    if len(arrays) == 1:
        return arrays[0]
    return arrays


def broadcast_arrays(*args: np.ndarray) -> list[np.ndarray]:
    """Broadcast any number of arrays against each other.

    Different from `np.broadcast_arrays`: a 1-D array of length n is
    spread over the leading axis of an (n, m) array (sample weights
    applied to every column), which numpy's trailing-axis broadcasting
    does not support.

    Parameters
    ----------
    *args : array-like
        The arrays to broadcast.

    Returns
    -------
    list of ndarray
        The broadcasted arrays.
    """
    if len(args) == 0:
        return []

    ones_lst = [np.ones_like(arg) for arg in args]
    all_ones = ones_lst[0]
    for ones in ones_lst[1:]:
        all_ones = all_ones * ones

    return [arg * all_ones for arg in args]


def is_empty(x: np.ndarray | list[Any]) -> bool:
    """Check if x has zero length."""
    return len(x) == 0


def any_empty(xs: list[np.ndarray | None]) -> bool:
    """Check if any non-None entry of xs is empty."""
    return any(is_empty(x) if x is not None else False for x in xs)


def all_subsample(xs: list[np.ndarray | None], idx: np.ndarray) -> list[np.ndarray | None]:
    """Index every non-None entry of xs with idx, keeping None entries as None."""
    return [x[idx] if x is not None else None for x in xs]


def get_ndim(x: np.ndarray) -> int:
    """Return the number of dimensions of x viewed as an ndarray."""
    return np.asarray(x).ndim


def get_shape(x: np.ndarray) -> tuple:
    """
    Get the shape of array-like x.

    Parameters
    ----------
    x : array-like
        The input data.

    Returns
    -------
    tuple
        The shape of x viewed as an ndarray.
    """
    return np.asarray(x).shape


def get_rank(x: np.ndarray) -> np.ndarray:
    """Return the 0-based ranks of x (argsort of argsort)."""
    return np.argsort(np.argsort(x))


def to_little_endian(x: np.ndarray) -> np.ndarray:
    """
    It takes a numpy array and returns a new numpy array with little-endian format.
    It checks if the array is already in little-endian format and returns it directly if so.

    :param x: A numpy array.
    :return: A numpy array in little-endian byte order.
    """
    x = np.array(x)
    if (x.dtype.byteorder == "<") or (x.dtype.byteorder == "=" and sys.byteorder == "little"):
        # If the array is already little-endian, return it as is.
        return x
    # Otherwise, convert to little-endian.
    return x.astype(x.dtype.newbyteorder("<"))


def deduplicate(x_o: np.ndarray, *, max_dx: float = 0.1) -> np.ndarray:
    """
    Make a sorted 1D array strictly increasing by spreading runs of duplicates.

    Within each run of equal values, the duplicates are shifted by equal
    steps of at most max_dx (also capped by the gap to the next distinct
    value); a trailing run is spread with steps of max_dx.

    :param x_o: 1D array-like, sorted in ascending order
    :param max_dx: maximum step between the spread duplicate values
    :return: the spread array (x_o itself is modified in place when it is
        already an ndarray)
    :raises ValueError: if the input is not sorted
    """

    # raise if not sorted
    if not np.all(np.diff(x_o) >= 0):
        raise ValueError("Input array must be sorted")

    x = np.asarray(x_o)
    x_last = x[0]
    i_last = 0

    for i, xi in enumerate(x):
        if xi == x_last:
            continue
        if i - i_last > 1:
            dx = min(max_dx, xi - x_last)
            delta = dx * np.arange(1, i - i_last) / (i - i_last)
            x[i_last + 1 : i] += delta
        x_last = xi
        i_last = i

    if i_last < len(x) - 1:
        dx = max_dx
        delta = dx * np.arange(1, len(x) - i_last) / (len(x) - i_last)
        x[i_last + 1 :] += delta

    return x


def set_default_kwargs(kwargs: Mapping[str, Any] | None, **defaults) -> dict[str, Any]:
    """
    Return a new dict with defaults merged in; leave `kwargs` untouched.
    Raises TypeError if kwargs is not a mapping.

    Parameters
    ----------
    kwargs : dict | None
        The keyword arguments to be set.
        Regarded as an empty dict if None.
    defaults : dict
        The default keyword arguments.

    Returns
    -------
    dict
        The updated keyword arguments.
    """
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, Mapping):
        raise TypeError(f"kwargs must be a dict-like mapping, got {type(kwargs)}")

    # shallow copy of kwargs
    new_kwargs = dict(kwargs)
    for k, v in defaults.items():
        new_kwargs.setdefault(k, v)

    return new_kwargs


def ensure_parameter_spec(
    func: Callable[..., Any], param_name: str, *, expected_default: Any = inspect.Parameter.empty
) -> None:
    """
    Validate if the function signature matches the decorator requirements.

    Args:
        func: The function to inspect.
        param_name: Name of the parameter to look for.
        expected_default: The default value the parameter must have; when it
            is inspect.Parameter.empty (the default), only the existence of
            the parameter is checked.

    Raises:
        ValueError: If the parameter is missing, or its default differs from
            expected_default.
    """
    sig = inspect.signature(func)
    params = sig.parameters

    # Check 1: Existence
    if param_name not in params:
        raise ValueError(
            f"Function '{func.__name__}' is missing the required parameter: '{param_name}'"
        )

    # Check 2: Default Value (only if strict_default is requested)
    if expected_default is not inspect.Parameter.empty:
        actual_default = params[param_name].default
        if actual_default is not expected_default:
            raise ValueError(
                f"Function '{func.__name__}' parameter '{param_name}' must have a "
                f"default value of {expected_default}, but found {actual_default}."
            )
