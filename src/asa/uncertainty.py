"""First-order error propagation for elementary operations, plus a Monte-Carlo alternative.

The analytic formulas follow
https://en.wikipedia.org/wiki/Propagation_of_uncertainty.
"""

# TODO: test cover all
# TODO: sqrt

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def sample_based_propagation(
    func: Callable[..., Any],
    args: list[Any],
    *,
    kwargs: dict[str, Any] | None = None,
    args_pos: list[int] | None = None,
    kwargs_key: dict[str, Any] | None = None,
    n_samples: int = 100,
    random_state: int | np.random.Generator | None = None,
) -> Any:
    """Propagate uncertainties through func by Monte Carlo sampling.

    Each positional index in args_pos and each key in kwargs_key must
    reference a (value, error) pair within args/kwargs; every such value is
    replaced by n_samples Gaussian draws of shape (n_samples,) + value.shape
    and func is called once with the sampled arguments, so func must
    broadcast over the leading sample axis. args and the given kwargs dict
    are modified in place: the (value, error) pairs are replaced by the
    draws.

    Parameters
    ----------
    func : callable
        The function to propagate through.
    args : list
        The positional arguments of func; the entries listed in args_pos
        are (value, error) pairs.
    kwargs : dict or None, optional
        The keyword arguments of func; the entries listed in kwargs_key are
        (value, error) pairs. Default is None.
    args_pos : list of int or None, optional
        The positions in args of the (value, error) pairs. Default is None
        (none).
    kwargs_key : dict or None, optional
        The keys in kwargs of the (value, error) pairs; only the keys are
        used. Default is None (none).
    n_samples : int, optional
        The number of Monte Carlo draws. Default is 100.
    random_state : int or np.random.Generator or None, optional
        Seed for the Gaussian draws; the global np.random stream is never
        consumed nor seeded. Default is None.

    Returns
    -------
    Any
        The result of func, evaluated once with the sampled arguments (a
        leading sample axis of length n_samples for every propagated
        argument).

    Raises
    ------
    ValueError
        If the value and the error of a (value, error) pair have different
        dimensions.
    """

    if args_pos is None:
        args_pos = []
    if kwargs_key is None:
        kwargs_key = {}
    if kwargs is None:
        kwargs = {}

    rng = np.random.default_rng(random_state)

    for i in args_pos:
        v, e = args[i]
        v = np.asarray(v)
        e = np.asarray(e)
        if v.ndim != e.ndim:
            raise ValueError(f"The dimension of value and error are different for argument {i}.")
        size = (n_samples, *v.shape)
        args[i] = rng.normal(v, e, size=size)

    for k in kwargs_key:
        v, e = kwargs[k]
        v = np.asarray(v)
        e = np.asarray(e)
        if v.ndim != e.ndim:
            raise ValueError(
                f"The dimension of value and error are different for keyword argument {k}."
            )
        size = (n_samples, *v.shape)
        kwargs[k] = rng.normal(v, e, size=size)

    return func(*args, **kwargs)


# 1 element


def log(
    x: np.ndarray, x_err: np.ndarray, *, with_value: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    """Calculate the error of log(x).

    Parameters
    ----------
    x : array_like
        The input value(s).
    x_err : array_like
        The error(s) of x.
    with_value : bool, optional
        If True, return the value together with the error. Default is False.

    Returns
    -------
    ndarray
        The error of log(x), ``|x_err / x|``.
    tuple of ndarray
        ``(error, log(x))`` instead, when with_value is True.
    """
    if with_value:
        return np.abs(x_err / x), np.log(x)
    return np.abs(x_err / x)


def log10(
    x: np.ndarray, x_err: np.ndarray, *, with_value: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    """Calculate the error of log10(x).

    Parameters
    ----------
    x : array_like
        The input value(s).
    x_err : array_like
        The error(s) of x.
    with_value : bool, optional
        If True, return the value together with the error. Default is False.

    Returns
    -------
    ndarray
        The error of log10(x), ``|x_err / (log(10) * x)|``.
    tuple of ndarray
        ``(error, log10(x))`` instead, when with_value is True.
    """
    if with_value:
        return np.abs(x_err / x / np.log(10)), np.log10(x)
    return np.abs(x_err / x / np.log(10))


def log10_snr(x: np.ndarray, x_snr: np.ndarray) -> np.ndarray:
    """Calculate the SNR of log10(x).

    Parameters
    ----------
    x : array_like
        The input value(s).
    x_snr : array_like
        The SNR of x.

    Returns
    -------
    ndarray
        The SNR of log10(x), ``log10(x) * x_snr * log(10)``.
    """
    return np.log10(x) * (x_snr * np.log(10))


def exp(
    x: np.ndarray, x_err: np.ndarray, *, with_value: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Calculate the error of exp(x).

    Parameters
    ----------
    x : array_like
        The input value(s).
    x_err : array_like
        The error(s) of x.
    with_value : bool, optional
        If True, return the value together with the error. Default is False.

    Returns
    -------
    ndarray
        The error of exp(x), ``|x_err * exp(x)|``.
    tuple of ndarray
        ``(error, exp(x))`` instead, when with_value is True.
    """
    # sourcery skip: assign-if-exp, reintroduce-else
    value = np.exp(x)
    if with_value:
        return np.abs(x_err * value), value
    return np.abs(x_err * value)


def power(
    x: np.ndarray, x_err: np.ndarray, *, a: float = 1, with_value: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Calculate the error of x**a.

    Parameters
    ----------
    x : array_like
        The input value(s); converted to float when a < 0.
    x_err : array_like
        The error(s) of x.
    a : float, optional
        The exponent. Default is 1.
    with_value : bool, optional
        If True, return the value together with the error. Default is False.

    Returns
    -------
    ndarray
        The error of x**a, ``|a * x**(a - 1) * x_err|``.
    tuple of ndarray
        ``(error, x**a)`` instead, when with_value is True.
    """
    if a < 0:
        # convert x to float
        x = np.asarray(x)
        x = x.astype("float")

    if with_value:
        return np.abs(a * np.power(x, a - 1) * x_err), np.power(x, a)
    return np.abs(a * np.power(x, a - 1) * x_err)


def power_snr(x: np.ndarray, x_snr: np.ndarray, *, a: float = 1) -> np.ndarray:
    """Calculate the SNR of x**a.

    Parameters
    ----------
    x : array_like
        The input value(s).
    x_snr : array_like
        The SNR of x.
    a : float, optional
        The exponent. Default is 1.

    Returns
    -------
    ndarray
        The SNR of x**a, ``|x_snr / a|``.
    """
    return np.abs(x_snr / a)


def square(
    x: np.ndarray, x_err: np.ndarray, *, with_value: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Return the error of x**2, as a special case of power.

    Parameters
    ----------
    x : array_like
        The input value(s).
    x_err : array_like
        The error(s) of x.
    with_value : bool, optional
        If True, return the value together with the error. Default is False.

    Returns
    -------
    ndarray
        The error of x**2.
    tuple of ndarray
        ``(error, x**2)`` instead, when with_value is True.
    """
    return power(x, x_err, a=2, with_value=with_value)


def square_snr(x: np.ndarray, x_snr: np.ndarray) -> np.ndarray:
    """Return the SNR of x**2, as a special case of power_snr.

    Parameters
    ----------
    x : array_like
        The input value(s).
    x_snr : array_like
        The SNR of x.

    Returns
    -------
    ndarray
        The SNR of x**2, ``|x_snr / 2|``.
    """
    return power_snr(x, x_snr, a=2)


# 2 elements


def ratio(
    x: np.ndarray, y: np.ndarray, x_err: np.ndarray, y_err: np.ndarray, *, with_value: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    """Calculate the error of x / y.

    The error is ``|x/y| * ((x_err/x)**2 + (y_err/y)**2)**0.5``, which equals
    ``((x_err/y)**2 + (y_err * x/y**2)**2)**0.5``.

    Parameters
    ----------
    x : array_like
        The numerator.
    y : array_like
        The denominator.
    x_err : array_like
        The error(s) of x.
    y_err : array_like
        The error(s) of y.
    with_value : bool, optional
        If True, return the value together with the error. Default is False.

    Returns
    -------
    ndarray
        The error of x / y.
    tuple of ndarray
        ``(error, x / y)`` instead, when with_value is True.
    """
    err = np.sqrt(np.square(x_err / y) + np.square((x * y_err) / np.square(y)))
    if with_value:
        return err, x / y
    return err


def multiply(
    x: np.ndarray, y: np.ndarray, x_err: np.ndarray, y_err: np.ndarray, *, with_value: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    """Calculate the error of x*y.

    The error is ``sqrt(x**2 * y_err**2 + y**2 * x_err**2)``.

    Parameters
    ----------
    x : array_like
        The first factor.
    y : array_like
        The second factor.
    x_err : array_like
        The error(s) of x.
    y_err : array_like
        The error(s) of y.
    with_value : bool, optional
        If True, return the value together with the error. Default is False.

    Returns
    -------
    ndarray
        The error of x*y.
    tuple of ndarray
        ``(error, x * y)`` instead, when with_value is True.
    """
    err = np.sqrt(np.square(x_err * y) + np.square(x * y_err))
    if with_value:
        return err, x * y
    return err


# n elements


def sum(
    xs: np.ndarray,
    x_errs: np.ndarray,
    *,
    w: np.ndarray | None = None,
    a: np.ndarray | None = None,
    with_value: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    """Return the error of sum(x_i * w_i / sum(w) * a_i).

    The error is ``sum((x_err_i * w_i / sum(w) * a_i)**2)**0.5``, the sum
    running along axis 0.

    Parameters
    ----------
    xs : array_like
        The values to sum, along axis 0.
    x_errs : array_like
        The errors of xs.
    w : array_like or None, optional
        The weights: each weight enters as ``w_i / sum(w)``. Default is None
        (no weighting).
    a : array_like or None, optional
        The coefficients a_i. Default is None (all ones).
    with_value : bool, optional
        If True, return the value together with the error. Default is False.

    Returns
    -------
    ndarray
        The error of the weighted sum.
    tuple of ndarray
        ``(error, the weighted sum)`` instead, when with_value is True.
    """
    x_errs = np.asarray(x_errs)
    if a is None:
        a = np.ones_like(x_errs)
    if w is not None:
        a = a * w / np.sum(w)
    x_errs = x_errs * a
    err = np.sqrt(np.sum(np.square(x_errs), axis=0))
    if with_value:
        return err, np.sum(xs * a, axis=0)
    return err
