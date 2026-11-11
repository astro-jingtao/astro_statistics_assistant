'''
Analytic (first-order) error propagation for elementary operations, plus a Monte-Carlo alternative.

https://en.wikipedia.org/wiki/Propagation_of_uncertainty
'''

# TODO: test cover all
# TODO: sqrt

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def sample_based_propagation(func: Callable[..., Any],
                             args: list[Any],
                             kwargs: dict[str, Any] | None = None,
                             args_pos: list[int] | None = None,
                             kwargs_key: dict[str, Any] | None = None,
                             n_samples: int = 100,
                             random_state: int | np.random.Generator | None = None) -> Any:
    '''
    Propagate uncertainties through func by Monte Carlo sampling.

    Each positional index in args_pos and each key in kwargs_key must
    reference a (value, error) pair within args/kwargs; every such value is
    replaced by n_samples Gaussian draws of shape (n_samples,) + value.shape
    and func is called once with the sampled arguments, so func must
    broadcast over the leading sample axis.

    random_state: None, int or np.random.Generator
        seed for the Gaussian draws; the global np.random stream is never
        consumed nor seeded.
    '''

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
            raise ValueError(
                f"The dimension of value and error are different for argument {i}."
            )
        size = (n_samples, *v.shape)
        args[i] = rng.normal(v, e, size=size)

    for k in kwargs_key:
        v, e = kwargs[k]
        v = np.asarray(v)
        e = np.asarray(e)
        if v.ndim != e.ndim:
            raise ValueError(
                "The dimension of value and error are different for keyword argument {k}."
            )
        size = (n_samples, *v.shape)
        kwargs[k] = rng.normal(v, e, size=size)

    return func(*args, **kwargs)


# 1 element


def log(x: np.ndarray, x_err: np.ndarray,
        with_value: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    '''
    calculate the error of log(x)
    |x_err/x|
    '''
    if with_value:
        return np.abs(x_err / x), np.log(x)
    return np.abs(x_err / x)


def log10(x: np.ndarray, x_err: np.ndarray,
          with_value: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    '''
    calculate the error of log10(x)
    |x_err/(log(10) * x)|
    '''
    if with_value:
        return np.abs(x_err / x / np.log(10)), np.log10(x)
    return np.abs(x_err / x / np.log(10))


def log10_snr(x: np.ndarray, x_snr: np.ndarray) -> np.ndarray:
    '''
    calculate the snr of log10(x)
    
    |log10(x) * x_snr * log(10)|
    '''
    return np.log10(x) * (x_snr * np.log(10))


def exp(x: np.ndarray, x_err: np.ndarray,
        with_value: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    '''
    calculate the error of exp(x)
    
    |x_err * exp(x)|
    '''
    # sourcery skip: assign-if-exp, reintroduce-else
    value = np.exp(x)
    if with_value:
        return np.abs(x_err * value), value
    return np.abs(x_err * value)


def power(x: np.ndarray, x_err: np.ndarray, a: float = 1,
          with_value: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    '''
    calculate the error of x**a
    
    |a * x**(a-1) * x_err|
    '''
    if a < 0:
        # convert x to float
        x = np.asarray(x)
        x = x.astype('float')

    if with_value:
        return np.abs(a * np.power(x, a - 1) * x_err), np.power(x, a)
    return np.abs(a * np.power(x, a - 1) * x_err)


def power_snr(x: np.ndarray, x_snr: np.ndarray, a: float = 1) -> np.ndarray:
    '''
    calculate the snr of x**a
    
    |x_snr/a|
    '''
    return np.abs(x_snr / a)


def square(x: np.ndarray, x_err: np.ndarray,
           with_value: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    '''Error of x**2, as a special case of power.'''
    return power(x, x_err, a=2, with_value=with_value)


def square_snr(x: np.ndarray, x_snr: np.ndarray) -> np.ndarray:
    '''SNR of x**2, as a special case of power_snr.'''
    return power_snr(x, x_snr, a=2)


# 2 elements


def ratio(x: np.ndarray,
          y: np.ndarray,
          x_err: np.ndarray,
          y_err: np.ndarray,
          with_value: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    '''
    The error of x/y
    |x/y| * ((x_err/x)**2 + (y_err/y)**2)**0.5
    or
    ((x_err/y)**2 + (y_err * x/y**2)**2)**0.5
    '''
    err = np.sqrt(np.square(x_err / y) + np.square((x * y_err) / np.square(y)))
    if with_value:
        return err, x / y
    return err


def multiply(x: np.ndarray,
             y: np.ndarray,
             x_err: np.ndarray,
             y_err: np.ndarray,
             with_value: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    '''
    calculate the error of xy
    sqrt(x**2 * y_err**2 + y**2 * x_err**2)
    '''
    err = np.sqrt(np.square(x_err * y) + np.square(x * y_err))
    if with_value:
        return err, x * y
    return err


# n elements


def sum(xs: np.ndarray,
        x_errs: np.ndarray,
        w: np.ndarray | None = None,
        a: np.ndarray | None = None,
        with_value: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # sourcery skip: assign-if-exp, reintroduce-else
    '''
    return the error of
    sum(x_i * w_i/sum(w_i) * a_i)
    = sum((x_err_i * w_i/sum(w_i) * a_i)**2)**0.5
    '''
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
