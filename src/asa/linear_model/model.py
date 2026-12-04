"""The linear model y = k * x + b and its presentation: the model callable, a bootstrap confidence envelope, and equation/error string formatting."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def get_linear_model(k: float, b: float) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a callable evaluating the linear model y = k * x + b.

    Returns
    -------
    func: callable
        maps x (scalar or ndarray) to k * x + b
    """

    def func(x: np.ndarray) -> np.ndarray:
        """Evaluate k * x + b."""
        return k * x + b

    return func


def get_linear_model_interval_bs(
    func_lst: list[Callable[[np.ndarray], np.ndarray]], alpha: float
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Build a pointwise confidence envelope from a list of fitted models.

    Parameters
    ----------
    func_lst: list of callables
        models sampled from the bootstrap (e.g. the 'func' of each resampled fit)
    alpha: float
        confidence level; the envelope spans the [alpha/2, 1-alpha/2] percentiles

    Returns
    -------
    func_interval: callable
        maps x to (y_lower, y_upper) percentile bounds across func_lst
    """

    def func_interval(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise (y_lower, y_upper) percentile bounds across func_lst."""
        y_lst = [func(x) for func in func_lst]
        y_l, y_u = np.percentile(y_lst, [alpha / 2 * 100, (1 - alpha / 2) * 100], axis=0)
        return y_l, y_u

    return func_interval


def get_string(
    k: float,
    b: float,
    *,
    order: str = "xy",
    x_name: str = "x",
    y_name: str = "y",
    k_err: float | None = None,
    b_err: float | None = None,
    format: str = ".2f",
) -> str:
    """
    Format a fitted line as a human-readable equation string.

    Parameters
    ----------
    k, b: float
        slope and intercept
    order: str
        'xy' writes "y = k x ± b"; 'yx' writes "x = k y ± b"
    x_name, y_name: str
        variable names shown in the equation
    k_err, b_err: float, optional
        errors rendered inline via get_with_err_str
    format: str
        float format specifier

    Returns
    -------
    str, e.g. "y = 2.00±0.10x + 1.50±0.05" (style per get_with_err_str)

    Raises
    ------
    ValueError
        If order is neither 'xy' nor 'yx'.
    """
    sign = "-" if np.sign(b) == -1 else "+"

    if order == "xy":
        return f"{y_name} = {get_with_err_str(k, k_err, format=format)}{x_name} {sign} {get_with_err_str(np.abs(b), b_err, format=format)}"
    if order == "yx":
        return f"{x_name} = {get_with_err_str(k, k_err, format=format)}{y_name} {sign} {get_with_err_str(np.abs(b), b_err, format=format)}"

    raise ValueError("order must be 'xy' or 'yx'")


def get_with_err_str(
    value: float, err: float | None, *, format: str = ".2f", err_style: str = "pm_latex"
) -> str:
    """
    Format a value together with its error, e.g. "1.23$\\pm$0.05".

    Parameters
    ----------
    value: float
        value rendered with the given float format specifier
    err: float or None
        None renders the bare value
    format: str
        float format specifier
    err_style: str
        error style passed to get_err_str ('pm_latex', 'pm_unicode', 'bracket')
    """
    err_str = get_err_str(err, style=err_style, format=format)
    return f"{value:{format}}{err_str}"


def get_err_str(err: float | None, *, style: str = "pm_latex", format: str = ".2f") -> str:
    """
    Format an error alone: '$\\pm$...' (pm_latex, default), '+/-...'
    (pm_unicode), or '(...)' (bracket); an empty string for err=None.

    Parameters
    ----------
    err: float or None
        error to format; None produces an empty string
    style: str
        one of 'pm_latex', 'pm_unicode', 'bracket'
    format: str
        float format specifier
    """

    if style not in ["pm_latex", "pm_unicode", "bracket"]:
        raise ValueError("style must be one of 'pm_latex', 'pm_unicode', 'bracket'")

    err_str = ""

    if err is not None:
        if style == "pm_latex":
            err_str = rf"$\pm${err:{format}}"
        elif style == "pm_unicode":
            err_str = f"+/-{err:{format}}"
        elif style == "bracket":
            err_str = f"({err:{format}})"

    return err_str
