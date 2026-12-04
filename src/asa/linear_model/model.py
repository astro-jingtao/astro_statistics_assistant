"""The linear model y = k * x + b and its presentation: the model callable, a bootstrap confidence envelope, and equation/error string formatting."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def get_linear_model(k: float, b: float) -> Callable[[np.ndarray], np.ndarray]:
    """Return a callable evaluating the linear model y = k * x + b.

    Parameters
    ----------
    k : float
        Slope of the line.
    b : float
        Intercept of the line.

    Returns
    -------
    callable
        func, mapping x (scalar or ndarray) to k * x + b.
    """

    def func(x: np.ndarray) -> np.ndarray:
        """Evaluate k * x + b."""
        return k * x + b

    return func


def get_linear_model_interval_bs(
    func_lst: list[Callable[[np.ndarray], np.ndarray]], alpha: float
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Build a pointwise confidence envelope from a list of fitted models.

    Parameters
    ----------
    func_lst : list of callable
        Models sampled from the bootstrap (e.g. the 'func' of each resampled
        fit).
    alpha : float
        Confidence level; the envelope spans the [alpha / 2, 1 - alpha / 2]
        percentiles.

    Returns
    -------
    callable
        func_interval, mapping x to the (y_lower, y_upper) percentile bounds
        across func_lst, evaluated pointwise.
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
    """Format a fitted line as a human-readable equation string.

    Parameters
    ----------
    k : float
        Slope.
    b : float
        Intercept; its absolute value is printed, behind a sign that follows
        the sign of b.
    order : str, optional
        'xy' writes "y = k x ± b"; 'yx' writes "x = k y ± b". Default is
        'xy'.
    x_name : str, optional
        Variable name shown for x in the equation. Default is 'x'.
    y_name : str, optional
        Variable name shown for y in the equation. Default is 'y'.
    k_err : float or None, optional
        Error of k, rendered inline via get_with_err_str (None renders the
        bare value). Default is None.
    b_err : float or None, optional
        Error of b, rendered inline via get_with_err_str (None renders the
        bare value). Default is None.
    format : str, optional
        Float format specifier. Default is '.2f'.

    Returns
    -------
    str
        The equation, e.g. "y = 2.00±0.10x + 1.50±0.05" (style per
        get_with_err_str).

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
    """Format a value together with its error, e.g. "1.23$\\pm$0.05".

    Parameters
    ----------
    value : float
        Value rendered with the given float format specifier.
    err : float or None
        Error of the value, appended in the chosen style; None renders the
        bare value.
    format : str, optional
        Float format specifier. Default is '.2f'.
    err_style : str, optional
        Error style passed to get_err_str ('pm_latex', 'pm_unicode',
        'bracket'). Default is 'pm_latex'.

    Returns
    -------
    str
        The formatted value, followed by the formatted error when err is
        given.

    Raises
    ------
    ValueError
        If err_style is not one of 'pm_latex', 'pm_unicode', 'bracket'.
    """
    err_str = get_err_str(err, style=err_style, format=format)
    return f"{value:{format}}{err_str}"


def get_err_str(err: float | None, *, style: str = "pm_latex", format: str = ".2f") -> str:
    """Format an error alone: '$\\pm$...' (pm_latex), '+/-...' (pm_unicode), or '(...)' (bracket).

    An empty string is returned for err=None.

    Parameters
    ----------
    err : float or None
        Error to format; None produces an empty string.
    style : str, optional
        One of 'pm_latex', 'pm_unicode', 'bracket'. Default is 'pm_latex'.
    format : str, optional
        Float format specifier. Default is '.2f'.

    Returns
    -------
    str
        The formatted error, or '' when err is None.

    Raises
    ------
    ValueError
        If style is not one of 'pm_latex', 'pm_unicode', 'bracket'.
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
