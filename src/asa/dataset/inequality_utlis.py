"""String parsers for inequality-based subsample expressions.

These helpers split subsample strings such as 'x > 1 & y < 2' into tokens
(operands, comparison operators, arithmetic operators and the ~ / & / | /
bracket combinators) so BasicDataset can evaluate them into boolean
subsamples.
"""

from __future__ import annotations

import re


def parse_inequality(inequality_string: str) -> list[str]:
    """Split an inequality string into operands and comparison operators.

    Whitespace is removed first; the string is split on <=, >=, <, > and ==
    (kept as tokens) and empty tokens are dropped, so 'a >= 1' becomes
    ['a', '>=', '1'].

    Parameters
    ----------
    inequality_string : str
        The inequality to split, e.g. 'a >= 1' or 'a > b > c'.

    Returns
    -------
    list of str
        The operands and comparison operators, in order.
    """
    # deal with ''
    splitted = re.split(r"(<=|>=|<|>|==)", inequality_string.replace(" ", ""))
    return [s for s in splitted if s != ""]


def parse_op(string: str) -> list[str]:
    """Split an arithmetic expression into operands and operators.

    Whitespace is removed first; the string is split on +, -, *, / and
    parentheses (kept as tokens; '**' is thereby split into two '*' tokens)
    and empty tokens are dropped.

    Parameters
    ----------
    string : str
        The arithmetic expression to split, e.g. 'a + b * 2'.

    Returns
    -------
    list of str
        The operands, arithmetic operators and parentheses, in order.
    """
    # +, -, *, /, **, (, )
    splitted = re.split(r"(\+|-|\*|/|\*\*|\(|\))", string.replace(" ", ""))
    return [s for s in splitted if s != ""]


def parse_and_or(string: str) -> list[str]:
    """Split a combined expression into tokens on the combinators.

    Whitespace is removed first; the string is split on ~, &, |, [ and ]
    (kept as tokens) and empty tokens are dropped.

    Parameters
    ----------
    string : str
        The combined expression to split, e.g. 'x > 1 & ~(y < 2)'.

    Returns
    -------
    list of str
        The inequality parts and the combinator tokens, in order.
    """
    # ~, &, |, [, ]
    splitted = re.split(r"(~|&|\||\[|\])", string.replace(" ", ""))
    return [s for s in splitted if s != ""]


def is_inequality(string: str, *, allow_and_or: bool = False) -> bool:
    """Return True if the string contains an inequality (comparison) operator.

    The recognized comparison operators are <=, >=, <, > and ==.

    Parameters
    ----------
    string : str
        The string to test.
    allow_and_or : bool, optional
        If True, also accept the combinator characters ~, &, |, [ and ].
        Default is False.

    Returns
    -------
    bool
        True if the string contains a comparison operator (or, with
        allow_and_or, a combinator character).
    """
    if allow_and_or:
        return re.search(r"(<=|>=|<|>|==|~|&|\||\[|\])", string) is not None
    return re.search(r"(<=|>=|<|>|==)", string) is not None
