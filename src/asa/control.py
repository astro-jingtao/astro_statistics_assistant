"""Distribution control: subsample 1D samples so that their binned distribution matches a target."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binned_statistic


def control_1d(x_A: np.ndarray,
               x_B: np.ndarray,
               mode: str = 'match_P',
               dist_target: np.ndarray | None = None,
               edges: np.ndarray | None = None,
               auto_method: str = 'intersection',
               bins: int = 10,
               _range: tuple[float, float] | list[float] | None = None,
               P_atol: float = 1e-3,
               P_rtol: float = 0,
               random_state: int | np.random.Generator | None = None,
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Control the distribution of x_A and x_B to be the same.

    Parameters
    ----------
    x_A, x_B : array_like
        1D arrays whose distributions are to be matched.
    mode : str, optional
        The matching mode. Can be 'match_P' or 'match_N'. Default is 'match_P'.
    dist_target : array_like, optional
        1D array representing the target distribution. 
        If None, the target distribution will be computed based on `auto_method`. Default is None.
    edges : array_like, optional
        1D array representing the edges of bins. 
        If None, the edges will be computed based on `auto_method`. Default is None.
    auto_method : str, optional
        Method to compute `dist_target` and `edges` if they are None. 
        Can be 'intersection', 'x_A', or 'x_B'. Default is 'intersection'.
    bins : int, optional
        Number of bins, only used when both `dist_target` and `edges` are None. Default is 10.
    _range : list of 2 elements, optional
        Range for computing `dist_target` and `edges`, only used when both `dist_target` 
        and `edges` are None. 
        If None, the range will be computed based on the minimum and maximum of the union
        set of `x_A` and `x_B`. Default is None.
    P_atol : float, optional
        Absolute tolerance for 'match_P' mode, default is 1e-3, only used when mode is 'match_P'.
    P_rtol : float, optional
        Relative tolerance for 'match_P' mode, default is 0, only used when mode is 'match_P'.
    random_state : None, int or np.random.Generator, optional
        Seed forwarded to the per-bin index draws; the global np.random
        stream is never consumed nor seeded.

    Returns
    -------
    A_index, B_index : array_like
        Indices of `x_A` and `x_B` after matching.
    dist_target : array_like
        Target distribution.
    edges : array_like
        Edges of bins.

    Raises
    ------
    ValueError
        If `dist_target` and `edges` are not both None or not None, 
        or if `mode` is not 'match_N' or 'match_P'.

    Notes
    -----
    If `dist_target` and `edges` are both None, the `dist_target` will be determined automatically.
    When auto_method is 'intersection', the target distribution will be the intersection of the
    distributions of `x_A` and `x_B`.
    When auto_method is 'x_A', the target distribution will be the distribution of `x_A`.
    When auto_method is 'x_B', the target distribution will be the distribution of `x_B`.

    Examples
    --------
    >>> x_A = np.array([1, 2, 3, 4, 5])
    >>> x_B = np.array([2, 3, 4, 5, 6])
    >>> A_index, B_index, dist_target, edges = control_1d(x_A, x_B)
    """
    if (dist_target is None) and (edges is None):
        if auto_method == 'intersection':
            if _range is None:
                x_min = np.min(np.concatenate([x_A, x_B]))
                x_max = np.max(np.concatenate([x_A, x_B]))
                _range = (x_min, x_max)

            N_A, edges = np.histogram(x_A,
                                      density=False,
                                      bins=bins,
                                      range=(_range[0], _range[1]))
            N_B, _ = np.histogram(x_B, density=False, bins=edges)
            dist_target = np.min([N_A, N_B], axis=0)
        elif auto_method == 'x_A':
            if _range is None:
                x_min = np.min(x_A)
                x_max = np.max(x_A)
                _range = (x_min, x_max)
            dist_target, edges = np.histogram(x_A,
                                              density=False,
                                              bins=bins,
                                              range=(_range[0], _range[1]))
        elif auto_method == 'x_B':
            if _range is None:
                x_min = np.min(x_B)
                x_max = np.max(x_B)
                _range = (x_min, x_max)
            dist_target, edges = np.histogram(x_B,
                                              density=False,
                                              bins=bins,
                                              range=(_range[0], _range[1]))
        else:
            raise ValueError('auto_method must be intersection, x_A or x_B')

    elif (dist_target is not None) and (edges is not None):
        pass
    else:
        raise ValueError('dist_target and edges must be both None or not None')

    if mode == 'match_P':
        # print(dist_target, edges)
        A_index = match_P_1d(x_A,
                             dist_target,
                             edges,
                             P_atol=P_atol,
                             P_rtol=P_rtol,
                             random_state=random_state)
        B_index = match_P_1d(x_B,
                             dist_target,
                             edges,
                             P_atol=P_atol,
                             P_rtol=P_rtol,
                             random_state=random_state)
    elif mode == 'match_N':
        A_index = match_N_1d(x_A, dist_target, edges, random_state=random_state)
        B_index = match_N_1d(x_B, dist_target, edges, random_state=random_state)

    else:
        raise ValueError('mode must be match_N or match_P')

    return A_index, B_index, dist_target, edges


def match_P_1d(x_parent: np.ndarray,
               P_target: np.ndarray,
               edges: np.ndarray,
               P_atol: float = 0,
               P_rtol: float = 0,
               random_state: int | np.random.Generator | None = None) -> np.ndarray:
    """
    Subsample x_parent so that its binned distribution matches a target probability distribution.

    P_target (bin probabilities, normalized internally to sum to 1) is
    matched by searching for the largest total sample count whose per-bin
    cap min(N_parent, count * P_target) still reproduces P_target within the
    given tolerances; the actual index selection is delegated to
    match_N_1d.

    random_state (None, int or np.random.Generator) seeds the per-bin index
    draws; the global np.random stream is never consumed nor seeded.

    Returns the indices of the selected samples.

    Raises
    ------
    ValueError
        If a bin with non-zero target probability has no data in x_parent,
        or if no subsample matches P_target within the tolerances.
    """

    x_parent = np.asarray(x_parent)
    P_target = np.asarray(P_target)
    P_target = P_target / P_target.sum()

    N_parent, _ = np.histogram(x_parent, bins=edges, density=False)

    if np.any((N_parent == 0) & (P_target != 0)):
        raise ValueError('x_parent have no data in non-zero bins of P_target')

    # N_max = N_parent / P_target
    # N_max[P_target == 0] = x_parent.size

    # from large to small
    # for this_N_max in np.sort(N_max)[::-1]:
    for this_N_max in np.arange(x_parent.size, 0, -1):
        N_can_have = np.min((N_parent, this_N_max * P_target),
                            axis=0).astype(int)
        P_can_have = N_can_have / N_can_have.sum()
        if np.allclose(P_can_have, P_target, atol=P_atol, rtol=P_rtol):
            N_dist_match = N_can_have
            break
    else:
        raise ValueError('No match found, try to increase P_atol or P_rtol')

    return match_N_1d(x_parent, N_dist_match, edges, random_state=random_state)


def match_N_1d(x_parent: np.ndarray,
               N_target: np.ndarray,
               edges: np.ndarray,
               random_state: int | np.random.Generator | None = None) -> np.ndarray:
    """
    Randomly subsample x_parent to given per-bin counts.

    Within each bin (the last bin includes its right edge), exactly
    N_target[i - 1] samples are drawn without replacement from a
    np.random.Generator seeded by random_state; the per-bin selections are
    combined into one index array. The global np.random stream is never
    consumed nor seeded.

    Returns the indices of the selected samples.

    Raises
    ------
    ValueError
        If N_target does not contain only integers, or if a bin holds fewer
        samples than N_target requires.
    """

    x_parent = np.asarray(x_parent)
    N_target = np.asarray(N_target)

    if N_target.dtype.kind != 'i':
        raise ValueError('N_target should contain only integers')

    edges = np.asarray(edges)
    rng = np.random.default_rng(random_state)

    _, _, bin_index = binned_statistic(x_parent,
                                       x_parent,
                                       statistic='count',
                                       bins=edges)
    # print(bin_index)
    index = np.arange(x_parent.size)
    index_selected = []
    for i in range(1, edges.size):
        in_this_bin = (bin_index == i)  # pylint: disable=superfluous-parens

        if N_target[i - 1] > in_this_bin.sum():
            right_backet = ']' if i == edges.size else ')'
            raise ValueError(
                f'x_parent have less data ({in_this_bin.sum()}) in the bin '
                f'[{edges[i - 1]}, {edges[i]}{right_backet} than N_target '
                f'requires ({N_target[i - 1]})'
            )


        if in_this_bin.any():
            # print(index[in_this_bin], N_target[i - 1], i)
            index_selected += list(
                rng.choice(index[in_this_bin],
                           size=N_target[i - 1],
                           replace=False))

    # print(index_selected)
    return np.array(index_selected)


#TODO: to implement
def match_N_nd(x_parent: np.ndarray, N_target: np.ndarray, edges: np.ndarray) -> None:
    """Not implemented yet: subsample an N-dimensional sample to given per-bin counts."""

    x_parent = np.asarray(x_parent)
    N_target = np.asarray(N_target)

    if N_target.dtype.kind != 'i':
        raise ValueError('N_target should contain only integers')

    edges = np.asarray(edges)

