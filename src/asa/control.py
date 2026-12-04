"""Distribution control: subsample samples so that their binned distribution matches a target.

control_1d matches two 1D samples to a common target distribution;
match_P_1d, match_N_1d and match_N_nd subsample one sample to a target
probability distribution or to given per-bin counts.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binned_statistic


def _auto_target(
    x_A: np.ndarray,
    x_B: np.ndarray,
    auto_method: str,
    bins: int,
    _range: tuple[float, float] | list[float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive (dist_target, edges) from the samples themselves.

    The target is the per-bin minimum of the two histograms ('intersection'),
    or the histogram of x_A or x_B, over `bins` equal-width bins spanning
    _range (default: the union of the two samples for 'intersection', the
    sample's own extent otherwise).

    Parameters
    ----------
    x_A : array_like
        The first sample.
    x_B : array_like
        The second sample.
    auto_method : str
        'intersection', 'x_A' or 'x_B'.
    bins : int
        The number of equal-width bins.
    _range : tuple of float or list of float or None
        The [min, max] range spanned by the bins; None uses the default
        extent.

    Returns
    -------
    ndarray
        dist_target: the target distribution, as per-bin counts.
    ndarray
        edges: the edges of the bins.

    Raises
    ------
    ValueError
        If auto_method is not 'intersection', 'x_A' or 'x_B'.
    """
    if auto_method == "intersection":
        if _range is None:
            _range = (np.min(np.concatenate([x_A, x_B])), np.max(np.concatenate([x_A, x_B])))
        N_A, edges = np.histogram(x_A, density=False, bins=bins, range=(_range[0], _range[1]))
        N_B, _ = np.histogram(x_B, density=False, bins=edges)
        return np.min([N_A, N_B], axis=0), edges
    if auto_method in ("x_A", "x_B"):
        x = x_A if auto_method == "x_A" else x_B
        if _range is None:
            _range = (np.min(x), np.max(x))
        return np.histogram(x, density=False, bins=bins, range=(_range[0], _range[1]))
    raise ValueError("auto_method must be intersection, x_A or x_B")


def control_1d(
    x_A: np.ndarray,
    x_B: np.ndarray,
    *,
    mode: str = "match_P",
    dist_target: np.ndarray | None = None,
    edges: np.ndarray | None = None,
    auto_method: str = "intersection",
    bins: int = 10,
    _range: tuple[float, float] | list[float] | None = None,
    P_atol: float = 1e-3,
    P_rtol: float = 0,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Control the distribution of x_A and x_B to be the same.

    Parameters
    ----------
    x_A : array_like
        1D array whose distribution is to be matched.
    x_B : array_like
        1D array whose distribution is to be matched.
    mode : str, optional
        The matching mode. Can be 'match_P' or 'match_N'. Default is 'match_P'.
    dist_target : array_like or None, optional
        1D array representing the target distribution: the bin probabilities in
        'match_P' mode, the per-bin counts in 'match_N' mode.
        If None, the target distribution will be computed based on `auto_method`. Default is None.
    edges : array_like or None, optional
        1D array representing the edges of bins.
        If None, the edges will be computed based on `auto_method`. Default is None.
    auto_method : str, optional
        Method to compute `dist_target` and `edges` if they are None.
        Can be 'intersection', 'x_A', or 'x_B'. Default is 'intersection'.
    bins : int, optional
        Number of bins, only used when both `dist_target` and `edges` are None. Default is 10.
    _range : tuple of float or list of float or None, optional
        Range for computing `dist_target` and `edges`, only used when both `dist_target`
        and `edges` are None.
        If None, the range will be the minimum and maximum of the union of `x_A` and `x_B`
        for 'intersection', or of the sample itself for 'x_A' / 'x_B'. Default is None.
    P_atol : float, optional
        Absolute tolerance for 'match_P' mode, default is 1e-3, only used when mode is 'match_P'.
    P_rtol : float, optional
        Relative tolerance for 'match_P' mode, default is 0, only used when mode is 'match_P'.
    random_state : int or np.random.Generator or None, optional
        Seed forwarded to the per-bin index draws; the global np.random
        stream is never consumed nor seeded. Default is None.

    Returns
    -------
    ndarray
        A_index, the indices of `x_A` after matching.
    ndarray
        B_index, the indices of `x_B` after matching.
    ndarray
        dist_target, the target distribution.
    ndarray
        edges, the edges of the bins.

    Raises
    ------
    ValueError
        If exactly one of `dist_target` and `edges` is None,
        or if `mode` is not 'match_N' or 'match_P'; the errors of
        match_P_1d and match_N_1d (and of an unknown `auto_method`) are
        propagated.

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
        dist_target, edges = _auto_target(x_A, x_B, auto_method, bins, _range)
    elif (dist_target is None) or (edges is None):
        raise ValueError("dist_target and edges must be both None or not None")

    if mode == "match_P":
        A_index = match_P_1d(
            x_A, dist_target, edges, P_atol=P_atol, P_rtol=P_rtol, random_state=random_state
        )
        B_index = match_P_1d(
            x_B, dist_target, edges, P_atol=P_atol, P_rtol=P_rtol, random_state=random_state
        )
    elif mode == "match_N":
        A_index = match_N_1d(x_A, dist_target, edges, random_state=random_state)
        B_index = match_N_1d(x_B, dist_target, edges, random_state=random_state)
    else:
        raise ValueError("mode must be match_N or match_P")

    return A_index, B_index, dist_target, edges


def match_P_1d(
    x_parent: np.ndarray,
    P_target: np.ndarray,
    edges: np.ndarray,
    *,
    P_atol: float = 1e-3,
    P_rtol: float = 0,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Subsample x_parent so that its binned distribution matches a target probability distribution.

    P_target (bin probabilities, normalized internally to sum to 1) is
    matched by searching for the largest total sample count whose per-bin
    cap min(N_parent, count * P_target) still reproduces P_target within the
    given tolerances; the actual index selection is delegated to
    match_N_1d.

    Parameters
    ----------
    x_parent : array_like
        The samples to subsample.
    P_target : array_like
        The target probability of every bin; normalized internally to sum
        to 1.
    edges : array_like
        The bin edges.
    P_atol : float, optional
        The absolute tolerance of the match on the bin probabilities (the
        defaults are those of control_1d). Default is 1e-3.
    P_rtol : float, optional
        The relative tolerance of the match on the bin probabilities. Default
        is 0.
    random_state : int or np.random.Generator or None, optional
        Seed of the per-bin index draws; the global np.random stream is
        never consumed nor seeded. Default is None.

    Returns
    -------
    ndarray
        The indices of the selected samples.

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
        raise ValueError("x_parent have no data in non-zero bins of P_target")

    # N_max = N_parent / P_target
    # N_max[P_target == 0] = x_parent.size

    # from large to small
    # for this_N_max in np.sort(N_max)[::-1]:
    for this_N_max in np.arange(x_parent.size, 0, -1):
        N_can_have = np.min((N_parent, this_N_max * P_target), axis=0).astype(int)
        P_can_have = N_can_have / N_can_have.sum()
        if np.allclose(P_can_have, P_target, atol=P_atol, rtol=P_rtol):
            N_dist_match = N_can_have
            break
    else:
        raise ValueError("No match found, try to increase P_atol or P_rtol")

    return match_N_1d(x_parent, N_dist_match, edges, random_state=random_state)


def match_N_1d(
    x_parent: np.ndarray,
    N_target: np.ndarray,
    edges: np.ndarray,
    *,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Randomly subsample x_parent to given per-bin counts.

    Within each bin (the last bin includes its right edge), exactly
    N_target[i - 1] samples are drawn without replacement from a
    np.random.Generator seeded by random_state; the per-bin selections are
    combined into one index array. Samples outside the edges are ignored.
    The global np.random stream is never consumed nor seeded.

    Parameters
    ----------
    x_parent : array_like
        The samples to subsample.
    N_target : array_like
        The number of samples to draw from every bin.
    edges : array_like
        The bin edges.
    random_state : int or np.random.Generator or None, optional
        Seed of the per-bin draws. Default is None.

    Returns
    -------
    ndarray
        The indices of the selected samples, bin by bin.

    Raises
    ------
    ValueError
        If N_target does not contain only integers, or if a bin holds fewer
        samples than N_target requires.
    """

    x_parent = np.asarray(x_parent)
    N_target = np.asarray(N_target)

    if N_target.dtype.kind != "i":
        raise ValueError("N_target should contain only integers")

    edges = np.asarray(edges)
    rng = np.random.default_rng(random_state)

    _, _, bin_index = binned_statistic(x_parent, x_parent, statistic="count", bins=edges)
    # print(bin_index)
    index = np.arange(x_parent.size)
    index_selected = []
    for i in range(1, edges.size):
        in_this_bin = bin_index == i  # pylint: disable=superfluous-parens

        if N_target[i - 1] > in_this_bin.sum():
            right_bracket = "]" if i == edges.size - 1 else ")"
            raise ValueError(
                f"x_parent have less data ({in_this_bin.sum()}) in the bin "
                f"[{edges[i - 1]}, {edges[i]}{right_bracket} than N_target "
                f"requires ({N_target[i - 1]})"
            )

        if in_this_bin.any():
            # print(index[in_this_bin], N_target[i - 1], i)
            index_selected += list(
                rng.choice(index[in_this_bin], size=N_target[i - 1], replace=False)
            )

    # print(index_selected)
    return np.array(index_selected)


def _nd_bin_indices(x_parent: np.ndarray, edges: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compute the per-sample bin indices of x_parent in the product grid of edges.

    Parameters
    ----------
    x_parent : ndarray
        The samples, shape (n_samples, n_dim).
    edges : list of ndarray
        One increasing 1-D edge array per dimension.

    Returns
    -------
    ndarray
        index: has the shape of x_parent and holds, per sample, the 0-based
        bin in every dimension (the last bin of a dimension includes its
        right edge, as in match_N_1d).
    ndarray
        inside: marks the samples that fall into the grid (NaN and
        out-of-range samples are outside).
    """
    index = np.empty(x_parent.shape, dtype=int)
    inside = np.ones(x_parent.shape[0], dtype=bool)
    for d, edges_d in enumerate(edges):
        col = x_parent[:, d]
        i_d = np.searchsorted(edges_d, col, side="right") - 1
        i_d = np.where(col == edges_d[-1], len(edges_d) - 2, i_d)
        inside &= (i_d >= 0) & (i_d < len(edges_d) - 1)
        index[:, d] = i_d
    return index, inside


def match_N_nd(
    x_parent: np.ndarray,
    N_target: np.ndarray,
    edges: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    random_state: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Randomly subsample an N-dimensional sample to given per-cell counts.

    x_parent, of shape (n_samples, n_dim), is binned in the product grid of
    `edges` (one increasing 1-D edge array per dimension, with
    `len(edges[d]) == N_target.shape[d] + 1`; the last bin of each dimension
    includes its right edge). In every cell exactly `N_target[i_0, ..., i_{n_dim-1}]`
    samples are drawn without replacement from a np.random.Generator seeded
    by random_state. Samples outside the grid are ignored. The global
    np.random stream is never consumed nor seeded.

    Parameters
    ----------
    x_parent : array_like
        The samples, shape (n_samples, n_dim).
    N_target : array_like
        The per-cell counts, an integer array of shape (n_bins_0, ..., n_bins_{n_dim-1}).
    edges : sequence of array_like
        One 1-D array of bin edges per dimension.
    random_state : int or np.random.Generator or None, optional
        Seed of the per-cell draws. Default is None.

    Returns
    -------
    ndarray
        The indices of the selected samples, cell by cell in C order.

    Raises
    ------
    ValueError
        If N_target is not an integer array of the grid's shape, if
        x_parent is not 2D, if the edges do not fit N_target, or if a cell
        holds fewer samples than N_target requires.
    """

    x_parent = np.asarray(x_parent)
    N_target = np.asarray(N_target)
    edges = [np.asarray(e) for e in edges]

    if N_target.dtype.kind not in "iu":
        raise ValueError("N_target should contain only integers")
    if x_parent.ndim != 2:
        raise ValueError("x_parent should be a 2D array of shape (n_samples, n_dim)")

    n_dim = x_parent.shape[1]
    if N_target.ndim != n_dim or len(edges) != n_dim:
        raise ValueError(
            f"N_target ({N_target.ndim}D) and edges ({len(edges)} arrays) do not match "
            f"the {n_dim} dimensions of x_parent"
        )
    for d, edges_d in enumerate(edges):
        if edges_d.ndim != 1 or edges_d.size != N_target.shape[d] + 1:
            raise ValueError(
                f"edges[{d}] should be a 1D array with N_target.shape[{d}] + 1 = "
                f"{N_target.shape[d] + 1} entries, got shape {edges_d.shape}"
            )
        if np.any(np.diff(edges_d) <= 0):
            raise ValueError(f"edges[{d}] should be increasing")

    index, inside = _nd_bin_indices(x_parent, edges)

    rng = np.random.default_rng(random_state)
    sample_index = np.arange(x_parent.shape[0])
    index_selected = []
    for cell in np.ndindex(N_target.shape):
        n_cell = N_target[cell]
        if n_cell == 0:
            continue
        in_this_cell = inside & np.all(index == np.array(cell), axis=1)
        if n_cell > in_this_cell.sum():
            raise ValueError(
                f"x_parent have less data ({in_this_cell.sum()}) in the cell {cell} "
                f"than N_target requires ({n_cell})"
            )
        index_selected += list(rng.choice(sample_index[in_this_cell], size=n_cell, replace=False))

    return np.array(index_selected, dtype=int)
