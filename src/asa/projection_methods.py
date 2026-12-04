"""Supervised projections based on linear discriminant analysis (LDA)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import linalg
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def get_LDA_projection(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_components: int = 1,
    use_transform: bool = True,
    return_more: bool = False,
    LDA_kwargs: dict[str, Any] | None = None,
) -> np.ndarray | tuple[np.ndarray, LinearDiscriminantAnalysis]:
    """Project data onto the leading LDA components.

    Parameters
    ----------
    x : array_like
        The data to project, shape (N, n_features).
    y : array_like
        The labels to use for training the LDA, shape (N,).
    n_components : int, optional
        The number of components to project onto. Default is 1.
    use_transform : bool, optional
        If True, project with lda.transform (the first n_components
        components); otherwise project with the full lda.scalings_ matrix
        (every direction the LDA found). Default is True.
    return_more : bool, optional
        Whether to also return the fitted LDA object. Default is False.
    LDA_kwargs : dict or None, optional
        Extra keyword arguments for
        sklearn.discriminant_analysis.LinearDiscriminantAnalysis. Default is
        None.

    Returns
    -------
    ndarray or tuple
        x_projected, the projection of the data onto the first n_components
        LDA components (shape (N, n_components)); onto every column of
        lda.scalings_ when use_transform is False. With return_more, the
        tuple (x_projected, lda) with the fitted LinearDiscriminantAnalysis.
    """
    if LDA_kwargs is None:
        LDA_kwargs = {}

    lda = LinearDiscriminantAnalysis(n_components=n_components, **LDA_kwargs)
    lda.fit(x, y)
    if use_transform:
        x_projected = lda.transform(x)
    else:
        x_projected = x @ lda.scalings_

    # sourcery skip: assign-if-exp
    if return_more:
        return x_projected, lda
    return x_projected


def lda_loop(X: np.ndarray, y: np.ndarray, *, n_loop: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Extract n_loop orthonormal LDA discriminant directions from X.

    Each round fits a 1-component LDA on the data projected onto the null
    space of the directions found so far, making the extracted directions
    orthogonal in the original feature space.

    Parameters
    ----------
    X : ndarray
        The data to fit the LDAs on, shape (N, n_features).
    y : array_like
        The class labels, shape (N,).
    n_loop : int, optional
        The number of directions to extract. Default is 2.

    Returns
    -------
    ndarray
        basics_proj, shape (n_features, n_loop): the directions expressed in
        the original coordinates.
    ndarray
        basics_null, shape (n_features, n_features - n_loop): the
        orthonormal basis of the remaining null space.
    """
    basics_proj = np.zeros((X.shape[1], n_loop))
    X_proj = X.copy()
    basics_null = np.eye(X.shape[1])
    for i in range(n_loop):
        lda = LinearDiscriminantAnalysis(n_components=1, solver="eigen")
        lda.fit(X_proj, y)
        lda_vec = lda.scalings_[:, 0:1]  # type: ignore
        lda_vec = lda_vec / np.linalg.norm(lda_vec)  # type: ignore
        basics_proj[:, i] = (basics_null @ lda_vec)[:, 0]
        # print(lda_null.shape, linalg.null_space(lda.scalings_[:, 0:1].T).shape)
        basics_null = basics_null @ linalg.null_space(lda_vec.T)
        X_proj = X @ basics_null
    return basics_proj, basics_null
