"""Dependency measures: random-forest feature importance, classical correlation coefficients and Kraskov mutual information."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

try:
    from sklearnex.ensemble import (
        RandomForestClassifier as RandomForestClassifier_ex,
        RandomForestRegressor as RandomForestRegressor_ex,
    )
    EX_AVAILABLE = True
except ImportError:
    EX_AVAILABLE = False

from math import log
from typing import Any

from scipy.optimize import differential_evolution
import scipy.spatial as ss
from scipy.special import digamma
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

from asa.utils import all_asarray, remove_bad

USE_EX = True


def _sklearn_random_state(random_state: int | np.random.Generator | None) -> int | None:
    """Map random_state to a form every sklearn entry point accepts.

    np.random.Generator is accepted by estimator parameters but rejected by
    train_test_split's check_random_state (sklearn 1.6.1), so a Generator
    is folded into a 32-bit int seed derived from its stream — a
    deterministic function of the generator's state.
    """
    if isinstance(random_state, np.random.Generator):
        return int.from_bytes(random_state.bytes(4), 'little')
    return random_state


# TODO: plot method use RF importance and correlation coefficient

def get_RF_importance(x: np.ndarray,
                      y: np.ndarray,
                      problem_type: str,
                      importance_type: str = 'gini',
                      test_size: float = 0.2,
                      return_more: bool = False,
                      add_random: bool = False,
                      n_random: int = 1,
                      RF_kwargs: dict[str, Any] | None = None,
                      random_state: int | np.random.Generator | None = None
                      ) -> (tuple[np.ndarray, float]
                            | tuple[np.ndarray, float, float, Any,
                                    np.ndarray, np.ndarray, np.ndarray,
                                    np.ndarray, Any]):
    """Get the importance of each feature in a dataset using a random forest.

    The data is split into train/test sets; the sklearnex random forests are
    used when available (and USE_EX is True), otherwise the plain sklearn
    ones.

    Args:
        x (np.ndarray): The data to use for training the random forest.
        y (np.ndarray): The labels to use for training the random forest.
        problem_type (str): The type of problem to solve. Either 'classification'
            or 'regression'.
        importance_type (str): The type of importance to calculate. Either
            'gini' or 'permutation'.
        test_size (float): Fraction of the data kept as the test set.
        return_more (bool): If True, also return the fitted random forest
            and the train/test splits. Defaults to False.
        add_random (bool): If True, append n_random permuted copies of y as
            extra columns of x, serving as random-feature control columns.
            Defaults to False.
        n_random (int): Number of permuted y columns to append when
            add_random is True. Defaults to 1.
        RF_kwargs (dict): Extra keyword arguments for the random forest
            estimator.
        random_state (None, int or np.random.Generator): Seed for every
            random draw of the call — the add_random permutations, the
            train/test split, the forest itself (injected into RF_kwargs
            when not given) and the permutation importances. None draws
            from fresh entropy like before; the global np.random stream is
            never consumed nor seeded.

    Returns:
        tuple: (feature_importance, score_test) by default, or
            (feature_importance, score_test, score_train, rf, X_train,
            X_test, y_train, y_test, perm_res) when return_more is True.

        feature_importance is an ndarray of shape (n_features,) for both
        importance types: rf.feature_importances_ for 'gini', and
        importances_mean for 'permutation' (computed on the test set with
        10 repeats). perm_res (the trailing return_more element) is the
        full Bunch produced by permutation_importance (importances_mean,
        importances_std, importances) for 'permutation', and None for
        'gini', which has no such counterpart. When add_random is True,
        the importance arrays include the trailing random control columns.
    """

    if RF_kwargs is None:
        RF_kwargs = {}

    rng = np.random.default_rng(random_state)

    if add_random:
        x_rand = np.zeros((x.shape[0], n_random))
        for i in range(n_random):
            x_rand[:, i] = rng.permutation(y)
        x = np.hstack([x, x_rand])

    sklearn_random_state = _sklearn_random_state(random_state)
    if sklearn_random_state is not None and 'random_state' not in RF_kwargs:
        RF_kwargs = {**RF_kwargs, 'random_state': sklearn_random_state}

    X_train, X_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=sklearn_random_state)

    if problem_type == 'classification':
        if EX_AVAILABLE and USE_EX:
            rf = RandomForestClassifier_ex(**RF_kwargs)
        else:
            rf = RandomForestClassifier(**RF_kwargs)
    elif problem_type == 'regression':
        if EX_AVAILABLE and USE_EX:
            rf = RandomForestRegressor_ex(**RF_kwargs)
        else:
            rf = RandomForestRegressor(**RF_kwargs)
    else:
        raise ValueError('problem_type must be either classification or '
                         'regression.')

    rf.fit(X_train, y_train)

    if importance_type == 'gini':
        feature_importance = rf.feature_importances_
        perm_res = None
    elif importance_type == 'permutation':
        perm_res = permutation_importance(rf,
                                          X_test,
                                          y_test,
                                          n_repeats=10,
                                          random_state=sklearn_random_state)
        feature_importance = perm_res.importances_mean
    else:
        raise ValueError('importance_type must be either gini or permutation.')

    score_train = rf.score(X_train, y_train)
    score_test = rf.score(X_test, y_test)

    if return_more:
        return feature_importance, score_test, score_train, rf, X_train, X_test, y_train, y_test, perm_res
    return feature_importance, score_test


# x and y are Any, not ndarray: all_asarray/remove_bad rebind them from
# list[np.ndarray | None], whose item type is not assignable to ndarray.
def get_correlation_coefficients(x: Any, y: Any) -> dict[str, Any]:
    # TODO: kwargs
    """Spearman, Pearson and Kendall correlation coefficients of x and y.

    Non-finite samples are removed first. Returns a dict keyed by
    'spearmanr', 'pearsonr' and 'kendalltau' with the corresponding scipy
    result objects.
    """
    x, y = all_asarray([x, y])
    x, y = remove_bad([x, y]) # pylint: disable=unbalanced-tuple-unpacking
    return {
        'spearmanr': spearmanr(x, y),
        'pearsonr': pearsonr(x, y),
        'kendalltau': kendalltau(x, y)
    }


# x and y are Any, not ndarray: remove_bad rebinds them from
# list[np.ndarray | None], whose item type is not assignable to ndarray.
def get_MI(x: Any,
           y: Any,
           k: int = 5,
           is_qt: bool = False,
           x_qt_kwargs: dict[str, Any] | None = None,
           y_qt_kwargs: dict[str, Any] | None = None,
           robust: bool = False,
           x_scaler_bounds: list[tuple[float, float]] | None = None,
           y_scaler_bounds: list[tuple[float, float]] | None = None,
           da_kwargs: dict[str, Any] | None = None
           ) -> float | tuple[np.ndarray, np.ndarray, float]:
    """Estimate the mutual information between x and y with the KSG estimator.

    Non-finite samples are removed first and 1D inputs are reshaped to
    (N, 1). When is_qt is True, x and y are separately passed through
    QuantileTransformers (x_qt_kwargs / y_qt_kwargs configure them).

    When robust is True, per-feature scalers of x and y are optimized with
    differential evolution to maximize the MI (bounds default to (0.5, 2)
    per feature; x_scaler_bounds / y_scaler_bounds and da_kwargs configure
    the optimization), and (x_scaler, y_scaler, MI) is returned. Otherwise
    the plain MI value is returned.
    """
    # remove bad
    x, y = remove_bad([x, y]) # pylint: disable=unbalanced-tuple-unpacking

    # at least 2D
    if len(x.shape) == 1:
        x = x.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)

    # TODO: other preprocessing
    # seems qt is not good
    if is_qt:
        if x_qt_kwargs is None:
            x_qt_kwargs = {}
        if y_qt_kwargs is None:
            y_qt_kwargs = {}
        x_qt = QuantileTransformer(**x_qt_kwargs)
        y_qt = QuantileTransformer(**y_qt_kwargs)
        _x = x_qt.fit_transform(x)
        _y = y_qt.fit_transform(y)
    else:
        _x = x
        _y = y

    # here we use DE to optimize the scaler, we choose the max MI
    if robust:
        n_x = x.shape[1]
        n_y = y.shape[1]

        def target(scaler: np.ndarray) -> float:
            """Negative MI of the scaled inputs; the objective minimized by differential evolution."""
            x_scaler = scaler[:n_x]
            y_scaler = scaler[n_x:]
            return -kraskov_mi(x_scaler * _x, y_scaler * _y, k=k)

        if x_scaler_bounds is None:
            x_scaler_bounds = [(0.5, 2)] * n_x
        if y_scaler_bounds is None:
            y_scaler_bounds = [(0.5, 2)] * n_y

        bounds = x_scaler_bounds + y_scaler_bounds

        if da_kwargs is None:
            da_kwargs = {}

        res = differential_evolution(target, bounds, **da_kwargs)

        x_scaler = res.x[:n_x]
        y_scaler = res.x[n_x:]

        return x_scaler, y_scaler, kraskov_mi(x_scaler * _x,
                                              y_scaler * _y,
                                              k=k)

    return kraskov_mi(_x, _y, k=k)


def kraskov_mi(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    '''
        Estimate the mutual information I(X;Y) of X and Y from samples {x_i, y_i}_{i=1}^N
        Using KSG mutual information estimator

        Input: x: 2D list of size N*d_x
        y: 2D list of size N*d_y
        k: k-nearest neighbor parameter

        Output: one number of I(X;Y)
    '''

    assert len(x) == len(y), "Lists should have same length"
    assert k <= len(x) - 1, "Set k smaller than num. samples - 1"
    N = len(x)
    dx = len(x[0])
    dy = len(y[0])
    data = np.concatenate((x, y), axis=1)

    tree_xy = ss.cKDTree(data)
    tree_x = ss.cKDTree(x)
    tree_y = ss.cKDTree(y)

    knn_dis = [
        tree_xy.query(point, k + 1, p=float('inf'))[0][k] for point in data
    ]
    ans_xy = -digamma(k) + digamma(N) + (dx + dy) * log(
        2)  #2*log(N-1) - digamma(N) #+ vd(dx) + vd(dy) - vd(dx+dy)
    ans_x = digamma(N) + dx * log(2)
    ans_y = digamma(N) + dy * log(2)
    for i in range(N):
        ans_xy += (dx + dy) * log(knn_dis[i]) / N
        ans_x += -digamma(
            len(
                tree_x.query_ball_point(
                    x[i], knn_dis[i] - 1e-15, p=float('inf')))) / N + dx * log(
                        knn_dis[i]) / N
        ans_y += -digamma(
            len(
                tree_y.query_ball_point(
                    y[i], knn_dis[i] - 1e-15, p=float('inf')))) / N + dy * log(
                        knn_dis[i]) / N

    return ans_x + ans_y - ans_xy
