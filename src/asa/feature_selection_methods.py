"""Feature selection by exhaustive combination search with OLS or cross-validated random forests."""

from __future__ import annotations

from collections.abc import Iterable
import itertools
from typing import Any

from astropy.stats import sigma_clip
import numpy as np

from asa.linear_model.regression import get_OLS_nd
from asa.sklearn_tools.auto_tune import get_RF_CVS
from asa.utils import get_rank, remove_bad


def _prepare_combinations(
    X: Any, y: Any, n_components: int, allow_small_n: bool
) -> tuple[np.ndarray, Iterable[tuple[int, ...]]]:
    """Remove bad samples, check n_components against the number of features
    and enumerate the candidate feature-index combinations (every size from 1
    to n_components when allow_small_n is True, else exactly n_components)."""
    X, y = remove_bad([X, y])
    if n_components > X.shape[1]:
        raise ValueError("n_components must be less than or equal to the number of features.")
    combinations: Iterable[tuple[int, ...]]
    if allow_small_n:
        combinations = itertools.chain(
            *[
                itertools.combinations(range(X.shape[1]), n_components - i)
                for i in range(n_components)
            ]
        )
    else:
        combinations = itertools.combinations(range(X.shape[1]), n_components)
    return X, combinations


def _rank_results(
    results: dict[tuple[int, ...], Any], res_metric: np.ndarray, rank_scaler: int
) -> tuple[tuple[int, ...], Any, np.ndarray]:
    """Rank the candidate combinations by res_metric (smaller is better once
    multiplied by rank_scaler) and return (best_combination, best_results,
    rank)."""
    rank = get_rank(rank_scaler * res_metric)
    best_combination = list(results.keys())[np.argmin(rank)]
    return best_combination, results[best_combination], rank


# X and y are Any, not ndarray: remove_bad rebinds them from
# list[np.ndarray | None], whose item type is not assignable to ndarray.
def search_combination_OLS(
    X: Any,
    y: Any,
    *,
    n_components: int = 2,
    allow_small_n: bool = False,
    return_more: bool = False,
    metric: str = "mse_resid",
    is_sigma_clip: bool = False,
    sigma: float = 3.0,
) -> tuple:
    """Search for the best combination of features using OLS.

    Every candidate combination of feature columns of X is fitted with
    get_OLS_nd and ranked by the chosen metric.

    Parameters
    ----------
    X : array_like
        The features to use for training, shape (N, n_features).
    y : array_like
        The labels to use for training, shape (N,).
    n_components : int, optional
        The number of features to use. Default is 2.
    allow_small_n : bool, optional
        Whether to allow the number of features to be less than n_components
        (combinations of every size from 1 to n_components are then
        searched). Default is False.
    return_more : bool, optional
        Whether to return all the results. Default is False.
    metric : str, optional
        The metric to use for selecting the best combination: 'mse_resid',
        'r2' or 'bic'. Default is 'mse_resid'.
    is_sigma_clip : bool, optional
        Whether to use sigma clipping of the residuals of a first fit to
        remove outliers before refitting. Default is False.
    sigma : float, optional
        The sigma value to use for sigma clipping. Default is 3.0.

    Returns
    -------
    tuple
        (best_combination, best_results) by default: best_combination is
        the tuple of feature indices of the best combination and
        best_results its OLS fit, i.e. the (results, func) tuple returned by
        get_OLS_nd. With return_more, (best_combination, best_results,
        results, rank, res_metric), adding the dict of every combination's
        results, the rank array and the metric values of all combinations.

    Raises
    ------
    ValueError
        If n_components exceeds the number of features, or metric is
        unknown.
    """

    def get_metric(results: Any, *, metric: str = "mse_resid") -> Any:
        """Extract the comparison metric from an OLS result object."""
        if metric == "mse_resid":
            return results.mse_resid
        if metric == "r2":
            return results.rsquared
        if metric == "bic":
            return results.bic
        return None

    if metric in ["mse_resid", "bic"]:
        rank_scaler = 1
    elif metric == "r2":
        rank_scaler = -1
    else:
        raise ValueError("Unknown metric")

    X, all_combinations = _prepare_combinations(X, y, n_components, allow_small_n)

    results = {}
    for combination in all_combinations:
        if is_sigma_clip:
            _, _func = get_OLS_nd(X[:, combination], y)
            _diff = _func(X[:, combination]) - y
            bad = sigma_clip(_diff, sigma=sigma).mask
            results[combination] = get_OLS_nd(X[~bad][:, combination], y[~bad])
        else:
            results[combination] = get_OLS_nd(X[:, combination], y)

    res_metric = np.array([get_metric(results[c][0], metric=metric) for c in results])
    best_combination, best_results, rank = _rank_results(results, res_metric, rank_scaler)

    if return_more:
        return best_combination, best_results, results, rank, res_metric
    return best_combination, best_results


def _search_combination_RF(
    X: Any,
    y: Any,
    problem_type: str,
    cvs_kwargs: dict[str, Any],
    *,
    n_components: int,
    allow_small_n: bool,
    drop_estimator: bool,
) -> dict[tuple[int, ...], CVBest]:
    """Score every candidate combination with get_RF_CVS (problem_type and
    cvs_kwargs select the search) and wrap each result in CVBest."""
    X, all_combinations = _prepare_combinations(X, y, n_components, allow_small_n)
    results = {}
    for combination in all_combinations:
        results[combination] = CVBest(
            get_RF_CVS(X[:, combination], y, problem_type, **cvs_kwargs),
            drop_estimator=drop_estimator,
        )
    return results


def search_combination_RF_cls(
    X: Any,
    y: Any,
    *,
    n_components: int = 2,
    allow_small_n: bool = False,
    return_more: bool = False,
    metric: str = "balanced_accuracy",
    CVS_method: str = "grid",
    param_grid: Any = "basic",
    param_distributions: Any = None,
    drop_estimator: bool = False,
    CVS_kwargs: dict[str, Any] | None = None,
) -> tuple:
    """Search for the best combination of features using a classification random forest.

    Each candidate combination is scored by a cross-validated random forest
    search (get_RF_CVS with problem_type 'classification'); the result of
    each combination is kept as a CVBest wrapper.

    Parameters
    ----------
    X : array_like
        The features to use for training, shape (N, n_features).
    y : array_like
        The labels to use for training, shape (N,).
    n_components : int, optional
        The number of features to use. Default is 2.
    allow_small_n : bool, optional
        Whether to allow the number of features to be less than n_components
        (combinations of every size from 1 to n_components are then
        searched). Default is False.
    return_more : bool, optional
        Whether to return all the results. Default is False.
    metric : str, optional
        The metric to use for selecting the best combination:
        'balanced_accuracy' or 'accuracy' (passed to the search as its
        'scoring'). Default is 'balanced_accuracy'.
    CVS_method : str, optional
        Hyperparameter-search method ('grid' or 'random') forwarded to
        get_RF_CVS. Default is 'grid'.
    param_grid : dict or list of dict or str or None, optional
        Parameter grid for the grid search; 'basic' selects a predefined
        grid. Forwarded to get_RF_CVS. Default is 'basic'.
    param_distributions : dict or None, optional
        Parameter distributions for the random search. Forwarded to
        get_RF_CVS. Default is None.
    drop_estimator : bool, optional
        Whether to drop the fitted best estimator from the CVBest results.
        Default is False.
    CVS_kwargs : dict or None, optional
        Extra keyword arguments (e.g. cv) forwarded to the search in
        get_RF_CVS; the 'scoring' entry is set from metric. Default is None.

    Returns
    -------
    tuple
        (best_combination, best_results) by default: best_combination is
        the tuple of feature indices of the best combination and
        best_results its CVBest wrapper. With return_more, (best_combination,
        best_results, results, rank, res_metric), adding the dict of every
        combination's CVBest results, the rank array and the CV score
        (best_score_, the chosen metric) of all combinations.

    Raises
    ------
    ValueError
        If n_components exceeds the number of features, metric is unknown,
        or the search parameters are invalid (see get_RF_CVS).
    """

    if CVS_kwargs is None:
        CVS_kwargs = {}

    if metric in ["balanced_accuracy", "accuracy"]:
        CVS_kwargs["scoring"] = metric
        rank_scaler = -1
    else:
        raise ValueError("Unknown metric")

    results = _search_combination_RF(
        X,
        y,
        "classification",
        {
            "CVS_method": CVS_method,
            "param_grid": param_grid,
            "param_distributions": param_distributions,
            "CVS_kwargs": CVS_kwargs,
        },
        n_components=n_components,
        allow_small_n=allow_small_n,
        drop_estimator=drop_estimator,
    )

    res_metric = np.array([-rank_scaler * results[c].best_score_ for c in results])
    best_combination, best_results, rank = _rank_results(results, res_metric, rank_scaler)

    if return_more:
        return best_combination, best_results, results, rank, res_metric
    return best_combination, best_results


def search_combination_RF_reg(
    X: Any,
    y: Any,
    *,
    n_components: int = 2,
    allow_small_n: bool = False,
    return_more: bool = False,
    metric: str = "mse_resid",
    CVS_method: str = "grid",
    param_grid: Any = "basic",
    param_distributions: Any = None,
    drop_estimator: bool = False,
    CVS_kwargs: dict[str, Any] | None = None,
) -> tuple:
    """Search for the best combination of features using a regression random forest.

    Each candidate combination is scored by a cross-validated random forest
    search (get_RF_CVS with problem_type 'regression'); the result of each
    combination is kept as a CVBest wrapper.

    Parameters
    ----------
    X : array_like
        The features to use for training, shape (N, n_features).
    y : array_like
        The labels to use for training, shape (N,).
    n_components : int, optional
        The number of features to use. Default is 2.
    allow_small_n : bool, optional
        Whether to allow the number of features to be less than n_components
        (combinations of every size from 1 to n_components are then
        searched). Default is False.
    return_more : bool, optional
        Whether to return all the results. Default is False.
    metric : str, optional
        The metric to use for selecting the best combination: 'mse_resid'
        (scored as neg_mean_squared_error) or 'r2'. Default is 'mse_resid'.
    CVS_method : str, optional
        Hyperparameter-search method ('grid' or 'random') forwarded to
        get_RF_CVS. Default is 'grid'.
    param_grid : dict or list of dict or str or None, optional
        Parameter grid for the grid search; 'basic' selects a predefined
        grid. Forwarded to get_RF_CVS. Default is 'basic'.
    param_distributions : dict or None, optional
        Parameter distributions for the random search. Forwarded to
        get_RF_CVS. Default is None.
    drop_estimator : bool, optional
        Whether to drop the fitted best estimator from the CVBest results.
        Default is False.
    CVS_kwargs : dict or None, optional
        Extra keyword arguments (e.g. cv) forwarded to the search in
        get_RF_CVS; the 'scoring' entry is set from metric. Default is None.

    Returns
    -------
    tuple
        (best_combination, best_results) by default: best_combination is
        the tuple of feature indices of the best combination and
        best_results its CVBest wrapper. With return_more, (best_combination,
        best_results, results, rank, res_metric), adding the dict of every
        combination's CVBest results, the rank array and the metric value of
        all combinations (the CV best_score_ for 'r2', minus best_score_,
        i.e. the mean squared error, for 'mse_resid').

    Raises
    ------
    ValueError
        If n_components exceeds the number of features, metric is unknown,
        or the search parameters are invalid (see get_RF_CVS).
    """

    if CVS_kwargs is None:
        CVS_kwargs = {}

    if metric == "mse_resid":
        CVS_kwargs["scoring"] = "neg_mean_squared_error"
        rank_scaler = 1
    elif metric == "r2":
        CVS_kwargs["scoring"] = "r2"
        rank_scaler = -1
    else:
        raise ValueError("Unknown metric")

    results = _search_combination_RF(
        X,
        y,
        "regression",
        {
            "CVS_method": CVS_method,
            "param_grid": param_grid,
            "param_distributions": param_distributions,
            "CVS_kwargs": CVS_kwargs,
        },
        n_components=n_components,
        allow_small_n=allow_small_n,
        drop_estimator=drop_estimator,
    )

    res_metric = np.array([-rank_scaler * results[c].best_score_ for c in results])
    best_combination, best_results, rank = _rank_results(results, res_metric, rank_scaler)

    if return_more:
        return best_combination, best_results, results, rank, res_metric
    return best_combination, best_results


# best estimator is the estimator trained on the whole dataset
# best score is the CV score
# TODO: deal with when best score is not available
class CVBest:
    """Slim wrapper around a fitted cross-validation search.

    Keeps only the best CV score (best_score_) and, unless drop_estimator
    was set, the best estimator refit on the whole dataset
    (best_estimator_).

    Attributes
    ----------
    best_score_ : float
        Best cross-validation score of the fitted search.
    best_estimator_ : Any or None
        Best estimator of the search, refit on the whole dataset; None when
        drop_estimator is True.
    """

    def __init__(self, cvs: Any, *, drop_estimator: bool = False) -> None:
        """Store the best score of the fitted search and its best estimator (unless dropped).

        Parameters
        ----------
        cvs : Any
            Fitted search object exposing best_score_ and best_estimator_
            (e.g. a sklearn GridSearchCV or RandomizedSearchCV).
        drop_estimator : bool, optional
            If True, do not keep the best estimator (best_estimator_ is
            None). Default is False.
        """
        self.best_score_: float = cvs.best_score_
        self.best_estimator_: Any = None if drop_estimator else cvs.best_estimator_

    def __repr__(self) -> str:
        """Return a string with the stored best score and best estimator."""
        return f"CVBest(\n    best_score={self.best_score_}, \n    best_estimator={self.best_estimator_}\n)"
