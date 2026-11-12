"""Feature selection by exhaustive combination search with OLS or cross-validated random forests."""

from __future__ import annotations

from collections.abc import Iterable
import itertools
from typing import Any

from astropy.stats import sigma_clip
import numpy as np

from asa.linear_model.linear_model import get_OLS_nd
from asa.sklearn_tools.auto_tune import get_RF_CVS
from asa.utils import get_rank, remove_bad


# X and y are Any, not ndarray: remove_bad rebinds them from
# list[np.ndarray | None], whose item type is not assignable to ndarray.
def search_combination_OLS(X: Any,
                           y: Any,
                           n_components: int = 2,
                           allowe_small_n: bool = False,
                           return_more: bool = False,
                           metric: str = 'mse_resid',
                           is_sigma_clip: bool = False,
                           sigma: float = 3.0) -> tuple:
    """Search for the best combination of features using OLS.

    Args:
        X (np.ndarray): The features to use for training.
        y (np.ndarray): The labels to use for training.
        n_components (int, optional): The number of features to use.
            Defaults to 2.
        allowe_small_n (bool, optional): Whether to allow the number of
            features to be less than n_components. Defaults to False.
        return_more (bool, optional): Whether to return all the results. Defaults
            to False.
        metric (str, optional): The metric to use for selecting the best
            combination: 'mse_resid', 'r2' or 'bic'. Defaults to
            'mse_resid'.
        is_sigma_clip (bool, optional): Whether to use sigma clipping to
            remove outliers. Defaults to False.
        sigma (float, optional): The sigma value to use for sigma clipping.
            Defaults to 3.0.

    Returns:
        tuple: (best_combination, best_results), where best_results is the
            OLS result (as returned by get_OLS_nd) of the best combination;
            with return_more, also the dict of every combination's results,
            the rank array and the metric values of all combinations.
    """

    def get_metric(results: Any, metric: str = 'mse_resid') -> Any:
        '''Extract the comparison metric from an OLS result object.'''
        if metric == 'mse_resid':
            return results.mse_resid
        if metric == 'r2':
            return results.rsquared
        if metric == 'bic':
            return results.bic
        return None

    if metric in ['mse_resid', 'bic']:
        rank_scaler = 1
    elif metric == 'r2':
        rank_scaler = -1

    X, y = remove_bad([X, y])

    if n_components > X.shape[1]:
        raise ValueError('n_components must be less than or equal to the '
                         'number of features.')

    results = {}

    all_combinations: Iterable[tuple[int, ...]]
    if allowe_small_n:
        all_combinations = itertools.chain(*[
            itertools.combinations(range(X.shape[1]), n_components - i)
            for i in range(n_components)
        ])
    else:
        all_combinations = itertools.combinations(range(X.shape[1]),
                                                  n_components)

    for combination in all_combinations:
        if is_sigma_clip:
            _, _func = get_OLS_nd(X[:, combination], y)
            _diff = _func(X[:, combination]) - y
            bad = sigma_clip(_diff, sigma=sigma).mask
            results[combination] = get_OLS_nd(X[~bad][:, combination], y[~bad])
        else:
            results[combination] = get_OLS_nd(X[:, combination], y)

    res_metric = np.array([
        get_metric(results[combination][0], metric=metric)
        for combination in results
    ])
    rank = get_rank(rank_scaler * res_metric)
    best_combination = list(results.keys())[np.argmin(rank)]
    best_results = results[best_combination]

    if return_more:
        return best_combination, best_results, results, rank, res_metric
    return best_combination, best_results


# TODO: docstring
def search_combination_RF_cls(X: Any,
                              y: Any,
                              n_components: int = 2,
                              allowe_small_n: bool = False,
                              return_more: bool = False,
                              metric: str = 'balanced_accuracy',
                              CVS_method: str = 'grid',
                              param_grid: Any = 'basic',
                              param_distributions: Any = None,
                              drop_estimator: bool = False,
                              CVS_kwargs: dict[str, Any] | None = None) -> tuple:
    """Search for the best combination of features using a classification random forest.

    Each candidate combination is scored by a cross-validated random forest
    search (get_RF_CVS with problem_type 'classification'); the result of
    each combination is kept as a CVBest wrapper.

    Args:
        X (np.ndarray): The features to use for training.
        y (np.ndarray): The labels to use for training.
        n_components (int, optional): The number of features to use.
            Defaults to 2.
        allowe_small_n (bool, optional): Whether to allow the number of
            features to be less than n_components. Defaults to False.
        return_more (bool, optional): Whether to return all the results. Defaults
            to False.
        metric (str, optional): The metric to use for selecting the best
            combination: 'balanced_accuracy' or 'accuracy'. Defaults to
            'balanced_accuracy'.
        CVS_method (str): Hyperparameter-search method ('grid' or 'random')
            forwarded to get_RF_CVS.
        param_grid: Parameter grid for the grid search; 'basic' selects a
            predefined grid. Forwarded to get_RF_CVS.
        param_distributions: Parameter distributions for the random search.
            Forwarded to get_RF_CVS.
        drop_estimator (bool, optional): Whether to drop the fitted best
            estimator from the CVBest results. Defaults to False.
        CVS_kwargs (dict): Extra keyword arguments (e.g. scoring, cv)
            forwarded to the search in get_RF_CVS.

    Returns:
        tuple: (best_combination, best_results), where best_results is the
            CVBest of the best combination; with return_more, also the dict
            of every combination's results, the rank array and the metric
            values of all combinations.
    """

    if CVS_kwargs is None:
        CVS_kwargs = {}

    if metric in ['balanced_accuracy', 'accuracy']:
        CVS_kwargs['scoring'] = metric
        rank_scaler = -1
    else:
        raise ValueError('Unknown metric')

    X, y = remove_bad([X, y])

    if n_components > X.shape[1]:
        raise ValueError('n_components must be less than or equal to the '
                         'number of features.')

    results = {}

    all_combinations: Iterable[tuple[int, ...]]
    if allowe_small_n:
        all_combinations = itertools.chain(*[
            itertools.combinations(range(X.shape[1]), n_components - i)
            for i in range(n_components)
        ])
    else:
        all_combinations = itertools.combinations(range(X.shape[1]),
                                                  n_components)

    for combination in all_combinations:
        results[combination] = CVBest(get_RF_CVS(
            X[:, combination],
            y,
            'classification',
            CVS_method=CVS_method,
            param_grid=param_grid,
            param_distributions=param_distributions,
            CVS_kwargs=CVS_kwargs),
                                      drop_estimator=drop_estimator)
    
    res_metric = np.array([
        -rank_scaler * results[combination].best_score_
        for combination in results
    ])
    rank = get_rank(rank_scaler * res_metric)
    best_combination = list(results.keys())[np.argmin(rank)]
    best_results = results[best_combination]

    if return_more:
        return best_combination, best_results, results, rank, res_metric
    return best_combination, best_results


# TODO: docstring
def search_combination_RF_reg(X: Any,
                              y: Any,
                              n_components: int = 2,
                              allowe_small_n: bool = False,
                              return_more: bool = False,
                              metric: str = 'mse_resid',
                              CVS_method: str = 'grid',
                              param_grid: Any = 'basic',
                              param_distributions: Any = None,
                              drop_estimator: bool = False,
                              CVS_kwargs: dict[str, Any] | None = None) -> tuple:
    """Search for the best combination of features using a regression random forest.

    Each candidate combination is scored by a cross-validated random forest
    search (get_RF_CVS with problem_type 'regression'); the result of each
    combination is kept as a CVBest wrapper.

    Args:
        X (np.ndarray): The features to use for training.
        y (np.ndarray): The labels to use for training.
        n_components (int, optional): The number of features to use.
            Defaults to 2.
        allowe_small_n (bool, optional): Whether to allow the number of
            features to be less than n_components. Defaults to False.
        return_more (bool, optional): Whether to return all the results. Defaults
            to False.
        metric (str, optional): The metric to use for selecting the best
            combination: 'mse_resid' (scored as neg_mean_squared_error) or
            'r2'. Defaults to 'mse_resid'.
        CVS_method (str): Hyperparameter-search method ('grid' or 'random')
            forwarded to get_RF_CVS.
        param_grid: Parameter grid for the grid search; 'basic' selects a
            predefined grid. Forwarded to get_RF_CVS.
        param_distributions: Parameter distributions for the random search.
            Forwarded to get_RF_CVS.
        drop_estimator (bool, optional): Whether to drop the fitted best
            estimator from the CVBest results. Defaults to False.
        CVS_kwargs (dict): Extra keyword arguments (e.g. scoring, cv)
            forwarded to the search in get_RF_CVS.

    Returns:
        tuple: (best_combination, best_results), where best_results is the
            CVBest of the best combination; with return_more, also the dict
            of every combination's results, the rank array and the metric
            values of all combinations.
    """

    if CVS_kwargs is None:
        CVS_kwargs = {}

    if metric == 'mse_resid':
        CVS_kwargs['scoring'] = 'neg_mean_squared_error'
        rank_scaler = 1
    elif metric == 'r2':
        CVS_kwargs['scoring'] = 'r2'
        rank_scaler = -1
    else:
        raise ValueError('Unknown metric')

    X, y = remove_bad([X, y])

    if n_components > X.shape[1]:
        raise ValueError('n_components must be less than or equal to the '
                         'number of features.')

    results = {}

    all_combinations: Iterable[tuple[int, ...]]
    if allowe_small_n:
        all_combinations = itertools.chain(*[
            itertools.combinations(range(X.shape[1]), n_components - i)
            for i in range(n_components)
        ])
    else:
        all_combinations = itertools.combinations(range(X.shape[1]),
                                                  n_components)

    for combination in all_combinations:
        results[combination] = CVBest(get_RF_CVS(
            X[:, combination],
            y,
            'regression',
            CVS_method=CVS_method,
            param_grid=param_grid,
            param_distributions=param_distributions,
            CVS_kwargs=CVS_kwargs),
                                      drop_estimator=drop_estimator)

    res_metric = np.array([
        -rank_scaler * results[combination].best_score_
        for combination in results
    ])
    rank = get_rank(rank_scaler * res_metric)
    best_combination = list(results.keys())[np.argmin(rank)]
    best_results = results[best_combination]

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
    """

    def __init__(self, cvs: Any, drop_estimator: bool = False) -> None:
        """Store the best score of the fitted search; keep its best estimator unless drop_estimator is True."""
        self.best_score_: float = cvs.best_score_
        self.best_estimator_: Any = None if drop_estimator else cvs.best_estimator_

    def __repr__(self) -> str:
        """Show the stored best score and best estimator."""
        return f'CVBest(\n    best_score={self.best_score_}, \n    best_estimator={self.best_estimator_}\n)'
