"""Cross-validated hyperparameter tuning for random forests (optionally through sklearnex accelerated estimators)."""

from __future__ import annotations

from typing import Any, Final

import numpy as np

try:
    from sklearnex.ensemble import (
        RandomForestClassifier as RandomForestClassifier_ex,
        RandomForestRegressor as RandomForestRegressor_ex,
    )

    EX_AVAILABLE = True
except ImportError:
    EX_AVAILABLE = False

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

# Module-level switch of the sklearnex accelerated estimators; this module
# is the single owner of EX_AVAILABLE / USE_EX.
USE_EX = True

BASIC_RF_PARAM_GRID: Final = {"n_estimators": [10, 100, 1000], "max_depth": [5, 11, 31, 51, 101]}


def get_rf_class(problem_type: str) -> type:
    """Return the random-forest estimator class for problem_type.

    The sklearnex one when sklearnex is installed (EX_AVAILABLE) and enabled
    (USE_EX), else the plain sklearn one. Both switches are read at call
    time.

    Parameters
    ----------
    problem_type : str
        'classification' or 'regression'.

    Returns
    -------
    type
        sklearnex.ensemble.RandomForestClassifier or RandomForestRegressor
        when the accelerated estimators are used, else the corresponding
        sklearn.ensemble class.

    Raises
    ------
    ValueError
        If problem_type is neither 'classification' nor 'regression'.
    """
    use_ex = EX_AVAILABLE and USE_EX
    if problem_type == "classification":
        return RandomForestClassifier_ex if use_ex else RandomForestClassifier
    if problem_type == "regression":
        return RandomForestRegressor_ex if use_ex else RandomForestRegressor
    raise ValueError('problem_type must be "classification" or "regression".')


def _new_rf(problem_type: str) -> Any:
    """An unfitted random forest for problem_type (see get_rf_class)."""
    return get_rf_class(problem_type)()


def _make_cvs(
    rf: Any,
    CVS_method: str,
    param_grid: Any,
    param_distributions: dict[str, Any] | None,
    CVS_kwargs: dict[str, Any],
) -> GridSearchCV | RandomizedSearchCV:
    """The unfitted search object: GridSearchCV over param_grid, or
    RandomizedSearchCV over param_distributions."""
    if CVS_method == "grid":
        if param_grid is None:
            raise ValueError('param_grid must be provided if CVS_method is "grid".')
        return GridSearchCV(rf, param_grid, **CVS_kwargs)
    if CVS_method == "random":
        if param_distributions is None:
            raise ValueError('param_distributions must be provided if CVS_method is "random".')
        return RandomizedSearchCV(rf, param_distributions, **CVS_kwargs)
    raise ValueError('CVS_method must be "grid" or "random".')


def get_RF_CVS(
    X: np.ndarray,
    y: np.ndarray,
    problem_type: str,
    *,
    CVS_method: str = "grid",
    param_grid: dict[str, Any] | list[dict[str, Any]] | str | None = "basic",
    param_distributions: dict[str, Any] | None = None,
    CVS_kwargs: dict[str, Any] | None = None,
) -> GridSearchCV | RandomizedSearchCV:
    """Run a cross-validated hyperparameter search for a random forest.

    Uses the sklearnex random forest estimators when available (and USE_EX
    is True), otherwise the plain sklearn ones.

    Parameters
    ----------
    X : array_like
        The training features, shape (N, n_features).
    y : array_like
        The labels or target values, shape (N,).
    problem_type : str
        'classification' or 'regression'.
    CVS_method : str, optional
        'grid' (GridSearchCV) or 'random' (RandomizedSearchCV). Default is
        'grid'.
    param_grid : dict or list of dict or str or None, optional
        Parameter grid for the grid search; the string 'basic' selects the
        predefined grid BASIC_RF_PARAM_GRID over n_estimators and max_depth.
        Default is 'basic'.
    param_distributions : dict or None, optional
        Parameter distributions for the random search. Default is None.
    CVS_kwargs : dict or None, optional
        Extra keyword arguments (e.g. scoring, cv) forwarded to the search
        class. Default is None.

    Returns
    -------
    GridSearchCV or RandomizedSearchCV
        The fitted search object.

    Raises
    ------
    ValueError
        If problem_type or CVS_method is invalid, or the required search
        parameters are missing (param_grid is None for 'grid',
        param_distributions is None for 'random').
    """
    rf = _new_rf(problem_type)

    # the predefined grid
    if param_grid == "basic":
        param_grid = BASIC_RF_PARAM_GRID

    cvs = _make_cvs(rf, CVS_method, param_grid, param_distributions, CVS_kwargs or {})
    cvs.fit(X, y)

    return cvs
