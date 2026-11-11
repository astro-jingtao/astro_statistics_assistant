"""Cross-validated hyperparameter tuning for random forests (optionally through sklearnex accelerated estimators)."""

from __future__ import annotations

from typing import Any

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

USE_EX = True


def get_RF_CVS(X: np.ndarray,
               y: np.ndarray,
               problem_type: str,
               CVS_method: str = 'grid',
               param_grid: dict[str, Any] | str = 'basic',
               param_distributions: dict[str, Any] | None = None,
               CVS_kwargs: dict[str, Any] | None = None) -> GridSearchCV | RandomizedSearchCV:
    """Run a cross-validated hyperparameter search for a random forest.

    Uses the sklearnex random forest estimators when available (and USE_EX
    is True), otherwise the plain sklearn ones; returns the fitted
    GridSearchCV / RandomizedSearchCV object.

    Args:
        X (np.ndarray): The training features.
        y (np.ndarray): The labels or target values.
        problem_type (str): 'classification' or 'regression'.
        CVS_method (str): 'grid' (GridSearchCV, the default) or 'random'
            (RandomizedSearchCV).
        param_grid: Parameter grid for the grid search; the string 'basic'
            (the default) selects a predefined grid over n_estimators and
            max_depth.
        param_distributions: Parameter distributions for the random search.
        CVS_kwargs (dict): Extra keyword arguments (e.g. scoring, cv)
            forwarded to the search class.

    Raises:
        ValueError: If problem_type or CVS_method is invalid, or the
            required search parameters are missing.
    """

    if CVS_kwargs is None:
        CVS_kwargs = {}

    if problem_type == 'classification':
        if EX_AVAILABLE and USE_EX:
            rf = RandomForestClassifier_ex()  # type: ignore
        else:
            rf = RandomForestClassifier()
    elif problem_type == 'regression':
        if EX_AVAILABLE and USE_EX:
            rf = RandomForestRegressor_ex()  # type: ignore
        else:
            rf = RandomForestRegressor()
    else:
        raise ValueError('problem_type must be "classification" or '
                         '"regression".')

    # predined param_grid
    if param_grid == 'basic':
        param_grid = {
            'n_estimators': [10, 100, 1000],
            'max_depth': [5, 11, 31, 51, 101]
        }

    if CVS_method == 'grid':
        if param_grid is None:
            raise ValueError('param_grid must be provided if CVS_method is '
                             '"grid".')
        cvs = GridSearchCV(rf, param_grid, **CVS_kwargs)
    elif CVS_method == 'random':
        if param_distributions is None:
            raise ValueError('param_distributions must be provided if '
                             'CVS_method is "random".')
        cvs = RandomizedSearchCV(rf, param_distributions, **CVS_kwargs)
    else:
        raise ValueError('CVS_method must be "grid" or "random".')

    cvs.fit(X, y)

    return cvs
