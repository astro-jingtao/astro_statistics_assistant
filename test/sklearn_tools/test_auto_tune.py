import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from asa.sklearn_tools import auto_tune
from asa.sklearn_tools.auto_tune import get_RF_CVS


def clf_data():
    X, y = make_classification(n_samples=100, n_features=5, random_state=0)
    return X, y


def reg_data():
    X, y = make_regression(n_samples=100, n_features=5, random_state=0)
    return X, y


class TestGetRFCS:
    def test_grid_regression(self):
        X, y = reg_data()
        cvs = get_RF_CVS(
            X,
            y,
            "regression",
            CVS_method="grid",
            param_grid={"n_estimators": [5], "max_depth": [3]},
            CVS_kwargs={"cv": 3},
        )
        assert cvs.best_params_ == {"n_estimators": 5, "max_depth": 3}
        assert np.isfinite(cvs.best_score_)

    def test_grid_classification(self):
        X, y = clf_data()
        cvs = get_RF_CVS(
            X,
            y,
            "classification",
            CVS_method="grid",
            param_grid={"n_estimators": [5], "max_depth": [3]},
            CVS_kwargs={"cv": 3},
        )
        assert cvs.best_params_ == {"n_estimators": 5, "max_depth": 3}
        # sklearn default classifier score is accuracy, bounded by 1.
        assert cvs.best_score_ <= 1.0

    def test_plain_sklearn_fallback(self, monkeypatch):
        monkeypatch.setattr(auto_tune, "EX_AVAILABLE", False)

        X, y = reg_data()
        cvs = get_RF_CVS(
            X,
            y,
            "regression",
            CVS_method="grid",
            param_grid={"n_estimators": [5], "max_depth": [3]},
            CVS_kwargs={"cv": 3},
        )
        assert cvs.best_params_ == {"n_estimators": 5, "max_depth": 3}
        assert isinstance(cvs.best_estimator_, RandomForestRegressor)

        X, y = clf_data()
        cvs = get_RF_CVS(
            X,
            y,
            "classification",
            CVS_method="grid",
            param_grid={"n_estimators": [5], "max_depth": [3]},
            CVS_kwargs={"cv": 3},
        )
        assert isinstance(cvs.best_estimator_, RandomForestClassifier)

    def test_random_search_with_basic_grid_alias(self):
        X, y = reg_data()
        cvs = get_RF_CVS(
            X,
            y,
            "regression",
            CVS_method="random",
            param_grid="basic",
            param_distributions={"n_estimators": [5]},
            CVS_kwargs={"cv": 2, "random_state": 0, "n_iter": 1},
        )
        assert cvs.best_params_["n_estimators"] == 5

    def test_bad_problem_type_raises(self):
        X, y = reg_data()
        with pytest.raises(ValueError, match="problem_type"):
            get_RF_CVS(X, y, "clustering")

    def test_grid_requires_param_grid(self):
        X, y = reg_data()
        with pytest.raises(ValueError, match="param_grid"):
            get_RF_CVS(X, y, "regression", CVS_method="grid", param_grid=None)

    def test_random_requires_distributions(self):
        X, y = reg_data()
        with pytest.raises(ValueError, match="param_distributions"):
            get_RF_CVS(X, y, "regression", CVS_method="random", param_distributions=None)

    def test_bad_method_raises(self):
        X, y = reg_data()
        with pytest.raises(ValueError, match="CVS_method"):
            get_RF_CVS(
                X, y, "regression", CVS_method="bayes", param_distributions={"n_estimators": [5]}
            )
