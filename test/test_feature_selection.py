import numpy as np
import pytest

from asa.feature_selection_methods import (
    search_combination_OLS,
    search_combination_RF_cls,
    search_combination_RF_reg,
)
from asa.linear_model.regression import get_OLS_nd

SMALL_GRID = {"n_estimators": [10], "max_depth": [5]}


class TestRFSearches:
    def make_data(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(100, 3))
        y = 3 * X[:, 0] + 0.1 * rng.normal(size=100)
        label = (X[:, 0] > 0).astype(int)
        return X, y, label

    def test_rf_reg_default_return(self):
        X, y, _ = self.make_data()
        best_combination, best_results = search_combination_RF_reg(
            X, y, CVS_method="grid", param_grid=SMALL_GRID, CVS_kwargs={"cv": 3}
        )
        assert 0 in best_combination
        assert hasattr(best_results, "best_score_")

    def test_rf_reg_r2_metric(self):
        X, y, _ = self.make_data()
        best_combination, _ = search_combination_RF_reg(
            X, y, metric="r2", CVS_method="grid", param_grid=SMALL_GRID, CVS_kwargs={"cv": 3}
        )
        assert 0 in best_combination

    def test_rf_reg_bad_metric(self):
        X, y, _ = self.make_data()
        with pytest.raises(ValueError, match="Unknown metric"):
            search_combination_RF_reg(X, y, metric="mae", CVS_method="grid", param_grid=SMALL_GRID)

    def test_rf_reg_n_components_too_large(self):
        X, y, _ = self.make_data()
        with pytest.raises(ValueError, match="n_components"):
            search_combination_RF_reg(
                X, y, n_components=4, CVS_method="grid", param_grid=SMALL_GRID
            )

    def test_rf_cls_default_return(self):
        X, _, label = self.make_data()
        best_combination, _best_results = search_combination_RF_cls(
            X, label, CVS_method="grid", param_grid=SMALL_GRID, CVS_kwargs={"cv": 3}
        )
        assert 0 in best_combination

    def test_rf_cls_accuracy_metric(self):
        X, _, label = self.make_data()
        best_combination, _ = search_combination_RF_cls(
            X,
            label,
            metric="accuracy",
            CVS_method="grid",
            param_grid=SMALL_GRID,
            CVS_kwargs={"cv": 3},
        )
        assert 0 in best_combination

    def test_rf_cls_bad_metric(self):
        X, _, label = self.make_data()
        with pytest.raises(ValueError, match="Unknown metric"):
            search_combination_RF_cls(
                X, label, metric="f1", CVS_method="grid", param_grid=SMALL_GRID
            )

    def test_rf_cls_n_components_too_large(self):
        X, _, label = self.make_data()
        with pytest.raises(ValueError, match="n_components"):
            search_combination_RF_cls(
                X, label, n_components=4, CVS_method="grid", param_grid=SMALL_GRID
            )

    def test_cvbest_repr(self):
        X, y, _ = self.make_data()
        _best_combination, best_results = search_combination_RF_reg(
            X,
            y,
            CVS_method="grid",
            param_grid=SMALL_GRID,
            CVS_kwargs={"cv": 3},
            drop_estimator=True,
        )
        assert best_results.best_estimator_ is None
        text = repr(best_results)
        assert "CVBest" in text


class TestOLSSearchErrors:
    def test_n_components_too_large(self):
        X = np.random.normal(size=(50, 3))
        y = np.random.normal(size=50)
        with pytest.raises(ValueError, match="n_components"):
            search_combination_OLS(X, y, n_components=4)

    def test_unknown_metric_raises(self):
        # a ValueError like the RF variants, not an UnboundLocalError
        X = np.random.normal(size=(50, 3))
        y = np.random.normal(size=50)
        with pytest.raises(ValueError, match="Unknown metric"):
            search_combination_OLS(X, y, n_components=2, metric="other")


class TestFunc:
    def test_search_combination_OLS(self):
        # seeded: the exact-combination assertions are sensitive to the
        # random draw, and the global np.random stream depends on test order
        rng = np.random.default_rng(0)
        X = rng.random((100, 10))
        y = X[:, 2] + 0.5 * X[:, 5] + 0.1 * X[:, 8] + rng.random(100)
        best_combination, best_results, _results, rank, res_metric = search_combination_OLS(
            X, y, return_more=True
        )
        assert best_combination == (2, 5)
        results, func = get_OLS_nd(X[:, [2, 5]], y)
        assert np.allclose(best_results[0].params, results.params)
        assert np.allclose(best_results[1](X[:, [2, 5]]), func(X[:, [2, 5]]))
        assert res_metric[np.argmin(rank)] == best_results[0].mse_resid
        assert res_metric[np.argmin(rank)] == results.mse_resid

        best_combination, best_results, _results, rank, res_metric = search_combination_OLS(
            X, y, return_more=True, metric="r2"
        )
        assert res_metric[np.argmin(rank)] == best_results[0].rsquared
        assert res_metric[np.argmin(rank)] == results.rsquared

        best_combination, best_results, _results, rank, res_metric = search_combination_OLS(
            X, y, return_more=True, metric="bic"
        )
        assert res_metric[np.argmin(rank)] == best_results[0].bic
        assert res_metric[np.argmin(rank)] == results.bic

        X = rng.random((100, 10))
        y = X[:, 2] + 0.5 * X[:, 5] + 0.1 * X[:, 8] + rng.random(100)
        y[10:20] = 10
        best_combination, best_results = search_combination_OLS(X, y, is_sigma_clip=True)
        assert best_combination == (2, 5)
