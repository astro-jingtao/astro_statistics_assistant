import numpy as np
import pytest
from scipy.stats import kendalltau, pearsonr, spearmanr

from asa.correlation_methods import (
    get_correlation_coefficients,
    get_MI,
    get_RF_importance,
    kraskov_mi,
)


def make_regression_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    y = 5 * x[:, 0] + 0.1 * rng.normal(size=n)
    return x, y


class TestGetRFImportance:

    def test_gini_regression_finds_informative_feature(self):
        x, y = make_regression_data()
        importance, score_test = get_RF_importance(
            x, y, 'regression',
            RF_kwargs={'n_estimators': 20, 'random_state': 0})
        assert importance.shape == (4,)
        assert importance[0] > 0.5
        assert score_test > 0.9

    def test_gini_classification(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(300, 4))
        y = (x[:, 0] > 0).astype(int)
        importance, score_test = get_RF_importance(
            x, y, 'classification',
            RF_kwargs={'n_estimators': 20, 'random_state': 0})
        assert importance.shape == (4,)
        assert importance[0] > 0.5
        assert score_test > 0.9

    def test_permutation_importance_returns_mean_array(self):
        # The permutation path returns importances_mean as a plain
        # ndarray, aligned with the gini path and the docstring.
        x, y = make_regression_data()
        importance, score_test = get_RF_importance(
            x, y, 'regression', importance_type='permutation',
            RF_kwargs={'n_estimators': 10, 'random_state': 0})
        assert isinstance(importance, np.ndarray)
        assert importance.shape == (4,)
        assert importance[0] > np.sort(importance)[-2]

    def test_permutation_return_more_carries_full_result(self):
        x, y = make_regression_data()
        res = get_RF_importance(x,
                                y,
                                'regression',
                                importance_type='permutation',
                                return_more=True,
                                RF_kwargs={'n_estimators': 10,
                                           'random_state': 0})
        importance = res[0]
        perm_res = res[-1]
        assert perm_res is not None
        assert set(perm_res.keys()) == {
            'importances_mean', 'importances_std', 'importances'
        }
        np.testing.assert_array_equal(perm_res.importances_mean, importance)
        assert perm_res.importances_std.shape == (4,)
        assert perm_res.importances.shape == (4, 10)

    def test_add_random_columns(self):
        x, y = make_regression_data(seed=2)
        importance, _ = get_RF_importance(
            x, y, 'regression', add_random=True, n_random=2,
            RF_kwargs={'n_estimators': 20, 'random_state': 0})
        # two permuted-y columns were appended
        assert importance.shape == (6,)
        # the informative feature beats the random columns
        assert importance[0] > importance[4]
        assert importance[0] > importance[5]

    def test_return_more(self):
        x, y = make_regression_data()
        res = get_RF_importance(x, y, 'regression', return_more=True,
                                RF_kwargs={'n_estimators': 10,
                                           'random_state': 0})
        (importance, score_test, score_train, rf, X_train, X_test, y_train,
         y_test, perm_res) = res
        assert importance.shape == (4,)
        assert X_train.shape[0] + X_test.shape[0] == 300
        assert y_train.shape[0] == X_train.shape[0]
        assert score_train >= score_test
        # gini has no permutation counterpart
        assert perm_res is None

    def test_plain_sklearn_fallback(self, monkeypatch):
        import asa.correlation_methods as cm
        monkeypatch.setattr(cm, 'EX_AVAILABLE', False)
        x, y = make_regression_data()
        importance, _ = get_RF_importance(
            x, y, 'regression',
            RF_kwargs={'n_estimators': 10, 'random_state': 0})
        assert importance[0] > 0.5

        rng = np.random.default_rng(11)
        x = rng.normal(size=(300, 4))
        y_class = (x[:, 0] > 0).astype(int)
        importance, _ = get_RF_importance(
            x, y_class, 'classification',
            RF_kwargs={'n_estimators': 10, 'random_state': 0})
        assert importance[0] > 0.5

    def test_bad_problem_type_raises(self):
        x, y = make_regression_data()
        with pytest.raises(ValueError, match='problem_type'):
            get_RF_importance(x, y, 'clustering')

    def test_bad_importance_type_raises(self):
        x, y = make_regression_data()
        with pytest.raises(ValueError, match='importance_type'):
            get_RF_importance(x, y, 'regression', importance_type='chi2')


class TestGetCorrelationCoefficients:

    def test_linear_relation(self):
        x = np.arange(1.0, 101.0)
        y = 2 * x + 1
        res = get_correlation_coefficients(x, y)
        assert np.isclose(res['pearsonr'].statistic, 1)
        assert np.isclose(res['spearmanr'].statistic, 1)
        assert np.isclose(res['kendalltau'].statistic, 1)

    def test_monotonic_nonlinear_relation(self):
        x = np.arange(1.0, 101.0)
        y = x ** 2
        res = get_correlation_coefficients(x, y)
        assert np.isclose(res['spearmanr'].statistic, 1)
        assert res['pearsonr'].statistic < 1

    def test_nan_rows_are_dropped(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=200)
        y = 3 * x + rng.normal(size=200) * 0.1
        x[5] = np.nan
        y[10] = np.nan

        res = get_correlation_coefficients(x, y)
        mask = ~(np.isnan(x) | np.isnan(y))
        expected = pearsonr(x[mask], y[mask])
        assert np.isclose(res['pearsonr'].statistic, expected.statistic)


class TestKraskovMI:

    def test_independent_variables_near_zero(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(500, 1))
        y = rng.normal(size=(500, 1))
        assert abs(kraskov_mi(x, y, k=5)) < 0.1

    def test_correlated_gaussian_matches_analytic(self):
        rho = 0.9
        rng = np.random.default_rng(5)
        z = rng.normal(size=(1000, 2))
        z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
        analytic = -0.5 * np.log(1 - rho ** 2)
        estimate = kraskov_mi(z[:, 0:1], z[:, 1:2], k=5)
        # KSG fluctuates around the true value at this sample size.
        assert abs(estimate - analytic) < 0.15

    def test_dependence_ordered(self):
        rng = np.random.default_rng(6)
        x = rng.normal(size=(500, 1))
        y_noise = rng.normal(size=(500, 1))
        y_dep = x + 0.05 * rng.normal(size=(500, 1))
        assert kraskov_mi(x, y_dep, k=5) > kraskov_mi(x, y_noise, k=5)

    def test_length_mismatch_raises(self):
        with pytest.raises(AssertionError):
            kraskov_mi(np.zeros((10, 1)), np.zeros((5, 1)))

    def test_k_too_large_raises(self):
        with pytest.raises(AssertionError):
            kraskov_mi(np.zeros((10, 1)), np.zeros((10, 1)), k=10)


class TestGetMI:

    def test_1d_inputs_reshaped(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=400)
        y = rng.normal(size=400)
        mi = get_MI(x, y, k=5)
        assert np.ndim(mi) == 0
        assert mi < 0.5

    def test_dependent_multivariate(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(400, 2))
        y = x[:, 0:1] + 0.1 * rng.normal(size=(400, 1))
        assert get_MI(x, y, k=5) > 1

    def test_qt_path(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(300, 2))
        y = x[:, 0:1] + 0.2 * rng.normal(size=(300, 1))
        mi_qt = get_MI(x, y, k=5, is_qt=True)
        assert mi_qt > 0.5

    def test_robust_path_returns_scalers(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(300, 2))
        y = x[:, 0:1] * 0.8 + 0.1 * rng.normal(size=(300, 1))
        x_scaler, y_scaler, mi = get_MI(x, y, k=5, robust=True,
                                        da_kwargs={'maxiter': 3, 'seed': 0})
        assert x_scaler.shape == (2,)
        assert y_scaler.shape == (1,)
        assert mi > 0.5


class TestRFImportanceSeeding:
    '''random_state pass-through: reproducible and off the global stream.'''

    @pytest.fixture(autouse=True)
    def _restore_global_rng(self):
        '''Keep the global np.random stream where it was for later tests.'''
        state = np.random.get_state()
        yield
        np.random.set_state(state)

    def test_random_state_reproducible(self, monkeypatch):
        # plain sklearn forests: sklearnex determinism is not guaranteed
        monkeypatch.setattr('asa.correlation_methods.USE_EX', False)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(120, 4))
        y = (x[:, 0] > 0).astype(int)

        imp1, score1 = get_RF_importance(x,
                                         y,
                                         'classification',
                                         add_random=True,
                                         RF_kwargs={'n_estimators': 10},
                                         random_state=42)
        imp2, score2 = get_RF_importance(x,
                                         y,
                                         'classification',
                                         add_random=True,
                                         RF_kwargs={'n_estimators': 10},
                                         random_state=42)
        np.testing.assert_array_equal(imp1, imp2)
        assert score1 == score2

    def test_random_state_injected_into_forest(self, monkeypatch):
        # the seed also reaches the estimator itself (when RF_kwargs has none)
        monkeypatch.setattr('asa.correlation_methods.USE_EX', False)
        rng = np.random.default_rng(1)
        x = rng.normal(size=(100, 3))
        y = (x[:, 0] > 0).astype(int)

        res = get_RF_importance(x,
                                y,
                                'classification',
                                return_more=True,
                                RF_kwargs={'n_estimators': 10},
                                random_state=5)
        assert res[3].random_state == 5

    def test_global_stream_untouched(self, monkeypatch):
        monkeypatch.setattr('asa.correlation_methods.USE_EX', False)
        np.random.seed(123)
        before = np.random.get_state()[1].copy()

        rng = np.random.default_rng(9)
        get_RF_importance(rng.normal(size=(60, 3)),
                          rng.integers(0, 2, 60),
                          'classification',
                          importance_type='permutation',
                          RF_kwargs={'n_estimators': 5},
                          random_state=7)

        np.testing.assert_array_equal(before, np.random.get_state()[1])
