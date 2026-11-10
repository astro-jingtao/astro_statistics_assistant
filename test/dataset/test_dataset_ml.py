import numpy as np
import pytest

from asa.dataset import Dataset
from asa.dataset.dataset import guess_problem_type

SMALL_GRID = {'n_estimators': [10], 'max_depth': [5]}


def gen_ml_dataset(n=150, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = 3 * x[:, 0] + 0.1 * rng.normal(size=n)
    label = (x[:, 0] > 0).astype(int)
    dataset = Dataset(np.c_[x, y, label], ['x0', 'x1', 'x2', 'y', 'label'],
                      ['x0 label', 'x1 label', 'x2 label', 'y label',
                       'label label'])
    return dataset


class TestGuessProblemType:

    def test_float_is_regression(self, capsys):
        y = np.array([1.0, 2.0, 3.5])
        assert guess_problem_type(y) == 'regression'
        assert 'regression' in capsys.readouterr().out

    def test_int_is_classification(self):
        y = np.array([1, 2, 3])
        assert guess_problem_type(y) == 'classification'

    def test_bool_array_is_classification(self):
        # numpy bool arrays have dtype kind 'b' and pass neither is_float
        # nor is_int; the printed rule promises them 'classification'.
        y = np.array([True, False, True])
        assert guess_problem_type(y) == 'classification'

    def test_string_raises(self):
        with pytest.raises(ValueError, match='guess problem_type'):
            guess_problem_type(np.array(['a', 'b']))


class TestDatasetGetRFImportance:

    def test_regression_default(self, capsys):
        dataset = gen_ml_dataset()
        importance, _score_test = dataset.get_RF_importance(
            ['x0', 'x1', 'x2'],
            'y',
            problem_type='regression',
            check_res=True,
            RF_kwargs={'random_state': 0})
        assert importance.shape == (3,)
        assert importance[0] > 0.5
        assert 'Train score' in capsys.readouterr().out

    def test_classification(self):
        dataset = gen_ml_dataset()
        importance, _score_test = dataset.get_RF_importance(
            ['x0', 'x1', 'x2'],
            'label',
            problem_type='classification',
            RF_kwargs={'random_state': 0})
        assert importance.shape == (3,)
        assert importance[0] > 0.5

    def test_problem_type_guessed_from_float_y(self, capsys):
        dataset = gen_ml_dataset()
        dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                  'y',
                                  RF_kwargs={'random_state': 0})
        assert 'problem_type is not specified' in capsys.readouterr().out

    def test_return_more(self):
        dataset = gen_ml_dataset()
        res = dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                        'y',
                                        problem_type='regression',
                                        return_more=True,
                                        RF_kwargs={'random_state': 0})
        (_importance, _score_test, _score_train, _rf, X_train, X_test, _y_train,
         _y_test, perm_res) = res
        assert len(res) == 9
        assert X_train.shape[1] == 3
        assert X_train.shape[0] + X_test.shape[0] == 150
        # gini has no permutation counterpart
        assert perm_res is None

    def test_auto_balance_regression_raises(self):
        dataset = gen_ml_dataset()
        with pytest.raises(ValueError, match='auto_balance'):
            dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                      'y',
                                      problem_type='regression',
                                      auto_balance=True)

    def test_auto_balance_classification(self):
        dataset = gen_ml_dataset()
        importance, _ = dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                                  'label',
                                                  problem_type='classification',
                                                  auto_balance=True,
                                                  RF_kwargs={
                                                      'random_state': 0})
        assert importance.shape == (3,)

    def test_max_sample_prints_and_subsamples(self, capsys):
        dataset = gen_ml_dataset(n=200)
        importance, _ = dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                                  'y',
                                                  problem_type='regression',
                                                  max_sample=50,
                                                  RF_kwargs={'random_state': 0})
        assert importance.shape == (3,)
        assert 'Randomly select 50 samples' in capsys.readouterr().out

    def test_y_in_x_names_warns(self):
        dataset = gen_ml_dataset()
        with pytest.warns(UserWarning, match='is in x_names'):
            dataset.get_RF_importance(['x0', 'y'],
                                      'y',
                                      problem_type='regression',
                                      RF_kwargs={'random_state': 0})

    def test_bad_treatment_not_implemented(self):
        dataset = gen_ml_dataset()
        with pytest.raises(NotImplementedError, match='bad_treatment'):
            dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                      'y',
                                      problem_type='regression',
                                      bad_treatment='ignore')

    def test_bad_rows_dropped(self):
        dataset = gen_ml_dataset()
        dataset[0, 'y'] = np.nan
        dataset[1, 'x1'] = np.nan
        importance, _ = dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                                  'y',
                                                  problem_type='regression',
                                                  RF_kwargs={'random_state': 0})
        assert importance.shape == (3,)

    def test_subsample_applied(self):
        dataset = gen_ml_dataset(n=100)
        dataset['sel'] = np.zeros(100, dtype=bool)
        dataset[:20, 'sel'] = True
        importance, _ = dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                                  'y',
                                                  problem_type='regression',
                                                  subsample='sel',
                                                  RF_kwargs={'random_state': 0})
        assert importance.shape == (3,)

    def test_bool_y_converted_to_int(self):
        dataset = gen_ml_dataset()
        dataset['label'] = dataset['label'].astype(bool)
        importance, _ = dataset.get_RF_importance(['x0', 'x1', 'x2'],
                                                  'label',
                                                  problem_type='classification',
                                                  RF_kwargs={'random_state': 0})
        assert importance.shape == (3,)


class TestDatasetRFBootstrap:

    def test_bootstrap_shapes(self):
        dataset = gen_ml_dataset(n=150)
        importance_list, test_score_list = dataset.get_RF_importance_bootstrap(
            ['x0', 'x1', 'x2'],
            'y',
            problem_type='regression',
            N_bootstrap=3,
            f_bootstrap=0.8,
            RF_kwargs={'random_state': 0})
        assert importance_list.shape == (3, 3)
        assert test_score_list.shape == (3,)

    def test_bootstrap_permutation_stacks_arrays(self):
        # permutation importance must be a plain ndarray per round for the
        # bootstrap stacking to produce a numeric array
        dataset = gen_ml_dataset(n=150)
        importance_list, _test_score_list = dataset.get_RF_importance_bootstrap(
            ['x0', 'x1', 'x2'],
            'y',
            problem_type='regression',
            importance_type='permutation',
            N_bootstrap=3,
            f_bootstrap=0.8,
            RF_kwargs={'random_state': 0, 'n_estimators': 10})
        assert importance_list.shape == (3, 3)
        assert importance_list.dtype.kind == 'f'


class TestDatasetLDAProjection:

    def test_axis_labels(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(150, 3))
        label = np.select([x[:, 0] > 1, x[:, 0] < -1], [0, 1], default=2)
        dataset = Dataset(np.c_[x, label], ['x0', 'x1', 'x2', 'label'],
                          ['x0 label', 'x1 label', 'x2 label', 'label label'])

        axis_label_list, lda_project = dataset.get_LDA_projection(
            ['x0', 'x1', 'x2'], 'label', n_components=2)
        assert len(axis_label_list) == 2
        assert 'x0 label' in axis_label_list[0]
        proj = lda_project(np.asarray(dataset.gdns(['x0', 'x1', 'x2'])))
        assert proj.shape == (150, 2)

    def test_return_more(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(150, 3))
        label = np.select([x[:, 0] > 1, x[:, 0] < -1], [0, 1], default=2)
        dataset = Dataset(np.c_[x, label], ['x0', 'x1', 'x2', 'label'])

        axis_label_list, _lda_project, lda = dataset.get_LDA_projection(
            ['x0', 'x1', 'x2'], 'label', n_components=2, return_more=True)
        assert len(axis_label_list) == 2
        assert hasattr(lda, 'scalings_')


class TestDatasetSearchCombinationOLS:

    def test_best_combination_finds_informative_feature(self):
        dataset = gen_ml_dataset()
        best_string, best_combination, best_results = \
            dataset.search_combination_OLS(['x0', 'x1', 'x2'], 'y')
        assert 0 in best_combination
        assert 'x0 label' in best_string
        # (results, func) tuple; the fit explains most of the variance
        results, _func = best_results
        assert results.rsquared > 0.9

    def test_return_more(self):
        dataset = gen_ml_dataset()
        strings, _best_combination, _best_results, results, rank, res_metric = \
            dataset.search_combination_OLS(['x0', 'x1', 'x2'],
                                           'y',
                                           return_more=True,
                                           metric='r2')
        # C(3, 2) combinations
        assert len(results) == 3
        assert len(strings) == 3
        assert rank.shape == (3, )
        assert res_metric.shape == (3, )

    def test_allow_small_n(self):
        dataset = gen_ml_dataset()
        _best_string, best_combination, _best_results = \
            dataset.search_combination_OLS(['x0', 'x1', 'x2'],
                                           'y',
                                           allowe_small_n=True)
        # includes C(3,2) + C(3,1) = 6 combinations; best uses x0
        assert 0 in best_combination

    def test_sigma_clip(self):
        dataset = gen_ml_dataset()
        dataset[0, 'y'] = 1000.0  # an outlier
        _best_string, best_combination, _best_results = \
            dataset.search_combination_OLS(['x0', 'x1', 'x2'],
                                           'y',
                                           is_sigma_clip=True,
                                           sigma=3)
        assert 0 in best_combination

    def test_plot_not_implemented(self):
        dataset = gen_ml_dataset()
        with pytest.raises(NotImplementedError, match='plot'):
            dataset.search_combination_OLS(['x0', 'x1', 'x2'],
                                           'y',
                                           plot=True)


class TestDatasetSearchCombinationRF:

    def test_regression(self):
        dataset = gen_ml_dataset()
        best_string, best_combination, best_results = \
            dataset.search_combination_RF(['x0', 'x1', 'x2'],
                                          'y',
                                          problem_type='regression',
                                          CVS_method='grid',
                                          param_grid=SMALL_GRID,
                                          CVS_kwargs={'cv': 3})
        assert 0 in best_combination
        assert 'RF(' in best_string
        assert hasattr(best_results, 'best_score_')

    def test_classification_default_metric(self):
        dataset = gen_ml_dataset()
        _best_string, best_combination, _best_results = \
            dataset.search_combination_RF(['x0', 'x1', 'x2'],
                                          'label',
                                          problem_type='classification',
                                          CVS_method='grid',
                                          param_grid=SMALL_GRID,
                                          CVS_kwargs={'cv': 3})
        assert 0 in best_combination

    def test_return_more(self):
        dataset = gen_ml_dataset()
        (_strings, _best_combination, best_results, results, _rank,
         _res_metric) = dataset.search_combination_RF(['x0', 'x1', 'x2'],
                                                     'y',
                                                     problem_type='regression',
                                                     CVS_method='grid',
                                                     param_grid=SMALL_GRID,
                                                     CVS_kwargs={'cv': 3},
                                                     return_more=True,
                                                     drop_estimator=True)
        assert len(results) == 3
        assert best_results.best_estimator_ is None

    def test_auto_balance_classification(self):
        dataset = gen_ml_dataset()
        _best_string, best_combination, _best_results = \
            dataset.search_combination_RF(['x0', 'x1', 'x2'],
                                          'label',
                                          problem_type='classification',
                                          auto_balance=True,
                                          CVS_method='grid',
                                          param_grid=SMALL_GRID,
                                          CVS_kwargs={'cv': 3})
        assert 0 in best_combination

    def test_auto_balance_regression_raises(self):
        dataset = gen_ml_dataset()
        with pytest.raises(ValueError, match='auto_balance'):
            dataset.search_combination_RF(['x0', 'x1', 'x2'],
                                          'y',
                                          problem_type='regression',
                                          auto_balance=True)

    def test_max_sample(self, capsys):
        dataset = gen_ml_dataset(n=200)
        _best_string, best_combination, _best_results = \
            dataset.search_combination_RF(['x0', 'x1', 'x2'],
                                          'y',
                                          problem_type='regression',
                                          max_sample=60,
                                          CVS_method='grid',
                                          param_grid=SMALL_GRID,
                                          CVS_kwargs={'cv': 3})
        assert 0 in best_combination
        assert 'Randomly select 60 samples' in capsys.readouterr().out

    def test_plot_not_implemented(self):
        dataset = gen_ml_dataset()
        with pytest.raises(NotImplementedError, match='plot'):
            dataset.search_combination_RF(['x0', 'x1', 'x2'],
                                          'y',
                                          problem_type='regression',
                                          plot=True,
                                          CVS_method='grid',
                                          param_grid=SMALL_GRID)


class TestRandomStatePassthrough:
    '''Dataset RF facades forward random_state; whole calls are reproducible.'''

    def test_get_RF_importance_random_state(self, monkeypatch):
        monkeypatch.setattr('asa.correlation_methods.USE_EX', False)
        dataset = gen_ml_dataset()
        kwargs = {'problem_type': 'regression',
                      'check_res': False,
                      'RF_kwargs': {'n_estimators': 10},
                      'random_state': 3}
        imp1, score1 = dataset.get_RF_importance(['x0', 'x1', 'x2'], 'y',
                                                 **kwargs)
        imp2, score2 = dataset.get_RF_importance(['x0', 'x1', 'x2'], 'y',
                                                 **kwargs)
        np.testing.assert_array_equal(imp1, imp2)
        assert score1 == score2

    def test_bootstrap_random_state(self, monkeypatch):
        monkeypatch.setattr('asa.correlation_methods.USE_EX', False)
        dataset = gen_ml_dataset()
        kwargs = {'problem_type': 'regression',
                      'check_res': False,
                      'N_bootstrap': 3,
                      'RF_kwargs': {'n_estimators': 5},
                      'random_state': 3}
        imp1, _ = dataset.get_RF_importance_bootstrap(['x0', 'x1'], 'y',
                                                      **kwargs)
        imp2, _ = dataset.get_RF_importance_bootstrap(['x0', 'x1'], 'y',
                                                      **kwargs)
        np.testing.assert_array_equal(imp1, imp2)
