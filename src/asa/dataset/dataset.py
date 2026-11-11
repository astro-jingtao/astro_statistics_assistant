'''Dataset facade adding machine-learning workflows to PlotDataset.

Dataset wraps the random-forest importance, LDA projection and feature
combination search functions of asa.correlation_methods /
asa.projection_methods / asa.feature_selection_methods, binding them to
dataset columns by name and handling subsampling and bad-value treatment
through _prepare_ML_data.
'''

from __future__ import annotations

from typing import Any, cast
import warnings

import numpy as np

from asa.correlation_methods import get_RF_importance
from asa.dataset.plot_dataset import PlotDataset
from asa.feature_selection_methods import (
    search_combination_OLS,
    search_combination_RF_cls,
    search_combination_RF_reg,
)
from asa.projection_methods import get_LDA_projection
from asa.utils import balance_class, is_bool, is_float, is_int, remove_bad, string_to_list


class Dataset(PlotDataset):
    '''PlotDataset extended with machine-learning facade methods.

    The get_RF_importance*, get_LDA_projection and search_combination_*
    methods bind the corresponding asa functions to dataset columns by name,
    guess the problem type from y when not given, and render results as
    dataset display strings.
    '''

    # -- Note -- that all values passed to plot_xxx should be numpy array, not series

    # TODO: inherit the doc string of wrapped methods

    def get_RF_importance_bootstrap(self,
                                    x_names: str | list[str],
                                    y_name: str,
                                    problem_type: str | None = None,
                                    max_sample: int | None = None,
                                    subsample: str | np.ndarray | None = None,
                                    bad_treatment: str = 'drop',
                                    auto_balance: bool = False,
                                    check_res: bool = True,
                                    return_more: bool = False,
                                    N_bootstrap: int = 10,
                                    f_bootstrap: float = 0.8,
                                    random_state: int | np.random.Generator
                                    | None = None,
                                    **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        '''
        Repeat get_RF_importance on bootstrap resamples.

        N_bootstrap: int
            The number of bootstrap rounds

        f_bootstrap: float or int
            If < 1, the fraction of samples used in each bootstrap
            If >= 1, the number of samples used in each bootstrap

        random_state: None, int or np.random.Generator
            Seed shared by all rounds: one generator drives every
            subsample draw and every get_RF_importance call, so the whole
            bootstrap is reproducible from this one seed. The global
            np.random stream is never consumed nor seeded.

        All other parameters are forwarded to get_RF_importance on each
        round.

        Returns (importance_list, test_score_list): the per-round feature
        importances and test scores as numpy arrays of shape
        (N_bootstrap, n_features) and (N_bootstrap,).
        '''

        # TODO: return more

        rng = np.random.default_rng(random_state)

        importance_list: Any = []
        test_score_list: Any = []
        for _ in range(N_bootstrap):
            # print(f'Bootstrap {i+1}/{N_bs}')

            this_subsample = self.random_subsample(f_bootstrap,
                                                   input_subsample=subsample,
                                                   as_bool=True,
                                                   random_state=rng)

            importance, test_score = self.get_RF_importance(
                x_names,
                y_name,
                problem_type=problem_type,
                max_sample=max_sample,
                subsample=this_subsample,
                bad_treatment=bad_treatment,
                auto_balance=auto_balance,
                check_res=check_res,
                return_more=False,
                random_state=rng,
                **kwargs)
            importance_list.append(importance)
            test_score_list.append(test_score)

        importance_list = np.array(importance_list)
        test_score_list = np.array(test_score_list)
        return importance_list, test_score_list

    def get_RF_importance(self,
                          x_names: str | list[str],
                          y_name: str,
                          problem_type: str | None = None,
                          max_sample: int | None = None,
                          subsample: str | np.ndarray | None = None,
                          bad_treatment: str = 'drop',
                          auto_balance: bool = False,
                          check_res: bool = True,
                          return_more: bool = False,
                          random_state: int | np.random.Generator | None = None,
                          **kwargs: Any) -> tuple:
        # TODO: auto tune hyperparameters
        # TODO: auto get label name
        '''
        Random-forest feature importance of y_name against x_names.

        problem_type: str or None
            'classification' or 'regression'
            If None, try to guess

        max_sample: int or None
            The maximum number of samples used in the random forest
            If None, unlimited

        subsample: str or np.ndarray or None
            If None, use all samples

        bad_treatment: str
            How to treat bad (NaN/Inf) values; only 'drop' (dropping the
            affected rows) is currently implemented

        auto_balance: bool
            If True, balance the class by random undersampling
            It only works for classification

        check_res: bool
            If True, print the train/test score

        return_more: bool
            If True, return more results
            If False, only return feature_importance and score_test

        random_state: None, int or np.random.Generator
            Seed for every random draw of the call (auto_balance
            undersampling, max_sample selection, and everything the
            underlying get_RF_importance draws). The global np.random
            stream is never consumed nor seeded.

        Returns (feature_importance, score_test), or with return_more=True
        the full result of the underlying call: (feature_importance,
        score_test, score_train, rf, X_train, X_test, y_train, y_test,
        perm_res). feature_importance is an ndarray for both importance
        types; perm_res is the full permutation_importance Bunch
        (importances_mean, importances_std, importances) for
        importance_type='permutation' and None for 'gini'.
        '''

        xs, y = self._prepare_ML_data(x_names, y_name, subsample,
                                      bad_treatment)

        if problem_type is None:
            problem_type = guess_problem_type(y)

        rng = np.random.default_rng(random_state)

        if auto_balance:
            if problem_type != 'classification':
                raise ValueError('auto_balance only works for classification')
            xs, y = balance_class(xs, y, random_state=rng)

        if max_sample is not None:
            if xs.shape[0] > max_sample:
                print(
                    f'Randomly select {max_sample} samples from {xs.shape[0]} samples'
                )
                subsample = rng.choice(xs.shape[0],
                                       max_sample,
                                       replace=False)
                xs = xs[subsample]
                y = y[subsample]

        feature_importance, score_test, score_train, rf, X_train, X_test, y_train, y_test, perm_res = cast(
            tuple[Any, ...],
            get_RF_importance(xs,
                              y,
                              problem_type,
                              return_more=True,
                              random_state=rng,
                              **kwargs))

        if check_res:
            print('Check the result:')
            print('  Train score: ', score_train)
            print('  Test score: ', score_test)

        if return_more:
            return feature_importance, score_test, score_train, rf, X_train, X_test, y_train, y_test, perm_res
        return feature_importance, score_test

    def get_LDA_projection(self,
                           x_names: str | list[str],
                           y_name: str,
                           n_components: int = 2,
                           subsample: str | np.ndarray | None = None,
                           bad_treatment: str = 'drop',
                           string_format: str = '.2f',
                           plot: bool = False,
                           return_more: bool = False) -> tuple:
        '''
        Linear discriminant analysis (LDA) projection of x_names, supervised
        by y_name.

        n_components: int
            Number of LDA components to keep.

        subsample: str or np.ndarray or None
            Passed to _prepare_ML_data; None uses all samples.

        bad_treatment: str
            Passed to _prepare_ML_data; only 'drop' is implemented.

        string_format: str
            Format used for the coefficients in the axis labels.

        plot: bool
            Currently unused.

        return_more: bool
            If True, also return the fitted LDA object.

        Returns (axis_label_list, lda_project), where lda_project(X)
        projects samples onto the LDA axes (X @ lda.scalings_) and each
        axis label is a linear combination string of x_names built from
        lda.scalings_. With return_more=True, returns (axis_label_list,
        lda_project, lda).
        '''
        # TODO: implement plotting (the plot parameter is currently unused)
        xs, y = self._prepare_ML_data(x_names, y_name, subsample,
                                      bad_treatment)

        _, lda = get_LDA_projection(xs,
                                    y,
                                    n_components=n_components,
                                    return_more=True)

        def lda_project(X: np.ndarray) -> np.ndarray:
            '''Project samples onto the LDA axes (X @ scalings_).'''
            return X @ lda.scalings_

        axis_label_list = []
        for i in range(lda.scalings_.shape[1]):
            axis_label = self.get_linear_combination_string(
                lda.scalings_[:, i], x_names, string_format=string_format)
            axis_label_list.append(axis_label)

        if return_more:
            return axis_label_list, lda_project, lda
        return axis_label_list, lda_project

    def search_combination_OLS(self,
                               x_names: str | list[str],
                               y_name: str,
                               n_components: int = 2,
                               allowe_small_n: bool = False,
                               subsample: str | np.ndarray | None = None,
                               bad_treatment: str = 'drop',
                               string_format: str = '.2f',
                               plot: bool = False,
                               metric: str = 'mse_resid',
                               is_sigma_clip: bool = False,
                               sigma: float = 3,
                               return_more: bool = False) -> tuple:
        '''
        Search the best OLS linear combination of x_names for y_name.

        Wraps feature_selection_methods.search_combination_OLS on the
        prepared data and renders the winning combination(s) as linear
        combination display strings (their leading coefficient is the
        intercept term).

        n_components: int
            Number of features in each candidate combination.

        allowe_small_n: bool
            Passed through to the underlying search.

        subsample: str or np.ndarray or None
            Passed to _prepare_ML_data; None uses all samples.

        bad_treatment: str
            Passed to _prepare_ML_data; only 'drop' is implemented.

        string_format: str
            Format used for the coefficients in the display strings.

        plot: bool
            If True, raises NotImplementedError (plotting is not
            implemented).

        metric: str
            Model-selection metric, default 'mse_resid'.

        is_sigma_clip: bool
            Whether to sigma-clip before fitting.

        sigma: float
            Clip level used when is_sigma_clip is True.

        return_more: bool
            If True, return the strings of all candidate combinations plus
            the full search results.

        Returns (best_string, best_combination, best_results), or with
        return_more=True (strings, best_combination, best_results, results,
        rank, res_metric) where strings maps each combination to its display
        string.
        '''

        xs, y = self._prepare_ML_data(x_names, y_name, subsample,
                                      bad_treatment)
        best_combination, best_results, results, rank, res_metric = search_combination_OLS(
            xs,
            y,
            n_components=n_components,
            return_more=True,
            is_sigma_clip=is_sigma_clip,
            sigma=sigma,
            metric=metric,
            allowe_small_n=allowe_small_n)

        if plot:
            raise NotImplementedError('plot is not implemented')

        strings = {}
        if return_more:

            for combination in results:
                this_name_list = [''] + [x_names[i] for i in combination]
                strings[combination] = self.get_linear_combination_string(
                    results[combination][0].params,
                    this_name_list,
                    string_format=string_format)
            return strings, best_combination, best_results, results, rank, res_metric
        this_name_list = [''] + [x_names[i] for i in best_combination]
        best_string = self.get_linear_combination_string(
            best_results[0].params,
            this_name_list,
            string_format=string_format)
        return best_string, best_combination, best_results

    def search_combination_RF(self,
                              x_names: str | list[str],
                              y_name: str,
                              n_components: int = 2,
                              problem_type: str | None = None,
                              allowe_small_n: bool = False,
                              subsample: str | np.ndarray | None = None,
                              bad_treatment: str = 'drop',
                              auto_balance: bool = False,
                              max_sample: int | None = None,
                              plot: bool = False,
                              metric: str | None = None,
                              return_more: bool = False,
                              CVS_method: str = 'grid',
                              param_grid: Any = 'basic',
                              param_distributions: Any = None,
                              drop_estimator: bool = False,
                              CVS_kwargs: dict | None = None,
                              random_state: int | np.random.Generator
                              | None = None) -> tuple:
        '''
        Search the best random-forest combination of x_names for y_name.

        Dispatches to search_combination_RF_cls or search_combination_RF_reg
        according to problem_type, and renders the resulting combinations
        as 'RF(...)' display strings.

        problem_type: str or None
            'classification' or 'regression'
            If None, try to guess from y

        metric: str or None
            Model-selection metric; defaults to 'balanced_accuracy' for
            classification and 'mse_resid' for regression.

        auto_balance: bool
            If True, balance the class by random undersampling
            It only works for classification

        max_sample: int or None
            The maximum number of samples used in the random forest
            If None, unlimited

        subsample: str or np.ndarray or None
            Passed to _prepare_ML_data; None uses all samples.

        bad_treatment: str
            Passed to _prepare_ML_data; only 'drop' is implemented.

        plot: bool
            If True, raises NotImplementedError (plotting is not
            implemented).

        n_components, allowe_small_n, CVS_method, param_grid,
        param_distributions, drop_estimator, CVS_kwargs:
            Forwarded to the underlying search function.

        random_state: None, int or np.random.Generator
            Seed for the facade's own draws (auto_balance undersampling,
            max_sample selection); the cross-validation randomness of the
            underlying search is configured through CVS_kwargs. The global
            np.random stream is never consumed nor seeded.

        return_more: bool
            If True, return the strings of all candidate combinations plus
            the full search results.

        Returns (best_string, best_combination, best_results), or with
        return_more=True (strings, best_combination, best_results, results,
        rank, res_metric) where strings maps each combination to its display
        string.
        '''

        xs, y = self._prepare_ML_data(x_names, y_name, subsample,
                                      bad_treatment)

        if problem_type is None:
            problem_type = guess_problem_type(y)

        rng = np.random.default_rng(random_state)

        if auto_balance:
            if problem_type != 'classification':
                raise ValueError('auto_balance only works for classification')
            xs, y = balance_class(xs, y, random_state=rng)

        if max_sample is not None:
            if xs.shape[0] > max_sample:
                print(
                    f'Randomly select {max_sample} samples from {xs.shape[0]} samples'
                )
                subsample = rng.choice(xs.shape[0],
                                       max_sample,
                                       replace=False)
                xs = xs[subsample]
                y = y[subsample]

        if problem_type == 'classification':
            if metric is None:
                metric = 'balanced_accuracy'
            best_combination, best_results, results, rank, res_metric = search_combination_RF_cls(
                xs,
                y,
                n_components=n_components,
                allowe_small_n=allowe_small_n,
                return_more=True,
                metric=metric,
                CVS_method=CVS_method,
                param_grid=param_grid,
                param_distributions=param_distributions,
                drop_estimator=drop_estimator,
                CVS_kwargs=CVS_kwargs)
        elif problem_type == 'regression':
            if metric is None:
                metric = 'mse_resid'
            best_combination, best_results, results, rank, res_metric = search_combination_RF_reg(
                xs,
                y,
                n_components=n_components,
                allowe_small_n=allowe_small_n,
                return_more=True,
                metric=metric,
                CVS_method=CVS_method,
                param_grid=param_grid,
                param_distributions=param_distributions,
                drop_estimator=drop_estimator,
                CVS_kwargs=CVS_kwargs)

        if plot:
            raise NotImplementedError('plot is not implemented')

        strings = {}
        if return_more:
            for combination in results:
                this_name_list = [x_names[i] for i in combination]
                strings[combination] = self.get_func_combination_string(
                    this_name_list, 'RF', with_unit=False)
            return strings, best_combination, best_results, results, rank, res_metric
        this_name_list = [x_names[i] for i in best_combination]
        best_string = self.get_func_combination_string(this_name_list,
                                                       'RF',
                                                       with_unit=False)
        return best_string, best_combination, best_results

    def _prepare_ML_data(self, x_names: str | list[str], y_name: str,
                         subsample: str | np.ndarray | None,
                         bad_treatment: str) -> tuple:
        '''Extract the x/y columns by name, apply the subsample and drop rows
        with bad (NaN/Inf) values. Warns when y_name is in x_names and
        converts a bool y to int; only bad_treatment='drop' is implemented.'''
        x_names = string_to_list(x_names)
        if y_name in x_names:
            warnings.warn(f'y_name: {y_name} is in x_names: {x_names}')
        xs: Any = self.get_data_by_names(x_names)
        y: Any = self.get_data_by_name(y_name)
        _subsample = self.get_subsample(subsample)
        xs = xs[_subsample]
        y = y[_subsample]

        if is_bool(y):
            y = y.astype(int)

        if bad_treatment == 'drop':
            xs, y = remove_bad([xs, y])
        else:
            raise NotImplementedError(
                'bad_treatment other than drop is not implemented')

        return xs, y


def guess_problem_type(y: np.ndarray) -> str:
    '''Guess the ML problem type from the dtype of y.

    Returns 'regression' for float-like y and 'classification' for int-
    or bool-like y (plain Python, numpy bool arrays and lists of bool
    all count); raises ValueError otherwise. Prints the guessing rule
    when called.'''
    print('problem_type is not specified, try to guess:')
    print('  If y is float, problem_type is regression')
    print('  If y is int or bool, problem_type is classification')
    if is_float(y):
        return 'regression'
    if is_int(y) or is_bool(y):
        return 'classification'
    raise ValueError(
        'Can not guess problem_type, please specify problem_type')
