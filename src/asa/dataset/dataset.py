"""Dataset facade adding machine-learning workflows to PlotDataset.

Dataset wraps the random-forest importance, LDA projection and feature
combination search functions of asa.correlation_methods /
asa.projection_methods / asa.feature_selection_methods, binding them to
dataset columns by name and handling subsampling and bad-value treatment
through _prepare_ML_data.
"""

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
    """PlotDataset extended with machine-learning facade methods.

    The get_RF_importance*, get_LDA_projection and search_combination_*
    methods bind the corresponding asa functions to dataset columns by name,
    guess the problem type from y when not given, and render results as
    dataset display strings.
    """

    # -- Note -- that all values passed to plot_xxx should be numpy array, not series

    # TODO: inherit the doc string of wrapped methods

    def get_RF_importance_bootstrap(
        self,
        x_names: str | list[str],
        y_name: str,
        *,
        problem_type: str | None = None,
        max_sample: int | None = None,
        subsample: str | np.ndarray | None = None,
        bad_treatment: str = "drop",
        auto_balance: bool = False,
        check_res: bool = True,
        return_more: bool = False,
        N_bootstrap: int = 10,
        f_bootstrap: float = 0.8,
        random_state: int | np.random.Generator | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Repeat get_RF_importance on bootstrap resamples.

        Parameters
        ----------
        x_names : str or list of str
            Feature columns; forwarded to get_RF_importance on each round.
        y_name : str
            Target column; forwarded to get_RF_importance on each round.
        problem_type : str or None, optional
            'classification' or 'regression'; forwarded to get_RF_importance
            (None guesses the type there). Default is None.
        max_sample : int or None, optional
            The maximum number of samples used in the random forest; forwarded
            to get_RF_importance (None means unlimited). Default is None.
        subsample : str or ndarray or None, optional
            Parent subsample every bootstrap resample is drawn from (see
            get_subsample); None uses all samples. Default is None.
        bad_treatment : str, optional
            How to treat bad (NaN/Inf) values; forwarded to get_RF_importance
            (only 'drop' is implemented). Default is 'drop'.
        auto_balance : bool, optional
            Forwarded to get_RF_importance: True balances the classes by
            random undersampling (classification only). Default is False.
        check_res : bool, optional
            Forwarded to get_RF_importance: True prints the train/test score.
            Default is True.
        return_more : bool, optional
            Not used: every round calls get_RF_importance with
            return_more=False. Default is False.
        N_bootstrap : int, optional
            The number of bootstrap rounds. Default is 10.
        f_bootstrap : float or int, optional
            If < 1, the fraction of samples used in each bootstrap; if >= 1,
            the number of samples used in each bootstrap. Default is 0.8.
        random_state : int or numpy.random.Generator or None, optional
            Seed shared by all rounds: one generator drives every subsample
            draw and every get_RF_importance call, so the whole bootstrap is
            reproducible from this one seed. The global np.random stream is
            never consumed nor seeded. Default is None.
        **kwargs : dict
            Forwarded to get_RF_importance on each round (and by it to
            correlation_methods.get_RF_importance).

        Returns
        -------
        ndarray
            importance_list: the per-round feature importances, shape
            (N_bootstrap, n_features).
        ndarray
            test_score_list: the per-round test scores, shape (N_bootstrap,).
        """

        # TODO: return more

        rng = np.random.default_rng(random_state)

        importance_list: Any = []
        test_score_list: Any = []
        for _ in range(N_bootstrap):
            # print(f'Bootstrap {i+1}/{N_bs}')

            this_subsample = self.random_subsample(
                f_bootstrap, input_subsample=subsample, as_bool=True, random_state=rng
            )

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
                **kwargs,
            )
            importance_list.append(importance)
            test_score_list.append(test_score)

        importance_list = np.array(importance_list)
        test_score_list = np.array(test_score_list)
        return importance_list, test_score_list

    def get_RF_importance(
        self,
        x_names: str | list[str],
        y_name: str,
        *,
        problem_type: str | None = None,
        max_sample: int | None = None,
        subsample: str | np.ndarray | None = None,
        bad_treatment: str = "drop",
        auto_balance: bool = False,
        check_res: bool = True,
        return_more: bool = False,
        random_state: int | np.random.Generator | None = None,
        **kwargs: Any,
    ) -> tuple:
        """Random-forest feature importance of y_name against x_names.

        Parameters
        ----------
        x_names : str or list of str
            Feature columns.
        y_name : str
            Target column.
        problem_type : str or None, optional
            'classification' or 'regression'; None tries to guess it from y
            (see guess_problem_type). Default is None.
        max_sample : int or None, optional
            The maximum number of samples used in the random forest; None
            means unlimited. Default is None.
        subsample : str or ndarray or None, optional
            Samples to use (see get_subsample); None uses all samples.
            Default is None.
        bad_treatment : str, optional
            How to treat bad (NaN/Inf) values; only 'drop' (dropping the
            affected rows) is currently implemented. Default is 'drop'.
        auto_balance : bool, optional
            If True, balance the class by random undersampling; it only works
            for classification. Default is False.
        check_res : bool, optional
            If True, print the train/test score. Default is True.
        return_more : bool, optional
            If True, return more results; if False, only return
            feature_importance and score_test. Default is False.
        random_state : int or numpy.random.Generator or None, optional
            Seed for every random draw of the call (auto_balance
            undersampling, max_sample selection, and everything the
            underlying get_RF_importance draws). The global np.random stream
            is never consumed nor seeded. Default is None.
        **kwargs : dict
            Forwarded to correlation_methods.get_RF_importance (e.g.
            importance_type, test_size, add_random, n_random, RF_kwargs).

        Returns
        -------
        tuple
            (feature_importance, score_test), or with return_more=True the
            full result of the underlying call: (feature_importance,
            score_test, score_train, rf, X_train, X_test, y_train, y_test,
            perm_res). feature_importance is an ndarray for both importance
            types; perm_res is the full permutation_importance Bunch
            (importances_mean, importances_std, importances) for
            importance_type='permutation' and None for 'gini'.

        Raises
        ------
        ValueError
            When problem_type is None and cannot be guessed from y, or when
            auto_balance is True for a problem that is not a classification.
        NotImplementedError
            When bad_treatment is not 'drop'.
        """
        # TODO: auto tune hyperparameters
        # TODO: auto get label name

        xs, y = self._prepare_ML_data(x_names, y_name, subsample, bad_treatment)

        if problem_type is None:
            problem_type = guess_problem_type(y)

        rng = np.random.default_rng(random_state)
        xs, y = self._balance_and_cap(
            xs,
            y,
            problem_type=problem_type,
            auto_balance=auto_balance,
            max_sample=max_sample,
            rng=rng,
        )

        (
            feature_importance,
            score_test,
            score_train,
            rf,
            X_train,
            X_test,
            y_train,
            y_test,
            perm_res,
        ) = cast(
            tuple[Any, ...],
            get_RF_importance(xs, y, problem_type, return_more=True, random_state=rng, **kwargs),
        )

        if check_res:
            print("Check the result:")
            print("  Train score: ", score_train)
            print("  Test score: ", score_test)

        if return_more:
            return (
                feature_importance,
                score_test,
                score_train,
                rf,
                X_train,
                X_test,
                y_train,
                y_test,
                perm_res,
            )
        return feature_importance, score_test

    def get_LDA_projection(
        self,
        x_names: str | list[str],
        y_name: str,
        *,
        n_components: int = 2,
        subsample: str | np.ndarray | None = None,
        bad_treatment: str = "drop",
        string_format: str = ".2f",
        plot: bool = False,
        return_more: bool = False,
    ) -> tuple:
        """
        Linear discriminant analysis (LDA) projection of x_names, supervised by y_name.

        Parameters
        ----------
        x_names : str or list of str
            Feature columns.
        y_name : str
            Target (class) column.
        n_components : int, optional
            Number of LDA components to keep. Default is 2.
        subsample : str or ndarray or None, optional
            Passed to _prepare_ML_data; None uses all samples. Default is None.
        bad_treatment : str, optional
            Passed to _prepare_ML_data; only 'drop' is implemented. Default is
            'drop'.
        string_format : str, optional
            Format used for the coefficients in the axis labels. Default is
            '.2f'.
        plot : bool, optional
            Currently unused. Default is False.
        return_more : bool, optional
            If True, also return the fitted LDA object. Default is False.

        Returns
        -------
        tuple
            (axis_label_list, lda_project), where lda_project(X) projects
            samples onto the LDA axes (X @ lda.scalings_) and each axis label
            is a linear combination string of x_names built from
            lda.scalings_. With return_more=True, (axis_label_list,
            lda_project, lda).

        Raises
        ------
        NotImplementedError
            When bad_treatment is not 'drop'.
        """
        # TODO: implement plotting (the plot parameter is currently unused)
        xs, y = self._prepare_ML_data(x_names, y_name, subsample, bad_treatment)

        _, lda = get_LDA_projection(xs, y, n_components=n_components, return_more=True)

        def lda_project(X: np.ndarray) -> np.ndarray:
            """Project samples onto the LDA axes (X @ scalings_)."""
            return X @ lda.scalings_

        axis_label_list = []
        for i in range(lda.scalings_.shape[1]):
            axis_label = self.get_linear_combination_string(
                lda.scalings_[:, i], x_names, string_format=string_format
            )
            axis_label_list.append(axis_label)

        if return_more:
            return axis_label_list, lda_project, lda
        return axis_label_list, lda_project

    def search_combination_OLS(
        self,
        x_names: str | list[str],
        y_name: str,
        *,
        n_components: int = 2,
        allow_small_n: bool = False,
        subsample: str | np.ndarray | None = None,
        bad_treatment: str = "drop",
        string_format: str = ".2f",
        plot: bool = False,
        metric: str = "mse_resid",
        is_sigma_clip: bool = False,
        sigma: float = 3,
        return_more: bool = False,
    ) -> tuple:
        """Search the best OLS linear combination of x_names for y_name.

        Wraps feature_selection_methods.search_combination_OLS on the
        prepared data and renders the winning combination(s) as linear
        combination display strings (their leading coefficient is the
        intercept term).

        Parameters
        ----------
        x_names : str or list of str
            Feature columns.
        y_name : str
            Target column.
        n_components : int, optional
            Number of features in each candidate combination. Default is 2.
        allow_small_n : bool, optional
            Passed through to the underlying search. Default is False.
        subsample : str or ndarray or None, optional
            Passed to _prepare_ML_data; None uses all samples. Default is None.
        bad_treatment : str, optional
            Passed to _prepare_ML_data; only 'drop' is implemented. Default is
            'drop'.
        string_format : str, optional
            Format used for the coefficients in the display strings. Default is
            '.2f'.
        plot : bool, optional
            If True, raises NotImplementedError (plotting is not implemented).
            Default is False.
        metric : str, optional
            Model-selection metric: 'mse_resid', 'r2' or 'bic'. Default is
            'mse_resid'.
        is_sigma_clip : bool, optional
            Whether to sigma-clip before fitting. Default is False.
        sigma : float, optional
            Clip level used when is_sigma_clip is True. Default is 3.
        return_more : bool, optional
            If True, return the strings of all candidate combinations plus the
            full search results. Default is False.

        Returns
        -------
        tuple
            (best_string, best_combination, best_results), or with
            return_more=True (strings, best_combination, best_results,
            results, rank, res_metric) where strings maps each combination to
            its display string.

        Raises
        ------
        NotImplementedError
            When plot is True, or when bad_treatment is not 'drop'.
        """

        xs, y = self._prepare_ML_data(x_names, y_name, subsample, bad_treatment)
        best_combination, best_results, results, rank, res_metric = search_combination_OLS(
            xs,
            y,
            n_components=n_components,
            return_more=True,
            is_sigma_clip=is_sigma_clip,
            sigma=sigma,
            metric=metric,
            allow_small_n=allow_small_n,
        )

        if plot:
            raise NotImplementedError("plot is not implemented")

        strings = {}
        if return_more:
            for combination in results:
                this_name_list = [""] + [x_names[i] for i in combination]
                strings[combination] = self.get_linear_combination_string(
                    results[combination][0].params, this_name_list, string_format=string_format
                )
            return strings, best_combination, best_results, results, rank, res_metric
        this_name_list = [""] + [x_names[i] for i in best_combination]
        best_string = self.get_linear_combination_string(
            best_results[0].params, this_name_list, string_format=string_format
        )
        return best_string, best_combination, best_results

    def search_combination_RF(
        self,
        x_names: str | list[str],
        y_name: str,
        *,
        n_components: int = 2,
        problem_type: str | None = None,
        allow_small_n: bool = False,
        subsample: str | np.ndarray | None = None,
        bad_treatment: str = "drop",
        auto_balance: bool = False,
        max_sample: int | None = None,
        plot: bool = False,
        metric: str | None = None,
        return_more: bool = False,
        CVS_method: str = "grid",
        param_grid: Any = "basic",
        param_distributions: Any = None,
        drop_estimator: bool = False,
        CVS_kwargs: dict | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple:
        """Search the best random-forest combination of x_names for y_name.

        Dispatches to search_combination_RF_cls or search_combination_RF_reg
        according to problem_type, and renders the resulting combinations
        as 'RF(...)' display strings.

        Parameters
        ----------
        x_names : str or list of str
            Feature columns.
        y_name : str
            Target column.
        n_components : int, optional
            Number of features in each candidate combination; forwarded to the
            underlying search function. Default is 2.
        problem_type : str or None, optional
            'classification' or 'regression'; None tries to guess it from y.
            Default is None.
        allow_small_n : bool, optional
            Forwarded to the underlying search function. Default is False.
        subsample : str or ndarray or None, optional
            Passed to _prepare_ML_data; None uses all samples. Default is None.
        bad_treatment : str, optional
            Passed to _prepare_ML_data; only 'drop' is implemented. Default is
            'drop'.
        auto_balance : bool, optional
            If True, balance the class by random undersampling; it only works
            for classification. Default is False.
        max_sample : int or None, optional
            The maximum number of samples used in the random forest; None
            means unlimited. Default is None.
        plot : bool, optional
            If True, raises NotImplementedError (plotting is not implemented).
            Default is False.
        metric : str or None, optional
            Model-selection metric; defaults to 'balanced_accuracy' for
            classification and 'mse_resid' for regression. Default is None.
        return_more : bool, optional
            If True, return the strings of all candidate combinations plus the
            full search results. Default is False.
        CVS_method : str, optional
            Forwarded to the underlying search function. Default is 'grid'.
        param_grid : Any, optional
            Forwarded to the underlying search function. Default is 'basic'.
        param_distributions : Any, optional
            Forwarded to the underlying search function. Default is None.
        drop_estimator : bool, optional
            Forwarded to the underlying search function. Default is False.
        CVS_kwargs : dict or None, optional
            Forwarded to the underlying search function; the
            cross-validation randomness of the underlying search is configured
            through it. Default is None.
        random_state : int or numpy.random.Generator or None, optional
            Seed for the facade's own draws (auto_balance undersampling,
            max_sample selection); the cross-validation randomness of the
            underlying search is configured through CVS_kwargs. The global
            np.random stream is never consumed nor seeded. Default is None.

        Returns
        -------
        tuple
            (best_string, best_combination, best_results), or with
            return_more=True (strings, best_combination, best_results,
            results, rank, res_metric) where strings maps each combination to
            its display string.

        Raises
        ------
        ValueError
            When problem_type is neither 'classification' nor 'regression'
            (after guessing), or when auto_balance is True for a
            non-classification problem.
        NotImplementedError
            When plot is True, or when bad_treatment is not 'drop'.
        """

        xs, y = self._prepare_ML_data(x_names, y_name, subsample, bad_treatment)

        if problem_type is None:
            problem_type = guess_problem_type(y)

        rng = np.random.default_rng(random_state)
        xs, y = self._balance_and_cap(
            xs,
            y,
            problem_type=problem_type,
            auto_balance=auto_balance,
            max_sample=max_sample,
            rng=rng,
        )

        if problem_type == "classification":
            search, metric = search_combination_RF_cls, metric or "balanced_accuracy"
        elif problem_type == "regression":
            search, metric = search_combination_RF_reg, metric or "mse_resid"
        else:
            raise ValueError("problem_type must be classification or regression")

        best_combination, best_results, results, rank, res_metric = search(
            xs,
            y,
            n_components=n_components,
            allow_small_n=allow_small_n,
            return_more=True,
            metric=metric,
            CVS_method=CVS_method,
            param_grid=param_grid,
            param_distributions=param_distributions,
            drop_estimator=drop_estimator,
            CVS_kwargs=CVS_kwargs,
        )

        if plot:
            raise NotImplementedError("plot is not implemented")

        strings = {}
        if return_more:
            for combination in results:
                this_name_list = [x_names[i] for i in combination]
                strings[combination] = self.get_func_combination_string(
                    this_name_list, "RF", with_unit=False
                )
            return strings, best_combination, best_results, results, rank, res_metric
        this_name_list = [x_names[i] for i in best_combination]
        best_string = self.get_func_combination_string(this_name_list, "RF", with_unit=False)
        return best_string, best_combination, best_results

    @staticmethod
    def _balance_and_cap(
        xs: np.ndarray,
        y: np.ndarray,
        *,
        problem_type: str,
        auto_balance: bool,
        max_sample: int | None,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Optionally undersample the classes and cap the number of samples.

        auto_balance undersamples the classes (classification only) and
        max_sample caps the number of samples with a random draw from rng (a
        message is printed when capping). Shared preamble of
        get_RF_importance and search_combination_RF.

        Parameters
        ----------
        xs : ndarray
            Feature matrix, shape (n_samples, n_features).
        y : ndarray
            Target array, shape (n_samples,).
        problem_type : str
            'classification' or 'regression'; auto_balance is only allowed
            for 'classification'.
        auto_balance : bool
            Whether to balance the classes by random undersampling.
        max_sample : int or None
            Maximum number of samples kept; None means no cap.
        rng : numpy.random.Generator
            Generator used for the undersampling and the max_sample draw.

        Returns
        -------
        ndarray
            xs after balancing and capping.
        ndarray
            y after balancing and capping.

        Raises
        ------
        ValueError
            When auto_balance is True for a problem that is not a
            classification.
        """
        if auto_balance:
            if problem_type != "classification":
                raise ValueError("auto_balance only works for classification")
            xs, y = balance_class(xs, y, random_state=rng)

        if max_sample is not None and xs.shape[0] > max_sample:
            print(f"Randomly select {max_sample} samples from {xs.shape[0]} samples")
            idx = rng.choice(xs.shape[0], max_sample, replace=False)
            xs = xs[idx]
            y = y[idx]

        return xs, y

    def _prepare_ML_data(
        self,
        x_names: str | list[str],
        y_name: str,
        subsample: str | np.ndarray | None,
        bad_treatment: str,
    ) -> tuple:
        """Extract the x/y columns by name and clean them for the ML facades.

        Applies the subsample and drops rows with bad (NaN/Inf) values. Warns
        when y_name is in x_names and converts a bool y to int; only
        bad_treatment='drop' is implemented.

        Parameters
        ----------
        x_names : str or list of str
            Feature columns.
        y_name : str
            Target column.
        subsample : str or ndarray or None
            Samples to use (see get_subsample); None uses all samples.
        bad_treatment : str
            How to treat bad (NaN/Inf) values; only 'drop' is implemented.

        Returns
        -------
        ndarray
            xs, shape (n_samples_kept, n_features).
        ndarray
            y, shape (n_samples_kept,).

        Raises
        ------
        NotImplementedError
            When bad_treatment is not 'drop'.
        """
        x_names = string_to_list(x_names)
        if y_name in x_names:
            warnings.warn(f"y_name: {y_name} is in x_names: {x_names}", stacklevel=2)
        xs: Any = self.get_data_by_names(x_names)
        y: Any = self.get_data_by_name(y_name)
        _subsample = self.get_subsample(subsample)
        xs = xs[_subsample]
        y = y[_subsample]

        if is_bool(y):
            y = y.astype(int)

        if bad_treatment == "drop":
            xs, y = remove_bad([xs, y])
        else:
            raise NotImplementedError("bad_treatment other than drop is not implemented")

        return xs, y


def guess_problem_type(y: np.ndarray) -> str:
    """Guess the ML problem type from the dtype of y.

    Prints the guessing rule when called.

    Parameters
    ----------
    y : ndarray
        Target array.

    Returns
    -------
    str
        'regression' for float-like y and 'classification' for int- or
        bool-like y (plain Python, numpy bool arrays and lists of bool all
        count).

    Raises
    ------
    ValueError
        When y is none of the above.
    """
    print("problem_type is not specified, try to guess:")
    print("  If y is float, problem_type is regression")
    print("  If y is int or bool, problem_type is classification")
    if is_float(y):
        return "regression"
    if is_int(y) or is_bool(y):
        return "classification"
    raise ValueError("Can not guess problem_type, please specify problem_type")
