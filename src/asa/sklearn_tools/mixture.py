"""Gaussian mixture models extended with freezable weights/means and Gaussian-prior posterior updates."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.frozen import FrozenEstimator
from sklearn.mixture import GaussianMixture as SK_GaussianMixture
from sklearn.mixture._gaussian_mixture import (
    _compute_precision_cholesky,
    _estimate_gaussian_covariances_diag,
    _estimate_gaussian_covariances_full,
    _estimate_gaussian_covariances_spherical,
    _estimate_gaussian_covariances_tied,
)


# TODO: fit with fixed covariances
# TODO: more test to make sure it works as expected
class GaussianMixture(SK_GaussianMixture):
    """sklearn GaussianMixture extended with freezable weights and means.

    When fix_weights (fix_means) is True, the mixing weights (component
    means) are not re-estimated in the M step; the corresponding weights_init
    (means_init) must then be provided. The remaining parameters and
    attributes are those of sklearn.mixture.GaussianMixture.

    Attributes
    ----------
    fix_weights : bool
        Whether the mixing weights are frozen (not re-estimated in the M
        step).
    fix_means : bool
        Whether the component means are frozen (not re-estimated in the M
        step).
    """

    # fitted by the sklearn parent, annotated for the read in _m_step
    means_: np.ndarray

    def __init__(
        self,
        *,
        n_components: int = 1,
        covariance_type: str = "full",
        tol: float = 1e-3,
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        n_init: int = 1,
        init_params: str = "kmeans",
        fix_weights: bool = False,
        weights_init: np.ndarray | None = None,
        fix_means: bool = False,
        means_init: np.ndarray | None = None,
        precisions_init: np.ndarray | None = None,
        random_state: int | np.random.RandomState | None = None,
        warm_start: bool = False,
        verbose: int = 0,
        verbose_interval: int = 10,
    ) -> None:
        """Validate the fix_weights/fix_means pairing and defer to sklearn.

        Parameters
        ----------
        n_components : int, optional
            Number of mixture components. Default is 1.
        covariance_type : str, optional
            'full', 'tied', 'diag' or 'spherical'. Default is 'full'.
        tol : float, optional
            Convergence threshold on the lower bound average gain of the EM
            iterations. Default is 1e-3.
        reg_covar : float, optional
            Non-negative regularization added to the diagonal of the
            covariance matrices. Default is 1e-6.
        max_iter : int, optional
            Number of EM iterations to perform. Default is 100.
        n_init : int, optional
            Number of initializations to perform; the best result is kept.
            Default is 1.
        init_params : str, optional
            Method used to initialize the weights, means and precisions
            ('kmeans', 'random', 'k-means++' or 'random_from_data').
            Default is 'kmeans'.
        fix_weights : bool, optional
            If True, the mixing weights are not re-estimated in the M step.
            Default is False.
        weights_init : ndarray or None, optional
            Initial mixing weights, shape (n_components,); required when
            fix_weights is True. Default is None.
        fix_means : bool, optional
            If True, the component means are not re-estimated in the M
            step. Default is False.
        means_init : ndarray or None, optional
            Initial means, shape (n_components, n_features); required when
            fix_means is True. Default is None.
        precisions_init : ndarray or None, optional
            Initial precisions (inverse covariance matrices); the shape
            depends on covariance_type. Default is None.
        random_state : int or np.random.RandomState or None, optional
            Seed given to the initialization method and to the generation of
            random samples from the fitted distribution. Default is None.
        warm_start : bool, optional
            If True, the solution of the last fit is used as the
            initialization of the next one. Default is False.
        verbose : int, optional
            Verbosity level (0 is silent). Default is 0.
        verbose_interval : int, optional
            Number of iterations between verbose outputs. Default is 10.

        Raises
        ------
        ValueError
            If fix_weights is True without weights_init, or fix_means is
            True without means_init.
        """
        if fix_weights and weights_init is None:
            raise ValueError("weights_init must be provided when fix_weights is True")
        self.fix_weights = fix_weights

        if fix_means and means_init is None:
            raise ValueError("means_init must be provided when fix_means is True")
        self.fix_means = fix_means

        super().__init__(
            n_components=n_components,
            covariance_type=covariance_type,
            tol=tol,
            reg_covar=reg_covar,
            max_iter=max_iter,
            n_init=n_init,
            init_params=init_params,
            weights_init=weights_init,
            means_init=means_init,
            precisions_init=precisions_init,
            random_state=random_state,
            warm_start=warm_start,
            verbose=verbose,
            verbose_interval=verbose_interval,
        )

    def _m_step(self, X: np.ndarray, log_resp: np.ndarray, xp: Any = None) -> None:
        """M step: update the weights, means, covariances and precisions.

        The weights_ (means_) are left unchanged when fix_weights
        (fix_means) is True.

        Parameters
        ----------
        X : array_like
            Shape (n_samples, n_features). The input samples weighted by the
            responsibilities.

        log_resp : array_like
            Shape (n_samples, n_components). Logarithm of the posterior
            probabilities (or responsibilities) of the point of each sample
            in X.

        xp : array namespace or None, optional
            Accepted for the signature scikit-learn >= 1.7 calls (`_m_step(X,
            log_resp, xp=xp)`); this step is numpy-only, so it is ignored.
        """
        weights_, self.means_, self.covariances_ = _estimate_gaussian_parameters(
            X,
            np.exp(log_resp),
            self.reg_covar,
            self.covariance_type,
            self.means_,
            fix_means=self.fix_means,
        )
        if not self.fix_weights:
            self.weights_ = weights_ / weights_.sum()
        self.precisions_cholesky_ = _compute_precision_cholesky(
            self.covariances_, self.covariance_type
        )

    def _n_parameters(self) -> int:
        """Return the number of free parameters (frozen weights or means are not counted)."""
        _, n_features = self.means_.shape
        if self.covariance_type == "full":
            cov_params = self.n_components * n_features * (n_features + 1) / 2.0
        elif self.covariance_type == "diag":
            cov_params = self.n_components * n_features
        elif self.covariance_type == "tied":
            cov_params = n_features * (n_features + 1) / 2.0
        elif self.covariance_type == "spherical":
            cov_params = self.n_components
        else:
            raise ValueError(
                f"covariance_type must be one of 'full', 'tied', 'diag','spherical', got {self.covariance_type}"
            )
        mean_params = 0 if self.fix_means else n_features * self.n_components
        weights_params = 0 if self.fix_weights else self.n_components - 1
        return int(cov_params + mean_params + weights_params)

    def posterior_GMM(
        self,
        X_obs: np.ndarray,
        Sigma_obs: np.ndarray,
        A: np.ndarray,
    ) -> list[FrozenEstimator]:
        """Compute the posterior P(Z | X_obs) of the mixture for Gaussian observations.

        The prior is P(Z) = GMM(Z) and the likelihood P(X_obs | Z) ~ N(A @ Z, Sigma_obs),
        so P(Z | X_obs) = P(X_obs | Z) * P(Z) / P(X_obs).

        For each observation, every component's Gaussian prior is combined
        with the Gaussian likelihood of X_obs (precision-weighted
        concatenation through A) into a posterior Gaussian, and a new
        mixture over the posterior means/covariances is built. Only the
        'full' covariance type is supported.

        Parameters
        ----------
        X_obs : ndarray
            Observed values, shape (n_samples, n_obs); each row is one
            observation of A @ Z plus Gaussian noise.
        Sigma_obs : ndarray
            Covariance matrix of the noise of each observation, shape
            (n_samples, n_obs, n_obs).
        A : ndarray
            Matrix relating Z to the observations, shape (n_obs, n_features).

        Returns
        -------
        list of FrozenEstimator
            One FrozenEstimator-wrapped posterior GMM per sample of X_obs
            (built with new_GMM from the posterior means and covariances).

        Raises
        ------
        NotImplementedError
            If covariance_type is not 'full'.
        """
        # TODO: other type
        if self.covariance_type != "full":
            raise NotImplementedError("Only Support full covariance type")

        n_samples, _ = X_obs.shape
        n_components, n_features = self.means_.shape

        post_covariances_ = np.zeros((n_samples, n_components, n_features, n_features))
        post_means_ = np.zeros((n_samples, n_components, n_features))

        GMM_lst = []

        for i in range(n_samples):
            this_X_obs = X_obs[i]
            this_Sigma_obs = Sigma_obs[i]
            AT_Sigmainv = A.T @ np.linalg.pinv(this_Sigma_obs)
            AT_Sigmainv_A = AT_Sigmainv @ A
            for j in range(self.n_components):
                post_covariances_[i, j] = np.linalg.pinv(self.precisions_[j] + AT_Sigmainv_A)
                post_means_[i, j] = post_covariances_[i, j] @ (
                    self.precisions_[j] @ self.means_[j]  # type: ignore
                    + AT_Sigmainv @ this_X_obs
                )

            GMM_post = self.new_GMM(post_covariances_[i], post_means_[i])
            GMM_lst.append(FrozenEstimator(GMM_post))

        return GMM_lst

    def new_GMM(
        self,
        post_covariances_: np.ndarray,
        post_means_: np.ndarray,
    ) -> GaussianMixture:
        # pylint: disable=attribute-defined-outside-init
        """Build a new GaussianMixture with the given covariances and means.

        The new mixture inherits the weights and the constructor parameters
        of this estimator.

        Parameters
        ----------
        post_covariances_ : ndarray
            Covariance matrices of the new components, with the shape
            required by covariance_type ((n_components, n_features,
            n_features) for 'full').
        post_means_ : ndarray
            Means of the new components, shape (n_components, n_features).

        Returns
        -------
        GaussianMixture
            A new, already fitted mixture (no fit call needed) with
            covariances_ set to post_covariances_, means_ to post_means_ and
            weights_ copied from this estimator; the precisions are
            recomputed from the covariances.
        """
        GMM_post = GaussianMixture(**self.get_params())
        GMM_post.covariances_ = post_covariances_
        GMM_post.means_ = post_means_
        GMM_post.weights_ = self.weights_
        GMM_post.precisions_cholesky_ = _compute_precision_cholesky(
            GMM_post.covariances_, GMM_post.covariance_type
        )
        GMM_post._set_parameters(GMM_post._get_parameters())
        return GMM_post


def _estimate_gaussian_parameters(
    X: np.ndarray,
    resp: np.ndarray,
    reg_covar: float,
    covariance_type: str,
    means: np.ndarray,
    *,
    fix_means: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the Gaussian distribution parameters.

    Parameters
    ----------
    X : array_like
        Shape (n_samples, n_features). The input data array.

    resp : array_like
        Shape (n_samples, n_components). The responsibilities for each data
        sample in X.

    reg_covar : float
        The regularization added to the diagonal of the covariance matrices.

    covariance_type : str
        {'full', 'tied', 'diag', 'spherical'}. The type of precision
        matrices.

    means : array_like
        Shape (n_components, n_features). Pre-set means; returned unchanged
        when fix_means is True.

    fix_means : bool, optional
        If True, keep the provided means instead of re-estimating them from
        the responsibilities. Default is False.

    Returns
    -------
    ndarray
        nk, shape (n_components,): the numbers of data samples in the
        current components.
    ndarray
        means, shape (n_components, n_features): the centers of the current
        components.
    ndarray
        covariances: the covariance matrices of the current components; the
        shape depends on covariance_type.
    """
    nk = resp.sum(axis=0) + 10 * np.finfo(resp.dtype).eps
    if not fix_means:
        means = np.dot(resp.T, X) / nk[:, np.newaxis]
    covariances = {
        "full": _estimate_gaussian_covariances_full,
        "tied": _estimate_gaussian_covariances_tied,
        "diag": _estimate_gaussian_covariances_diag,
        "spherical": _estimate_gaussian_covariances_spherical,
    }[covariance_type](resp, X, nk, means, reg_covar)
    return nk, means, covariances
