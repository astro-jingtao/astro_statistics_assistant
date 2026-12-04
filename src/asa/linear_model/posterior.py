"""Likelihood-based inference on the intrinsic-scatter model y = k * x + b: the analytic Gaussian posterior, the maximum-likelihood fit with `sig_int`, and its emcee posterior."""

from __future__ import annotations

from typing import Any

import emcee
import numpy as np
from scipy.optimize import minimize

from asa.utils import prepare_data


def get_ans_posterior(
    X: np.ndarray, y: np.ndarray, *, y_err: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the analytic Gaussian posterior of the linear coefficients: beta = pinv(X^T X) X^T y.

    Parameters
    ----------
    X : ndarray
        Design matrix, shape (N, p); add a constant column for an intercept.
    y : ndarray
        Response vector fitted by the linear model, shape (N,).
    y_err : ndarray or None, optional
        Measurement errors of y, shape (N,). If given, both X and y are
        divided by it (equivalent to 1 / sigma^2 weights). Default is None.

    Returns
    -------
    ndarray
        beta, shape (p,): the posterior mean of the coefficients.
    ndarray
        Sigma, shape (p, p): the posterior covariance pinv(X^T X), computed
        on the scaled design matrix when y_err is given.
    """

    if y_err is not None:
        X = X / y_err[:, None]
        y = y / y_err

    beta = np.linalg.pinv(X.T @ X) @ X.T @ y
    Sigma = np.linalg.pinv(X.T @ X)

    return beta, Sigma


def _log_likelihood(
    theta: np.ndarray, x: np.ndarray, y: np.ndarray, x_err: np.ndarray, y_err: np.ndarray
) -> float:
    """Gaussian log likelihood of y = k x + b with the scatter
    sig = sqrt((k x_err)^2 + y_err^2 + sig_int^2); theta is (k, b, sig_int)."""
    k, b, sig_int = theta
    model = k * x + b
    sigma2 = np.square(k * x_err) + np.square(y_err) + np.square(sig_int)
    return -0.5 * np.sum((y - model) ** 2 / sigma2 + np.log(sigma2))


def maximum_likelihood(
    x: np.ndarray,
    y: np.ndarray,
    x_err: np.ndarray,
    y_err: np.ndarray,
    *,
    k0: float = 1,
    b0: float = 0,
    sig_int0: float = 0,
) -> Any:
    """Fit y = k * x + b with an intrinsic scatter sig_int by maximum likelihood.

    The likelihood is Gaussian with the total scatter
    sigma^2 = (k x_err)^2 + y_err^2 + sig_int^2; scipy.optimize.minimize
    minimizes the negative log likelihood from the starting point
    (k0, b0, sig_int0). Non-finite samples are removed first.

    Parameters
    ----------
    x : array_like
        Values of the independent variable, shape (N,).
    y : array_like
        Values of the dependent variable, shape (N,).
    x_err : array_like
        Measurement errors of x, shape (N,).
    y_err : array_like
        Measurement errors of y, shape (N,); the likelihood scatter is
        (k x_err)^2 + y_err^2 + sig_int^2.
    k0 : float, optional
        Starting slope of the optimizer. Default is 1.
    b0 : float, optional
        Starting intercept of the optimizer. Default is 0.
    sig_int0 : float, optional
        Starting intrinsic scatter of the optimizer. Default is 0.

    Returns
    -------
    scipy.optimize.OptimizeResult
        The result of the minimization; soln.x is (k, b, sig_int).
    """
    x, y, x_err, y_err = prepare_data(x, y, x_err, y_err)

    initial = np.array([k0, b0, sig_int0])

    def nll(*args: Any) -> float:
        """Negative log likelihood passed to the optimizer."""
        return -_log_likelihood(*args)

    soln = minimize(nll, initial, args=(x, y, x_err, y_err))
    return soln


def mcmc_posterior(
    x: np.ndarray,
    y: np.ndarray,
    x_err: np.ndarray,
    y_err: np.ndarray,
    *,
    k_range: tuple[float, float] = (-1e10, 1e10),
    b_range: tuple[float, float] = (-1e10, 1e10),
    sig_int_range: tuple[float, float] = (0, 1e10),
    emcee_kwargs: dict[str, Any] | None = None,
    random_state: int | np.random.Generator | None = None,
) -> emcee.EnsembleSampler:
    """Sample the posterior of the maximum_likelihood model with emcee.

    The model is y = k * x + b with an intrinsic scatter (likelihood as in
    maximum_likelihood), with uniform priors over the ranges. Non-finite
    samples are removed first.

    Parameters
    ----------
    x : array_like
        Values of the independent variable, shape (N,).
    y : array_like
        Values of the dependent variable, shape (N,).
    x_err : array_like
        Measurement errors of x, shape (N,).
    y_err : array_like
        Measurement errors of y, shape (N,); the likelihood scatter is
        (k x_err)^2 + y_err^2 + sig_int^2.
    k_range : tuple, optional
        (low, high) bounds of the uniform prior on the slope; the walker
        start points are drawn from them. Default is (-1e10, 1e10).
    b_range : tuple, optional
        (low, high) bounds of the uniform prior on the intercept; the walker
        start points are drawn from them. Default is (-1e10, 1e10).
    sig_int_range : tuple, optional
        (low, high) bounds of the uniform prior on the intrinsic scatter;
        the walker start points are drawn from them. Default is (0, 1e10).
    emcee_kwargs : dict or None, optional
        Passed to the sampler run; the recognized keys are 'nwalkers' (8
        when absent), 'steps' (5000 when absent) and 'progress' (True when
        absent). Default is None.
    random_state : int or np.random.Generator or None, optional
        Seed for the walker start points; the global np.random stream is
        never consumed nor seeded. Default is None.

    Returns
    -------
    emcee.EnsembleSampler
        The sampler after run_mcmc; read the chain with
        sampler.get_chain(flat=True) and the per-walker chains with
        sampler.get_chain().
    """

    def log_prior(theta: np.ndarray) -> float:
        """Uniform prior: 0.0 inside the parameter ranges, -inf outside."""
        k, b, sig_int = theta
        return (
            0.0
            if k_range[0] <= k <= k_range[1]
            and b_range[0] <= b <= b_range[1]
            and sig_int_range[0] <= sig_int <= sig_int_range[1]
            else -np.inf
        )

    def log_probability(
        theta: np.ndarray, x: np.ndarray, y: np.ndarray, x_err: np.ndarray, y_err: np.ndarray
    ) -> float:
        """log_prior + log_likelihood; -inf where the prior forbids."""
        lp = log_prior(theta)
        return lp + _log_likelihood(theta, x, y, x_err, y_err) if np.isfinite(lp) else -np.inf

    x, y, x_err, y_err = prepare_data(x, y, x_err, y_err)

    if emcee_kwargs is None:
        emcee_kwargs = {}

    nwalkers = emcee_kwargs.get("nwalkers", 8)
    ndim = 3

    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(x, y, x_err, y_err))

    rng = np.random.default_rng(random_state)
    pos = np.array(
        [
            rng.uniform(k_range[0], k_range[1], size=(nwalkers,)),
            rng.uniform(b_range[0], b_range[1], size=(nwalkers,)),
            rng.uniform(sig_int_range[0], sig_int_range[1], size=(nwalkers,)),
        ]
    )

    sampler.run_mcmc(
        pos.T, emcee_kwargs.get("steps", 5000), progress=emcee_kwargs.get("progress", True)
    )

    return sampler
