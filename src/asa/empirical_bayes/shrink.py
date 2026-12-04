"""Empirical-Bayes shrinkage estimators."""

import numpy as np


def shrink_gg(x_obs: np.ndarray, x_err: np.ndarray) -> np.ndarray:
    """Shrink observed values towards the sample mean (Gaussian-Gaussian empirical Bayes).

    Assuming x_obs ~ N(z, x_err**2) with a normal marginal N(mu, sigma**2)
    for x_obs, mu and sigma**2 being its sample mean and variance (Tweedie's
    formula), the posterior mean of z is B * x_obs + (1 - B) * mu with
    B = (sigma**2 - x_err**2) / sigma**2.

    Parameters
    ----------
    x_obs : array_like
        The observed values.
    x_err : array_like
        The (Gaussian) errors of x_obs.

    Returns
    -------
    ndarray
        The shrunk values ``B * x_obs + (1 - B) * mu``.
    """
    # Tweedie's formula when p(x_obs) is considered to be a normal distribution
    mu = np.mean(x_obs)
    sigma2 = np.var(x_obs)
    B = (sigma2 - np.square(x_err)) / sigma2
    return B * x_obs + (1 - B) * mu
