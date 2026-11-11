"""Empirical-Bayes shrinkage estimators."""

import numpy as np


def shrink_gg(x_obs: np.ndarray, x_err: np.ndarray) -> np.ndarray:
    """
    Shrink observed values towards the sample mean (Gaussian-Gaussian
    empirical Bayes).

    Assuming x_obs ~ N(z, x_err**2) with a N(mu, sigma**2) prior estimated
    from the sample itself (Tweedie's formula with a normal marginal),
    returns B * x_obs + (1 - B) * mu with B = (sigma**2 - x_err**2) /
    sigma**2, where mu and sigma**2 are the mean and variance of x_obs.
    """
    # Tweedie's formula when p(x_obs) is considered to be a normal distribution
    mu = np.mean(x_obs)
    sigma2 = np.var(x_obs)
    B = (sigma2 - np.square(x_err))/sigma2
    return B * x_obs + (1 - B) * mu




