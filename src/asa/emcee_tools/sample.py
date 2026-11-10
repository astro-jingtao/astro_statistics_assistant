"""Sampling helpers for emcee."""

from __future__ import annotations

import emcee
from emcee.autocorr import AutocorrError
import numpy as np


def sample_until_convergence(p0: np.ndarray,
                             sampler: emcee.EnsembleSampler,
                             n_each: int,
                             max_iter: int,
                             verbose: bool = False,
                             **kwargs) -> int:
    """
    Run an emcee sampler in chunks until the autocorrelation time converges.

    Repeatedly runs sampler.run_mcmc for n_each steps (at most max_iter
    rounds; kwargs are forwarded to run_mcmc). After each round the
    integrated autocorrelation time is queried: the loop stops as soon as
    every component of tau is finite. A non-finite estimate (e.g. NaN on
    short chains) counts as not converged, as does the raised AutocorrError
    (printed when verbose is True).

    Parameters
    ----------
    p0 : array_like or State
        The initial state of the walkers.
    sampler : emcee.EnsembleSampler
        The sampler to run.
    n_each : int
        Number of steps per round.
    max_iter : int
        Maximum number of rounds.
    verbose : bool, optional
        Passed as run_mcmc's progress and enables the failure prints.
    **kwargs
        Forwarded to run_mcmc.

    Returns
    -------
    int
        0 if the autocorrelation time converged, 1 if max_iter rounds were
        exhausted first.
    """
    state = p0
    for i in range(max_iter):
        state = sampler.run_mcmc(state, n_each, progress=verbose, **kwargs)
        try:
            tau = sampler.get_autocorr_time()
            # On short chains the estimate can come back NaN without raising;
            # that is a failed estimate, not convergence.
            if np.all(np.isfinite(tau)):
                return 0  # converged
        except AutocorrError as e:
            if verbose:
                print(f"Not converged yet: {i}")
                print(e)

            continue
    return 1  # not converged
