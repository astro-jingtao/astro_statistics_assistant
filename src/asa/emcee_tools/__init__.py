"""emcee-based MCMC sampling utilities; exposes `sample_until_convergence`, which runs an emcee sampler in chunks until the autocorrelation-time convergence check passes."""

from asa.emcee_tools.sample import sample_until_convergence

__all__ = ["sample_until_convergence"]
