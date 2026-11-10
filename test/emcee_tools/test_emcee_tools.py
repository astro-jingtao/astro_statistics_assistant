import emcee
import numpy as np
import pytest

from asa.emcee_tools.sample import sample_until_convergence


def log_prob(x):
    return -0.5 * np.sum(x ** 2)


def make_sampler(ndim=2, nwalkers=32, seed=42):
    rng = np.random.default_rng(seed)
    p0 = rng.normal(size=(nwalkers, ndim))
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
    # emcee snapshots the GLOBAL np.random state at construction; seed the
    # sampler's internal generator explicitly so the chains do not depend on
    # the stream position left by whatever ran before this test
    sampler.random_state = np.random.RandomState(seed).get_state()
    return p0, sampler


class TestSampleUntilConvergence:

    def test_returns_zero_when_converged(self):
        p0, sampler = make_sampler()
        result = sample_until_convergence(p0, sampler, n_each=1000, max_iter=3)
        assert result == 0
        tau = sampler.get_autocorr_time()
        assert tau.size == 2
        assert np.all(np.isfinite(tau))

    def test_returns_one_when_not_converged(self):
        p0, sampler = make_sampler()
        # Chains stay far too short for the autocorrelation estimate.
        result = sample_until_convergence(p0, sampler, n_each=5, max_iter=2)
        assert result == 1
        assert sampler.iteration == 10

    def test_nan_tau_is_not_convergence(self):
        # On 2-3 step chains get_autocorr_time returns NaN without raising;
        # that used to be reported as converged (return 0).
        p0, sampler = make_sampler()
        result = sample_until_convergence(p0, sampler, n_each=2, max_iter=2)
        assert result == 1
        assert sampler.iteration == 4

    def test_verbose_reports_not_converged(self, capsys):
        p0, sampler = make_sampler()
        result = sample_until_convergence(p0, sampler, n_each=5, max_iter=1,
                                          verbose=True)
        assert result == 1
        assert 'Not converged yet' in capsys.readouterr().out
