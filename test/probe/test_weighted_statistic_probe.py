"""Numerical probes of the weighted estimators of asa.weighted_statistic.

Deselected by default (``pytest.ini``: ``-m "not probe"``); run them with
``pytest -m probe test/probe``. Each probe is an experiment asking whether an
estimator is reasonable, and the class docstrings record what the experiment
establishes about the estimator's semantics.

What the probes establish:

- constant weights (any c > 0) reproduce every unweighted result;
- integer weights expand the sample exactly for the mean only: std /
  std_mean / std_std are reliability-weight estimators (the unbiased
  variance uses the effective sample size), so unequal integer weights do
  NOT reproduce the expanded sample — the ratio is the documented closed
  form; quantile / median follow the cumulative-weight interpolation: unit
  weights are the expanded sample and equal weights give numpy's linear
  percentile whatever their size, while for unequal weights the convention
  evaluates the weighted empirical CDF at q (1 - w_max / W) — a shift of
  order w_max / W in probability, negligible for smooth weights (within 4
  Monte-Carlo standard errors of the true quantile on 20 000 exponentially
  re-weighted normal samples) but visible on small lumpy samples;
- statsmodels' DescrStatsW shares the mean (any weights) and every result
  at unit weights, and applies frequency weights to the variance;
- the standard errors std_mean, std_std, std_median agree with Monte-Carlo
  standard errors on normal samples within a few percent (std_median: the
  kernel density at the median is biased low by the Silverman bandwidth,
  about +6 % on the standard error at N = 200);
- every estimator is equivariant under x -> a x + b.
"""

import numpy as np
import pytest
from scipy.stats import norm
from statsmodels.stats.weightstats import DescrStatsW

from asa import weighted_statistic as ws

pytestmark = pytest.mark.probe

M = 2000  # Monte-Carlo repetitions
N = 200  # samples per repetition
F0 = 0.3989422804014327  # the standard normal density at 0 (its median)


def _expanded(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(x, dtype=float), np.asarray(w, dtype=int))


class TestConstantWeights:
    """A constant weight c reproduces the unweighted result exactly."""

    @pytest.mark.parametrize("c", [0.37, 2.5])
    def test_every_estimator(self, c):
        rng = np.random.default_rng(0)
        x = rng.normal(size=300)
        w = np.full(300, c)
        q = [0.05, 0.16, 0.5, 0.84, 0.95]
        assert np.isclose(ws.mean(x, w=w), ws.mean(x), rtol=1e-12)
        np.testing.assert_allclose(ws.quantile(x, w=w, q=q), ws.quantile(x, q=q), rtol=1e-12)
        assert np.isclose(ws.median(x, w=w), ws.median(x), rtol=1e-12)
        for ddof in (0, 1):
            assert np.isclose(ws.std(x, w=w, ddof=ddof), ws.std(x, ddof=ddof), rtol=1e-10)
            assert np.isclose(ws.std_mean(x, w=w, ddof=ddof), ws.std_mean(x, ddof=ddof), rtol=1e-10)
            assert np.isclose(ws.std_std(x, w=w, ddof=ddof), ws.std_std(x, ddof=ddof), rtol=1e-10)
        assert np.isclose(ws.std_median(x, w=w), ws.std_median(x), rtol=1e-6)


class TestFrequencyWeights:
    """Integer weights are exact sample expansion for the mean; the other
    estimators carry their own weight semantics (recorded below)."""

    def test_mean_expands_exactly(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            x = rng.normal(size=50)
            w = rng.integers(0, 4, size=50)
            if w.sum() == 0:
                continue
            assert np.isclose(ws.mean(x, w=w), _expanded(x, w).mean(), rtol=1e-12)

    def test_std_is_the_reliability_weight_estimator(self):
        # s^2 = sum(w (x - m)^2) / W * N_eff / (N_eff - ddof): the weights are
        # reliability weights, so unequal integer weights do NOT reproduce
        # the expanded-sample variance; the ratio is the closed form below,
        # and equal weights reproduce the UNWEIGHTED std (the weights cancel)
        rng = np.random.default_rng(2)
        for _ in range(20):
            x = rng.normal(size=60)
            w = rng.integers(1, 4, size=60)
            W, n_eff = w.sum(), ws.get_effect_sample_size(w)
            for ddof in (0, 1):
                s_rel = ws.std(x, w=w, ddof=ddof)
                s_exp = _expanded(x, w).std(ddof=ddof)
                ratio_sq = (W - ddof) * n_eff / (W * (n_eff - ddof))
                assert np.isclose(s_rel**2 / s_exp**2, ratio_sq, rtol=1e-12)
            w_equal = np.full(60, 2)
            assert np.isclose(ws.std(x, w=w_equal, ddof=1), ws.std(x, ddof=1), rtol=1e-10)

    def test_quantile_estimates_the_weighted_distribution(self):
        # x ~ N(0, 1) re-weighted by w(x) = exp(a x) is N(a, 1): its quantile
        # at q is Phi^{-1}(q) + a, and the cumulative-weight interpolation
        # converges to it. On small integer-weighted samples the convention
        # differs from the expanded-sample percentile (a different
        # interpolation grid); unit weights are the expanded sample itself.
        rng = np.random.default_rng(3)
        n, a = 20_000, 0.5
        x = rng.normal(size=n)
        w = np.exp(a * x)
        q = np.linspace(0.02, 0.98, 25)
        true = norm.ppf(q) + a
        est = ws.quantile(x, w=w, q=q)
        # within two order statistics of the inverse of the weighted
        # empirical CDF (the same data, no interpolation), apart from the
        # convention's own shift: it scales the cumulative weight by
        # W / (W - w_max), i.e. evaluates the CDF at q (1 - w_max / W)
        idx = np.argsort(x)
        cdf = np.cumsum(w[idx]) / w.sum()
        k = np.searchsorted(cdf, q)
        step = cdf[np.minimum(k + 1, n - 1)] - cdf[k]
        shift = np.ceil(q * w.max() / w.sum() / step).astype(int)
        lo = x[idx][np.maximum(k - 2 - shift, 0)]
        hi = x[idx][np.minimum(k + 2 + shift, n - 1)]
        assert np.all((est >= lo - 1e-12) & (est <= hi + 1e-12))
        # and within 4 Monte-Carlo standard errors of the true quantile
        se = np.sqrt(q * (1 - q) / ws.get_effect_sample_size(w)) / norm.pdf(norm.ppf(q))
        assert np.all(np.abs(est - true) < 4 * se)
        # equal weights of any size give the unweighted quantile
        x_small = np.sort(rng.normal(size=40))
        q_small = np.linspace(0.05, 0.95, 19)
        np.testing.assert_allclose(
            ws.quantile(x_small, w=np.full(40, 3), q=q_small),
            ws.quantile(x_small, q=q_small),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            ws.quantile(x_small, w=np.ones(40), q=q_small),
            np.percentile(x_small, 100 * q_small),
            rtol=1e-12,
        )


class TestStatsmodelsFrequencySemantics:
    """DescrStatsW agrees on the mean (any weights) and on everything at unit
    weights; its variance uses frequency weights."""

    def test_unit_weights(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=500)
        w = np.ones(500)
        ds = DescrStatsW(x, weights=w, ddof=1)
        assert np.isclose(ws.mean(x, w=w), ds.mean, rtol=1e-12)
        assert np.isclose(ws.std(x, w=w, ddof=1), ds.std, rtol=1e-12)
        assert np.isclose(ws.std(x, w=w, ddof=0), DescrStatsW(x, weights=w, ddof=0).std, rtol=1e-12)
        assert np.isclose(ws.std_mean(x, w=w, ddof=1), ds.std_mean, rtol=1e-12)
        assert np.isclose(
            ws.quantile(x, w=w, q=0.5), ds.quantile(0.5, return_pandas=False)[0], rtol=1e-12
        )

    def test_arbitrary_weights(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=500)
        w = rng.uniform(0.5, 1.5, size=500)
        ds = DescrStatsW(x, weights=w, ddof=1)
        assert np.isclose(ws.mean(x, w=w), ds.mean, rtol=1e-12)
        # frequency weights: sum(w (x - m)^2) / (W - 1) vs the reliability
        # estimator sum(w (x - m)^2) / W * N_eff / (N_eff - 1)
        V1, n_eff = w.sum(), ws.get_effect_sample_size(w)
        ratio = np.sqrt(V1 * (n_eff - 1) / ((V1 - 1) * n_eff))
        assert np.isclose(ds.std / ws.std(x, w=w, ddof=1), ratio, rtol=1e-10)


class TestMonteCarloStandardErrors:
    """Standard errors vs the Monte-Carlo scatter of the estimators on
    standard-normal samples (M repetitions of N samples)."""

    @pytest.fixture(scope="class")
    def samples(self):
        rng = np.random.default_rng(12345)
        x = rng.normal(size=(M, N))
        w = rng.uniform(0.5, 1.5, size=(M, N))
        return x, w

    def test_std_mean_unweighted(self, samples):
        x, _ = samples
        est = ws.std_mean(x, axis=1)
        assert abs(est.mean() / (1 / np.sqrt(N)) - 1) < 0.03
        # the scatter of the means themselves
        assert abs(x.mean(axis=1).std() / est.mean() - 1) < 0.05

    def test_std_mean_weighted(self, samples):
        x, w = samples
        # exact SE of the linear estimator sum(w x) / sum(w) for unit-variance noise
        true = np.sqrt((w**2).sum(axis=1)) / w.sum(axis=1)
        est = ws.std_mean(x, w=w, axis=1)
        assert abs((est / true).mean() - 1) < 0.03

    def test_std_std_unweighted(self, samples):
        x, _ = samples
        for ddof in (0, 1):
            s = x.std(axis=1, ddof=ddof)
            est = ws.std_std(x, ddof=ddof, axis=1)
            assert abs(est.mean() / s.std() - 1) < 0.05

    def test_std_std_weighted(self, samples):
        x, w = samples
        s = ws.std(x, w=w, ddof=1, axis=1)
        est = ws.std_std(x, w=w, ddof=1, axis=1)
        assert abs(est.mean() / s.std() - 1) < 0.05

    def test_std_median_unweighted(self, samples):
        x, _ = samples
        true = np.median(x, axis=1).std()
        est = ws.std_median(x, axis=1)
        assert abs(est.mean() / true - 1) < 0.10
        # the asymptotic formula at the true density
        assert abs(est.mean() / (1 / (2 * F0 * np.sqrt(N))) - 1) < 0.10

    def test_std_median_weighted(self, samples):
        x, w = samples
        # asymptotic SE of the weighted median at the true density:
        # sqrt(sum w^2) / (2 f(m) sum w)
        true = np.sqrt((w**2).sum(axis=1)) / (2 * F0 * w.sum(axis=1))
        est = ws.std_median(x, w=w, axis=1)
        assert abs((est / true).mean() - 1) < 0.10
        med = ws.median(x, w=w, axis=1)
        assert abs(med.std() / true.mean() - 1) < 0.05


class TestAffineEquivariance:
    """x -> a x + b moves the location estimators identically and scales the
    scale estimators by |a|. A sign flip reverses the order statistics, so
    the quantile at q of a x + b is the quantile at 1 - q of x (reversed);
    with unequal weights the cumulative-weight interpolation is not exactly
    sign symmetric, so that case is checked unweighted."""

    @pytest.mark.parametrize(("a", "b"), [(3.0, -2.0), (-0.5, 10.0), (1e6, 0.0)])
    def test_every_estimator(self, a, b):
        rng = np.random.default_rng(6)
        x = rng.normal(size=300)
        w = rng.uniform(0.5, 1.5, size=300)
        q = np.array([0.1, 0.5, 0.9])
        q_ref = q if a > 0 else 1 - q
        assert np.isclose(ws.mean(a * x + b, w=w), a * ws.mean(x, w=w) + b, rtol=1e-12)
        if a > 0:
            np.testing.assert_allclose(
                ws.quantile(a * x + b, w=w, q=q_ref), a * ws.quantile(x, w=w, q=q) + b, rtol=1e-12
            )
            assert np.isclose(ws.median(a * x + b, w=w), a * ws.median(x, w=w) + b, rtol=1e-12)
            assert np.isclose(ws.std_median(a * x + b, w=w), a * ws.std_median(x, w=w), rtol=1e-5)
        else:
            np.testing.assert_allclose(
                ws.quantile(a * x + b, q=q_ref), a * ws.quantile(x, q=q) + b, rtol=1e-12
            )
            assert np.isclose(ws.median(a * x + b), a * ws.median(x) + b, rtol=1e-12)
            assert np.isclose(ws.std_median(a * x + b), abs(a) * ws.std_median(x), rtol=1e-5)
        for ddof in (0, 1):
            assert np.isclose(
                ws.std(a * x + b, w=w, ddof=ddof), abs(a) * ws.std(x, w=w, ddof=ddof), rtol=1e-10
            )
            assert np.isclose(
                ws.std_mean(a * x + b, w=w, ddof=ddof),
                abs(a) * ws.std_mean(x, w=w, ddof=ddof),
                rtol=1e-10,
            )
            assert np.isclose(
                ws.std_std(a * x + b, w=w, ddof=ddof),
                abs(a) * ws.std_std(x, w=w, ddof=ddof),
                rtol=1e-10,
            )
