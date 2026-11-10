import numpy as np
import pytest

from asa.empirical_bayes.shrink import shrink_gg


class TestShrinkGg:

    def test_zero_error_returns_observed(self):
        x_obs = np.array([1.0, 2.0, 3.0])
        result = shrink_gg(x_obs, 0.0)
        assert np.allclose(result, x_obs)

    def test_error_equal_to_std_returns_mean(self):
        x_obs = np.array([1.0, 2.0, 3.0])
        sigma2 = np.var(x_obs)
        result = shrink_gg(x_obs, np.sqrt(sigma2))
        assert np.allclose(result, np.mean(x_obs))

    def test_matches_formula(self):
        x_obs = np.array([1.0, 2.0, 3.0, 4.0])
        x_err = 0.5

        sigma2 = np.var(x_obs)
        B = (sigma2 - x_err ** 2) / sigma2
        expected = B * x_obs + (1 - B) * np.mean(x_obs)

        assert np.allclose(shrink_gg(x_obs, x_err), expected)

    def test_per_point_errors(self):
        x_obs = np.array([1.0, 2.0, 3.0])
        x_err = np.array([0.1, 0.5, 0.9])

        sigma2 = np.var(x_obs)
        B = (sigma2 - x_err ** 2) / sigma2
        expected = B * x_obs + (1 - B) * np.mean(x_obs)

        assert np.allclose(shrink_gg(x_obs, x_err), expected)

    def test_shrinks_toward_mean(self):
        rng = np.random.default_rng(42)
        mu = 5.0
        x_obs = rng.normal(mu, 2.0, size=1000)

        shrunk = shrink_gg(x_obs, 1.5)
        # Observed scatter should shrink compared to the raw data.
        assert np.std(shrunk) < np.std(x_obs)
        # Mean is preserved by the linear shrinkage.
        assert np.isclose(np.mean(shrunk), np.mean(x_obs))
