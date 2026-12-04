import numpy as np
import pytest

import asa.linear_model as lm
from asa.linear_model.model import get_err_str, get_string, get_with_err_str
from asa.linear_model.posterior import get_ans_posterior, maximum_likelihood, mcmc_posterior
from asa.linear_model.regression import (
    get_linear_regression,
    get_ODR,
    get_ODR_nd,
    get_OLS,
    get_OLS_bs,
    get_OLS_nd,
    get_WLS,
    get_WLS_nd,
    xy2logxy,
)


def make_line(n=300, k=2.0, b=1.0, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = k * x + b + noise * rng.normal(size=n)
    return x, y


class TestGetOLS:
    def test_get_OLS_nd(self):
        # seeded generator: this test used to draw from the unseeded global
        # stream, making the tolerance check order-dependent (flaky)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(1000, 3))
        y = X @ np.array([1, 0.1, -1]) + rng.normal(size=1000) + 0.5
        results, func = get_OLS_nd(X, y)

        assert results.params.shape == (4,)
        assert func(X).shape == (1000,)
        assert np.allclose(results.params, np.array([0.5, 1, 0.1, -1]), rtol=0.1, atol=0.05)

    def test_recovers_line(self):
        x, y = make_line()
        res = get_OLS(x, y)
        assert np.isclose(res["k"][0], 2.0, atol=0.05)
        assert np.isclose(res["b"][0], 1.0, atol=0.05)
        assert res["std"] < 0.2
        assert np.allclose(res["func"](x), 2 * x + 1, atol=0.2)
        assert res["k"][1] > 0
        assert res["b"][1] > 0

    def test_return_res(self):
        x, y = make_line()
        results = get_OLS(x, y, return_res=True)
        assert hasattr(results, "params")


class TestGetOLSBootstrap:
    def test_bootstrap_recovers_line(self):
        np.random.seed(0)
        x, y = make_line(n=200)
        res = get_OLS_bs(x, y, bs_N=0.8, bs_times=100)
        assert np.isclose(res["k"][0], 2.0, atol=0.1)
        assert np.isclose(res["b"][0], 1.0, atol=0.1)
        # interval brackets the point estimate
        assert res["k"][1] < res["k"][0] < res["k"][2]
        assert res["b"][1] < res["b"][0] < res["b"][2]
        assert res["std"][1] < res["std"][0] < res["std"][2]
        y_l, y_u = res["func_interval"](5.0)
        # the band brackets the fitted line and has positive width
        assert y_l < res["func"](5.0) < y_u
        assert y_u - y_l > 0
        assert np.isclose(res["func"](5.0), 11.0, atol=0.1)

    def test_bs_N_as_int(self):
        np.random.seed(1)
        x, y = make_line(n=100)
        res = get_OLS_bs(x, y, bs_N=80, bs_times=50)
        assert np.isclose(res["k"][0], 2.0, atol=0.1)

    def test_return_res_list(self):
        np.random.seed(2)
        x, y = make_line(n=100)
        res_lst = get_OLS_bs(x, y, bs_N=0.8, bs_times=10, return_res=True)
        assert len(res_lst) == 10
        assert all(hasattr(r, "params") for r in res_lst)


class TestGetWLS:
    def test_downweights_outliers(self):
        rng = np.random.default_rng(3)
        n = 200
        x = rng.uniform(0, 10, n)
        y = 2 * x + 1 + 0.1 * rng.normal(size=n)
        y_err = np.full(n, 0.1)
        # five strong outliers with huge errors
        y[:5] += 20
        y_err[:5] = 100

        res = get_WLS(x, y, y_err)
        assert np.isclose(res["k"][0], 2.0, atol=0.05)
        assert np.isclose(res["b"][0], 1.0, atol=0.05)

    def test_return_res(self):
        x, y = make_line()
        results = get_WLS(x, y, np.full_like(x, 0.1), return_res=True)
        assert hasattr(results, "params")


class TestGetWLSnd:
    def test_recovers_plane(self):
        rng = np.random.default_rng(4)
        n = 200
        X = rng.uniform(0, 10, size=(n, 2))
        y = 2 * X[:, 0] - 1 * X[:, 1] + 3 + 0.05 * rng.normal(size=n)
        y_err = np.full(n, 0.05)

        results, func = get_WLS_nd(X, y, y_err)
        assert np.allclose(results.params, [3, 2, -1], atol=0.1)
        assert func(X).shape == (n,)

    def test_return_res(self):
        # like get_OLS / get_ODR: the raw statsmodels object, not the tuple
        rng = np.random.default_rng(5)
        X = rng.uniform(0, 10, size=(100, 2))
        y = X[:, 0] + rng.normal(size=100)
        res = get_WLS_nd(X, y, np.ones(100), return_res=True)
        assert hasattr(res, "params")


class TestGetODR:
    def test_slope_between_ols_slopes(self):
        x, y = make_line(noise=0.5, seed=5)
        x_err = np.full_like(x, 0.5)
        y_err = np.full_like(x, 0.5)

        res = get_ODR(x, y, x_err=x_err, y_err=y_err)
        k_xy = get_OLS(x, y)["k"][0]
        k_yx = 1 / get_OLS(y, x)["k"][0]

        # symmetric errors: ODR slope lies between the two OLS views
        assert k_yx - 0.05 <= res["k"][0] <= k_xy + 0.05
        assert res["k"][1] > 0
        assert res["b"][1] > 0
        # inverse view is consistent
        assert np.allclose(res["func_yx"](res["func_xy"](x)), x, atol=1e-6)
        assert res["y_std"] > 0
        assert res["d_std"] <= res["y_std"] + 1e-12

    def test_default_errors(self):
        x, y = make_line(seed=6)
        res = get_ODR(x, y)
        assert np.isclose(res["k"][0], 2.0, atol=0.2)

    def test_return_res(self):
        x, y = make_line(seed=7)
        results = get_ODR(x, y, return_res=True)
        assert hasattr(results, "beta")


class TestGetODRnd:
    def test_recovers_plane(self):
        rng = np.random.default_rng(8)
        n = 150
        X = rng.uniform(0, 10, size=(n, 2))
        y = 2 * X[:, 0] - X[:, 1] + 3 + 0.05 * rng.normal(size=n)
        X_err = np.full_like(X, 0.05)
        y_err = np.full(n, 0.05)

        res = get_ODR_nd(X, y, X_err=X_err, y_err=y_err)
        k0, _ = res["coeffs"][0]
        k1, _ = res["coeffs"][1]
        b, b_err = res["intercept"]
        assert np.isclose(k0, 2, atol=0.05)
        assert np.isclose(k1, -1, atol=0.05)
        assert np.isclose(b, 3, atol=0.1)
        assert b_err > 0
        assert res["func_xy"](X).shape == (n,)
        assert res["y_std"] < 0.2

    def test_features_samples_mode(self):
        rng = np.random.default_rng(9)
        n = 150
        X = rng.uniform(0, 10, size=(n, 2))
        y = 1.5 * X[:, 0] + 0.5 * X[:, 1] + 2 + 0.05 * rng.normal(size=n)

        res = get_ODR_nd(X.T, y, input_mode="features_samples")
        k0, _ = res["coeffs"][0]
        k1, _ = res["coeffs"][1]
        assert np.isclose(k0, 1.5, atol=0.1)
        assert np.isclose(k1, 0.5, atol=0.1)
        # prediction accepts (n, p) and (p, n) inputs
        assert np.allclose(res["func_xy"](X), res["func_xy"](X.T))

    def test_default_errors(self):
        rng = np.random.default_rng(10)
        X = rng.uniform(0, 10, size=(100, 2))
        y = 1 * X[:, 0] + 2 * X[:, 1] + 1
        res = get_ODR_nd(X, y)
        assert np.isclose(res["coeffs"][0][0], 1, atol=0.1)

    def test_x_must_be_2d(self):
        with pytest.raises(ValueError, match="X must be a 2D array"):
            get_ODR_nd(np.arange(10.0), np.arange(10.0))

    def test_bad_input_mode(self):
        X = np.ones((10, 2))
        with pytest.raises(ValueError, match="input_mode"):
            get_ODR_nd(X, np.ones(10), input_mode="wrong")

    def test_y_length_mismatch(self):
        X = np.ones((10, 2))
        with pytest.raises(ValueError, match="same number of samples"):
            get_ODR_nd(X, np.ones(5))

    def test_return_res(self):
        rng = np.random.default_rng(16)
        X = rng.uniform(0, 10, size=(50, 2))
        y = 1 * X[:, 0] + 2 * X[:, 1] + 1
        results = get_ODR_nd(X, y, return_res=True)
        assert hasattr(results, "beta")


class TestGetLinearRegression:
    def test_all_six_models(self):
        x, y = make_line(seed=11)
        x_err = np.full_like(x, 0.2)
        y_err = np.full_like(x, 0.2)
        res = get_linear_regression(x, y, x_err, y_err)
        assert set(res.keys()) == {"OLS_xy", "OLS_yx", "WLS_xy", "WLS_yx", "ODR_nw", "ODR_w"}
        for key in ["OLS_xy", "WLS_xy", "ODR_nw", "ODR_w"]:
            assert np.isclose(res[key]["k"][0], 2.0, atol=0.3), key
        # yx models predict x from y: slope is in x-per-y units
        for key in ["OLS_yx", "WLS_yx"]:
            assert np.isclose(res[key]["k"][0], 0.5, atol=0.1), key


class TestXY2LogXY:
    def test_known_values(self):
        x = np.array([100.0, 1000.0])
        y = np.array([10.0, 20.0])
        x_err = np.array([10.0, 100.0])
        y_err = np.array([1.0, 2.0])
        logx, logy, logx_err, logy_err = xy2logxy(x, y, x_err, y_err)
        assert np.allclose(logx, [2, 3])
        assert np.allclose(logy, [1, np.log10(20)])
        assert np.allclose(logx_err, x_err / (x * np.log(10)))
        assert np.allclose(logy_err, y_err / (y * np.log(10)))

    def test_no_invalid_value_warning_suppresses(self):
        x = np.array([0.0, 100.0])
        y = np.array([10.0, -20.0])
        x_err = np.array([1.0, 10.0])
        y_err = np.array([1.0, 2.0])
        # invalid (log of negative) is suppressed by the flag; divide
        # (log of zero) is a different numpy error category, so ignore
        # it here for the call and check the values it produces
        with np.errstate(divide="ignore"), np.errstate(invalid="raise"):
            logx, logy, _, _ = xy2logxy(x, y, x_err, y_err, no_invalid_value_warning=True)
        assert np.isneginf(logx[0])
        assert np.isnan(logy[1])


class TestStrings:
    def test_get_string_xy(self):
        s = get_string(2.0, 1.0, x_name="M", y_name="v", k_err=0.1, b_err=0.2)
        assert s == "v = 2.00$\\pm$0.10M + 1.00$\\pm$0.20"

    def test_get_string_yx_negative_b(self):
        s = get_string(1.5, -2.0, order="yx", x_name="M", y_name="v", format=".1f")
        assert s == "M = 1.5v - 2.0"

    def test_get_string_bad_order_raises(self):
        with pytest.raises(ValueError, match="order must be"):
            get_string(1.0, 2.0, order="xx")

    def test_get_err_str_styles(self):
        assert get_err_str(0.10) == "$\\pm$0.10"
        assert get_err_str(0.10, style="pm_unicode") == "+/-0.10"
        assert get_err_str(0.10, style="bracket") == "(0.10)"
        assert get_err_str(None) == ""
        with pytest.raises(ValueError, match="style must be"):
            get_err_str(0.1, style="other")

    def test_get_with_err_str(self):
        assert get_with_err_str(2.0, 0.1) == "2.00$\\pm$0.10"
        assert get_with_err_str(2.0, None, format=".1f") == "2.0"


class TestPosterior:
    def test_get_ans_posterior_recovers_beta(self):
        rng = np.random.default_rng(12)
        n = 200
        X = np.column_stack([rng.uniform(0, 10, n), np.ones(n)])
        y = X @ np.array([2.0, 1.0]) + 0.1 * rng.normal(size=n)

        beta, Sigma = get_ans_posterior(X, y)
        assert np.allclose(beta, [2.0, 1.0], atol=0.1)
        assert Sigma.shape == (2, 2)

    def test_get_ans_posterior_with_err(self):
        rng = np.random.default_rng(13)
        n = 200
        X = np.column_stack([rng.uniform(0, 10, n), np.ones(n)])
        y_err = np.full(n, 0.1)
        y = X @ np.array([2.0, 1.0]) + 0.1 * rng.normal(size=n)

        beta, _ = get_ans_posterior(X, y, y_err=y_err)
        assert np.allclose(beta, [2.0, 1.0], atol=0.1)

    def test_maximum_likelihood(self):
        rng = np.random.default_rng(14)
        n = 200
        x = rng.uniform(0, 10, n)
        x_err = np.full(n, 0.05)
        y_err = np.full(n, 0.05)
        y = 2 * x + 1 + 0.05 * rng.normal(size=n)

        soln = maximum_likelihood(x, y, x_err, y_err)
        k, b, sig_int = soln.x
        assert np.isclose(k, 2.0, atol=0.1)
        assert np.isclose(b, 1.0, atol=0.1)
        assert sig_int < 0.2

    def test_mcmc_posterior(self):
        rng = np.random.default_rng(15)
        n = 100
        x = rng.uniform(0, 10, n)
        x_err = np.full(n, 0.05)
        y_err = np.full(n, 0.05)
        y = 2 * x + 1 + 0.05 * rng.normal(size=n)

        sampler = mcmc_posterior(
            x,
            y,
            x_err,
            y_err,
            k_range=(1, 3),
            b_range=(0, 2),
            sig_int_range=(0, 0.5),
            emcee_kwargs={"nwalkers": 8, "steps": 400, "progress": False},
        )
        chain = sampler.get_chain()
        assert chain.shape == (400, 8, 3)
        k_mean = chain[200:, :, 0].mean()
        assert 1.5 < k_mean < 2.5

    def test_mcmc_default_kwargs(self):
        rng = np.random.default_rng(17)
        n = 30
        x = rng.uniform(0, 10, n)
        x_err = np.full(n, 0.05)
        y_err = np.full(n, 0.05)
        y = 2 * x + 1

        sampler = mcmc_posterior(
            x, y, x_err, y_err, k_range=(1, 3), b_range=(0, 2), sig_int_range=(0, 0.5)
        )
        assert sampler.get_chain().shape[2] == 3


class TestSeeding:
    def test_get_OLS_bs_random_state_reproducible(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=30)
        y = 2 * x + 1 + rng.normal(0, 0.1, size=30)

        res1 = get_OLS_bs(x, y, bs_times=20, random_state=0)
        res2 = get_OLS_bs(x, y, bs_times=20, random_state=0)
        assert res1["k"] == res2["k"]
        assert res1["b"] == res2["b"]
        assert res1["std"] == res2["std"]

    def test_mcmc_posterior_random_state_reproducible(self):
        # emcee's moves still draw from the global np.random stream, so the
        # global stream is seeded as well to make the chains comparable;
        # random_state itself seeds the walker start points
        rng = np.random.default_rng(22)
        x = rng.normal(size=20)
        y = 2 * x + 1 + rng.normal(0, 0.1, size=20)
        x_err = np.full(20, 0.1)
        y_err = np.full(20, 0.1)
        emcee_kwargs = {"nwalkers": 8, "steps": 50, "progress": False}

        state = np.random.get_state()
        np.random.seed(0)
        s1 = mcmc_posterior(
            x,
            y,
            x_err,
            y_err,
            k_range=(-10, 10),
            b_range=(-10, 10),
            sig_int_range=(0, 1),
            emcee_kwargs=dict(emcee_kwargs),
            random_state=0,
        )
        np.random.seed(0)
        s2 = mcmc_posterior(
            x,
            y,
            x_err,
            y_err,
            k_range=(-10, 10),
            b_range=(-10, 10),
            sig_int_range=(0, 1),
            emcee_kwargs=dict(emcee_kwargs),
            random_state=0,
        )
        np.random.set_state(state)
        np.testing.assert_array_equal(s1.flatchain, s2.flatchain)


class TestPackageLayout:
    def test_init_has_no_reexports(self):
        public = {name for name in dir(lm) if not name.startswith("_")}
        assert public <= {"model", "posterior", "regression"}
        assert not hasattr(lm, "get_ODR")

    def test_optional_parameters_are_keyword_only(self):
        x, y = make_line(n=20)
        with pytest.raises(TypeError):
            get_ODR(x, y, None, None)
        with pytest.raises(TypeError):
            get_OLS(x, y, True)
        with pytest.raises(TypeError):
            xy2logxy(x, y, x, y, True)
        with pytest.raises(TypeError):
            get_err_str(0.1, "bracket")
        with pytest.raises(TypeError):
            get_with_err_str(1.0, 0.1, ".1f")
        with pytest.raises(TypeError):
            get_ans_posterior(np.ones((20, 2)), y, np.ones(20))

    def test_get_ODR_zero_errors_and_results_key(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(0, 10, 50)
        y = 2 * x + 1 + 0.1 * rng.normal(size=50)
        res = get_ODR(x, y, x_err=np.zeros(50), y_err=np.zeros(50))
        assert np.isfinite(res["k"][0])
        assert np.isfinite(res["k"][1])
        assert res["results"].beta[0] == res["k"][0]

    def test_empty_after_remove_bad_raises(self):
        with pytest.raises(ValueError, match="empty after removing bad values"):
            get_OLS(np.array([np.nan, np.nan, np.nan]), np.arange(3.0))
