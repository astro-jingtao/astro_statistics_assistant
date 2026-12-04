import numpy as np
import pytest
from statsmodels.stats.weightstats import DescrStatsW

from asa.utils import broadcast_arrays
from asa.weighted_statistic import (
    get_effect_sample_size,
    mean,
    median,
    quantile,
    std,
    std_mean,
    std_median,
    std_std,
)

_rng = np.random.default_rng(0)
_X = _rng.normal(size=(10, 100))
_W = _rng.uniform(0.5, 1.5, size=(10, 100))


def _reference_weighted_quantile(x, w, q):
    """Frozen copy of the cumulative-weight interpolation the package has
    always used for weighted quantiles (the parity oracle of quantile())."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    q = np.atleast_1d(np.asarray(q, dtype=float))
    idx = np.argsort(x)
    cdf = np.cumsum(w[idx])[:-1]
    cdf = np.append(0.0, cdf / cdf[-1])
    return np.interp(q, cdf, x[idx])


class TestWeightedStatistic:
    def test_effect_sample_size(self):
        w = np.ones(100)
        assert get_effect_sample_size(w) == 100
        # constant weights c: N_eff = n whatever c
        assert np.isclose(get_effect_sample_size(np.full(100, 3.7)), 100)

    def test_shape(self):
        x = _rng.normal(size=100)
        w = _rng.uniform(size=100)

        assert median(x, w=w).shape == ()
        assert median(x).shape == ()

        assert mean(x, w=w).shape == ()
        assert mean(x).shape == ()

        assert std(x, w=w).shape == ()
        assert std(x).shape == ()

        assert std_mean(x, w=w).shape == ()
        assert std_mean(x).shape == ()

        assert std_median(x, w=w).shape == ()
        assert std_median(x).shape == ()

        assert quantile(x, w=w).shape == ()
        assert quantile(x).shape == ()

    def test_res(self):
        x = _rng.normal(size=100)
        w = _rng.uniform(size=100)

        assert mean(x) == np.mean(x)
        assert median(x) == np.median(x)
        assert std(x) == np.std(x)
        assert std_mean(x) == np.std(x) / np.sqrt(len(x))

        ds = DescrStatsW(x, weights=w)
        assert np.isclose(mean(x, w=w), ds.mean)

        assert np.isclose(std(x, ddof=1), np.std(x, ddof=1))
        assert np.isclose(std(x), std(x, w=np.ones_like(x)))
        assert np.isclose(std(x, ddof=1), std(x, w=np.ones_like(x), ddof=1))
        assert np.isclose(std(x, ddof=1), std(x, w=np.ones_like(x) * 2, ddof=1))

        assert np.isclose(std_mean(x), std_mean(x, w=np.ones_like(x)))
        assert np.isclose(std_mean(x, ddof=1), std_mean(x, w=np.ones_like(x), ddof=1))
        assert np.isclose(std_mean(x, ddof=1), std_mean(x, w=np.ones_like(x) * 2, ddof=1))

        assert np.isclose(std_median(x), std_median(x, w=np.ones_like(x)))
        assert np.isclose(std_median(x), std_median(x, w=np.ones_like(x) * 2))

    def test_list_input(self):
        # every weighted statistic accepts array-like input, like mean / std
        x = [1.0, 2.0, 3.0, 4.0]
        w = [1.0, 1.0, 1.0, 1.0]
        assert np.isclose(std_mean(x), std_mean(np.asarray(x)))
        assert np.isclose(std_median(x), std_median(np.asarray(x)))
        assert np.isclose(std_std(x), std_std(np.asarray(x)))
        assert quantile(x, q=0.5) == 2.5
        assert median(x, w=w) == 2.5

    def test_optional_parameters_are_keyword_only(self):
        x = np.arange(10, dtype=float)
        with pytest.raises(TypeError):
            mean(x, np.ones(10))
        with pytest.raises(TypeError):
            std(x, np.ones(10), 1)
        with pytest.raises(TypeError):
            quantile(x, 0.5)


class TestStdStd:
    def test_formula(self):
        # SE(s) = s / 2 * sqrt(2 / (N - ddof)): the textbook s / sqrt(2 N) at
        # ddof=0, s / 2 * sqrt(2 / (N - 1)) at ddof=1
        x = np.random.default_rng(0).normal(size=100)
        assert np.isclose(std_std(x), std(x) / np.sqrt(2 * 100))
        assert np.isclose(std_std(x, ddof=1), std(x, ddof=1) / 2 * np.sqrt(2 / 99))
        assert np.isfinite(std_std(x, ddof=0))

    def test_nan_when_no_degrees_of_freedom(self):
        x = np.random.default_rng(1).normal(size=10)
        assert np.isnan(std_std(x, ddof=10))
        assert np.isnan(std_std(x, ddof=11))
        # weights with N_eff = 144 / 18 = 8: ddof=7 still fine, ddof=8 not
        w = np.array([3.0] + [1.0] * 9)
        assert get_effect_sample_size(w) == 8.0
        assert np.isfinite(std_std(x, w=w, ddof=7))
        assert np.isnan(std_std(x, w=w, ddof=8))

    def test_axis(self):
        est = std_std(_X, ddof=1, axis=1)
        assert est.shape == (10,)
        np.testing.assert_allclose(est, _X.std(axis=1, ddof=1) / 2 * np.sqrt(2 / 99))


class TestStdMedian:
    def test_scale_invariant_default_bandwidth(self):
        # the KDE bandwidth defaults to Silverman's rule: the estimate scales
        # with the data (a fixed bandwidth would not)
        x = _rng.normal(size=200)
        assert np.isclose(std_median(3 + 1e6 * x), 1e6 * std_median(x), rtol=1e-6)

    def test_empty_and_constant_weights(self):
        assert np.isnan(std_median([]))
        assert np.isclose(std_median(_X[0]), std_median(_X[0], w=np.full(100, 2.5)))


class TestQuantile:
    def test_shapes(self):
        x = np.arange(101, dtype=float)
        assert quantile(x).shape == ()
        assert quantile(x, q=0.16).shape == ()
        assert quantile(x, q=[0.16, 0.5]).shape == (2,)
        assert quantile(x, q=[[0.1, 0.2], [0.3, 0.4]]).shape == (2, 2)

    def test_unweighted_is_numpy_percentile(self):
        x = np.random.default_rng(2).normal(size=257)
        for q in [0, 0.01, 0.16, 0.5, 0.84, 0.99, 1]:
            assert np.isclose(quantile(x, q=q), np.percentile(x, 100 * q))
        q = np.linspace(0, 1, 21)
        np.testing.assert_allclose(quantile(x, q=q), np.percentile(x, 100 * q))
        # a sample with ties
        x = [1.0, 1.0, 2.0, 2.0, 3.0, 4.0]
        np.testing.assert_allclose(quantile(x, q=q), np.percentile(x, 100 * q))

    def test_unit_weights_match_unweighted(self):
        x = np.random.default_rng(3).normal(size=257)
        q = [0, 0.01, 0.16, 0.5, 0.84, 0.99, 1]
        np.testing.assert_allclose(
            quantile(x, w=np.ones(257), q=q), np.percentile(x, 100 * np.array(q))
        )
        np.testing.assert_allclose(
            quantile(x, w=np.full(257, 3.3), q=q), np.percentile(x, 100 * np.array(q))
        )

    @pytest.mark.parametrize("seed", range(5))
    def test_weighted_matches_former_bcorner_estimator(self, seed):
        rng = np.random.default_rng(seed)
        n = rng.integers(3, 400)
        x = rng.normal(size=n)
        w = rng.uniform(0.0, 2.0, size=n)
        q = [0.0, 0.05, 0.16, 0.5, 0.84, 0.95, 1.0]
        np.testing.assert_allclose(quantile(x, w=w, q=q), _reference_weighted_quantile(x, w, q))
        assert np.isclose(quantile(x, w=w), _reference_weighted_quantile(x, w, 0.5)[0])
        # shuffled input order: the estimator sorts by x
        perm = rng.permutation(n)
        np.testing.assert_allclose(
            quantile(x[perm], w=w[perm], q=q), _reference_weighted_quantile(x, w, q)
        )

    def test_endpoints_and_monotone(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=100)
        w = rng.uniform(0.1, 1.0, size=100)
        q = np.linspace(0, 1, 201)
        out = quantile(x, w=w, q=q)
        idx = np.argsort(x)
        assert out[0] == x[idx][0]
        assert out[-1] == x[idx][-1]
        assert np.all(np.diff(out) >= 0)
        assert np.all((out >= x.min()) & (out <= x.max()))

    def test_bad_samples_dropped(self):
        x = np.array([1.0, np.nan, 3.0, 5.0, np.inf, 7.0])
        # unweighted: NaN/inf values are ignored
        assert quantile(x, q=0.5) == 4.0
        # weighted: the sample with a bad weight is dropped with its value,
        # a bad value with its weight (the median of the clean {1, 3, 7})
        w = np.array([1.0, 1.0, 1.0, np.nan, 1.0, 1.0])
        assert quantile(x, w=w, q=0.5) == 3.0
        w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, np.inf])
        assert quantile(x, w=w, q=0.5) == 3.0
        # median follows the same rule
        assert median(x, w=np.ones(6)) == 4.0
        assert np.isnan(median([np.nan, np.inf], w=[1.0, 1.0]))

    def test_too_few_samples(self):
        assert np.isnan(quantile([], q=0.5))
        assert np.isnan(quantile([1.0, 2.0], q=0.5, N_min=3))
        assert np.isnan(quantile([1.0, np.nan], q=0.5))
        # a single sample is its own median but not a default-N_min quantile
        assert np.isnan(quantile([7.0], q=0.5))
        assert quantile([7.0], q=0.5, N_min=1) == 7.0
        assert median([7.0], w=[2.0]) == 7.0
        # every requested level gets NaN
        out = quantile([1.0], q=[0.1, 0.9], N_min=2)
        assert out.shape == (2,)
        assert np.isnan(out).all()

    def test_zero_weights(self):
        # a zero weight removes its sample (the median of {1, 3, 4} is 3);
        # all-zero weights give NaN
        x = np.array([1.0, 2.0, 3.0, 4.0])
        assert quantile(x, w=[0.0, 1.0, 1.0, 0.0], q=0.5) == 3.0
        assert quantile(x, w=[1.0, 1.0, 0.0, 0.0], q=0.5) == 2.0
        assert np.isnan(quantile(x, w=[0.0, 0.0, 0.0, 0.0], q=0.5))

    def test_validation(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            quantile(np.arange(10.0), q=1.5)
        with pytest.raises(ValueError, match="between 0 and 1"):
            quantile(np.arange(10.0), q=[0.5, -0.1])
        with pytest.raises(ValueError, match="non-negative"):
            quantile(np.arange(10.0), w=-np.ones(10), q=0.5)


class TestAxis:
    def test_get_effect_sample_size(self):
        w = np.random.uniform(size=(10, 100))
        _n_axis = get_effect_sample_size(w, axis=1)

        assert _n_axis.shape == (10,)
        for i in range(10):
            assert np.isclose(get_effect_sample_size(w[i]), _n_axis[i])

    def test_mean(self):
        _m_axis = mean(_X, w=_W, axis=1)
        for i in range(10):
            assert np.isclose(mean(_X[i], w=_W[i]), _m_axis[i])

        # broadcasting multi x single w (the weight follows the reduced axis)
        _m_axis = mean(_X, w=_W[0], axis=1)
        for i in range(10):
            assert np.isclose(mean(_X[i], w=_W[0]), _m_axis[i])

        # broadcasting single x multi w
        _m_axis = mean(_X[0], w=_W, axis=1)
        for i in range(10):
            assert np.isclose(mean(_X[0], w=_W[i]), _m_axis[i])

    def test_std(self):
        _s_axis = std(_X, w=_W, axis=1)
        for i in range(10):
            assert np.isclose(std(_X[i], w=_W[i]), _s_axis[i])

        # broadcasting multi x single w
        _s_axis = std(_X, w=_W[0], axis=1)
        for i in range(10):
            assert np.isclose(std(_X[i], w=_W[0]), _s_axis[i])

        # broadcasting single x multi w
        _s_axis = std(_X[0], w=_W, axis=1)
        for i in range(10):
            assert np.isclose(std(_X[0], w=_W[i]), _s_axis[i])

        # ddof > N
        _s_axis_all_nan = std(_X, w=_W, axis=1, ddof=100)
        assert _s_axis_all_nan.shape == (10,)
        assert np.isnan(_s_axis_all_nan).all()

    @pytest.mark.parametrize("name", ["median", "std_mean", "std_median", "std_std", "quantile"])
    def test_every_statistic_along_both_axes(self, name):
        funcs = {
            "median": median,
            "std_mean": std_mean,
            "std_median": std_median,
            "std_std": std_std,
            "quantile": lambda x, w, axis: quantile(x, w=w, q=0.3, axis=axis),
        }

        def call(x, w, axis):
            if name == "quantile":
                return funcs[name](x, w, axis)
            return funcs[name](x, w=w, axis=axis)

        for axis in (0, 1):
            along = call(_X, _W, axis)
            assert along.shape == (_X.shape[1 - axis],)
            for i in range(_X.shape[1 - axis]):
                row = _X[i] if axis == 1 else _X[:, i]
                w_row = _W[i] if axis == 1 else _W[:, i]
                np.testing.assert_allclose(along[i], call(row, w_row, None))

    def test_shared_weights_follow_the_reduced_axis(self):
        # a 1-D weight of the reduced-axis length serves every slice
        w = _W[0]
        np.testing.assert_allclose(std(_X, w=w, axis=1), std(_X, w=np.tile(w, (10, 1)), axis=1))
        np.testing.assert_allclose(
            median(_X, w=w, axis=1), median(_X, w=np.tile(w, (10, 1)), axis=1)
        )

    def test_quantile_axis(self):
        q = [0.16, 0.5, 0.84]
        out = quantile(_X, w=_W, q=q, axis=1)
        assert out.shape == (3, 10)
        for i in range(10):
            np.testing.assert_allclose(out[:, i], quantile(_X[i], w=_W[i], q=q))
        out_scalar = quantile(_X, w=_W, q=0.5, axis=1)
        assert out_scalar.shape == (10,)
        np.testing.assert_allclose(out_scalar, out[1])

    def test_3d_tail_shape(self):
        x = _rng.normal(size=(7, 2, 3))
        w = _rng.uniform(size=(7, 2, 3))
        out = quantile(x, w=w, q=[0.1, 0.9], axis=0)
        assert out.shape == (2, 2, 3)
        for a in range(2):
            for b in range(3):
                np.testing.assert_allclose(
                    out[:, a, b], quantile(x[:, a, b], w=w[:, a, b], q=[0.1, 0.9])
                )
        assert std_median(x, w=w, axis=0).shape == (2, 3)
        assert std_std(x, w=w, axis=0).shape == (2, 3)
        assert median(x, w=w, axis=0).shape == (2, 3)


class TestBroadcastArrays:
    def test_single_array(self):
        arr = np.array([1, 2, 3])
        result = broadcast_arrays(arr)
        assert len(result) == 1
        np.testing.assert_array_equal(result[0], arr)

    def test_two_broadcastable_arrays(self):
        arr1 = np.array([[1, 2, 3], [4, 5, 6]])
        arr2 = np.array([[10], [20]])
        result = broadcast_arrays(arr1, arr2)
        expected_shape = (2, 3)
        assert len(result) == 2
        assert result[0].shape == expected_shape
        assert result[1].shape == expected_shape
        np.testing.assert_array_equal(result[0], [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(result[1], [[10, 10, 10], [20, 20, 20]])

    def test_three_broadcastable_arrays(self):
        arr1 = np.array([[1, 2, 3], [4, 5, 6]])
        arr2 = np.array([[10], [20]])
        arr3 = np.array([[1], [2]])
        result = broadcast_arrays(arr1, arr2, arr3)
        expected_shape = (2, 3)
        assert len(result) == 3
        assert result[0].shape == expected_shape
        assert result[1].shape == expected_shape
        assert result[2].shape == expected_shape
        np.testing.assert_array_equal(result[0], [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(result[1], [[10, 10, 10], [20, 20, 20]])
        np.testing.assert_array_equal(result[2], [[1, 1, 1], [2, 2, 2]])

    def test_zero2two_broadcaste(self):
        arr1 = np.array([[1, 2], [3, 4]])
        arr2 = np.array([[1]])
        result = broadcast_arrays(arr1, arr2)
        expected_shape = (2, 2)
        assert len(result) == 2
        assert result[0].shape == expected_shape
        assert result[1].shape == expected_shape
        np.testing.assert_array_equal(result[0], [[1, 2], [3, 4]])
        np.testing.assert_array_equal(result[1], [[1, 1], [1, 1]])

    def test_empty_input(self):
        result = broadcast_arrays()
        assert result == []

    def test_different_shapes(self):
        arr1 = np.array([[1, 2, 3]])
        arr2 = np.array([[10], [20]])
        arr3 = np.array([[1]])
        result = broadcast_arrays(arr1, arr2, arr3)
        expected_shape = (2, 3)
        assert len(result) == 3
        assert result[0].shape == expected_shape
        assert result[1].shape == expected_shape
        assert result[2].shape == expected_shape
        np.testing.assert_array_equal(result[0], [[1, 2, 3], [1, 2, 3]])
        np.testing.assert_array_equal(result[1], [[10, 10, 10], [20, 20, 20]])
        np.testing.assert_array_equal(result[2], [[1, 1, 1], [1, 1, 1]])
