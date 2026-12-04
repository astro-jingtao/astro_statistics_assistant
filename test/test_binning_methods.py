import logging

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.stats import binned_statistic, binned_statistic_2d

from asa.binning_methods import (
    bin_1d,
    bin_2d,
    binned_statistic_2d_robust,
    binned_statistic_robust,
    contour_levels,
    contour_mass_fractions,
    density_2d,
    get_epdf,
    get_epdf_func,
    get_stat_method,
)
from asa.utils import flag_bad
from asa.weighted_statistic import mean, median, quantile, std, std_mean, std_median


class TestGetStatMethod:
    def test_mean(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method("mean")(x, w=w) == mean(x, w=w)

    def test_median(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method("median")(x, w=w) == median(x, w=w)

    def test_std(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method("std")(x, w=w) == std(x, w=w, ddof=1)

    def test_std_mean(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method("std_mean")(x, w=w) == std_mean(x, w=w, ddof=1)

    def test_std_median(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method("std_median")(x, w=w) == std_median(x, w=w, bandwidth="silverman")

    def test_q(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method("q:0.1")(x, w=w) == quantile(x, w=w, q=0.1)
        assert get_stat_method("q:0.5")(x, w=w) == quantile(x, w=w, q=0.5)
        assert get_stat_method("q:0.9")(x, w=w) == quantile(x, w=w, q=0.9)


class TestBinMethod:
    def test_bin1d(self):
        x = np.random.normal(size=100)
        y = 3 * x + np.random.normal(size=100)
        w = np.random.uniform(size=100)

        center, edges, bin_index, statistic = bin_1d(
            x,
            y,
            weights=w,
            x_statistic=["mean", "median", "std", "std_mean", "std_median", "q:0.3", "q:0.7"],
            y_statistic=["mean", "median", "std", "std_mean", "std_median", "q:0.3", "q:0.7"],
            range=(-3, 3),
        )

        edges_true = np.linspace(-3, 3, 11)

        assert np.array_equal(center, 0.5 * (edges_true[1:] + edges_true[:-1]))
        assert np.array_equal(edges, edges_true)

        assert np.array_equal(bin_index, np.digitize(x, edges))

        is_bin_6 = bin_index == 6
        assert np.array_equal(
            statistic["x_mean"][5], get_stat_method("mean")(x[is_bin_6], w=w[is_bin_6])
        )
        assert np.array_equal(
            statistic["x_median"][5], get_stat_method("median")(x[is_bin_6], w=w[is_bin_6])
        )
        assert np.array_equal(
            statistic["x_std"][5], get_stat_method("std")(x[is_bin_6], w=w[is_bin_6])
        )
        assert np.array_equal(
            statistic["x_std_mean"][5], get_stat_method("std_mean")(x[is_bin_6], w=w[is_bin_6])
        )

        assert np.array_equal(np.isnan(statistic["x_median"]), np.isnan(statistic["x_std_median"]))
        assert np.array_equal(np.isnan(statistic["y_median"]), np.isnan(statistic["y_std_median"]))

    def test_bin1d_nan_inf(self):
        x = np.random.normal(size=100)
        x[20] = np.nan
        x[40] = np.inf
        y = 3 * x + np.random.normal(size=100)
        y[10] = np.nan
        y[30] = np.inf
        w = np.random.uniform(size=100)

        bin_1d(
            x,
            y,
            weights=w,
            x_statistic=["mean", "median", "std", "std_mean", "std_median", "q:0.3", "q:0.7"],
            y_statistic=["mean", "median", "std", "std_mean", "std_median", "q:0.3", "q:0.7"],
            range=(-3, 3),
        )

    def test_bin2d_nan_inf(self):
        # non-finite samples are excluded like in bin_1d (plain scipy raises)
        x = np.array([0.1, 0.2, 0.4, 0.5, np.nan, 0.9, 0.3])
        y = np.array([0.1, 0.2, 0.4, 0.5, 0.5, 0.9, np.nan])
        z = np.array([1.0, 1.0, 2.0, 2.0, 100.0, 3.0, -50.0])
        _X, _Y, Z, x_edges, y_edges = bin_2d(x, y, z, bins=2, range=[[0, 1], [0, 1]])
        assert len(x_edges) == len(y_edges) == 3
        # clean rows: (0.1,0.1,1), (0.2,0.2,1), (0.4,0.4,2) in the lower
        # bin; (0.5,0.5,2) (bin edge) and (0.9,0.9,3) in the upper bin
        assert np.allclose(Z, [[(1 + 1 + 2) / 3, np.nan], [np.nan, 2.5]], equal_nan=True)

    def test_bin2d_clean_data_matches_scipy(self):
        rng = np.random.default_rng(3)
        x, y, z = rng.normal(size=(3, 500))
        _X, _Y, Z, x_edges, y_edges = bin_2d(x, y, z, bins=5, range=[[-3, 3], [-3, 3]])
        S, xe, ye, _ = binned_statistic_2d(x, y, z, bins=5, range=[[-3, 3], [-3, 3]])
        assert np.array_equal(x_edges, xe)
        assert np.array_equal(y_edges, ye)
        assert np.array_equal(Z, S.T, equal_nan=True)

    def test_binned_statistic_robust(self):

        # 1d
        x = np.random.normal(size=100)
        y = x + np.random.normal(size=100)

        statistic_res, bin_edges_res, binnumber_res = binned_statistic(
            x, y, statistic="mean", bins=10, range=(-3, 3)
        )

        statistic_rb, bin_edges_rb, binnumber_rb = binned_statistic_robust(
            x, y, statistic="mean", bins=10, range=(-3, 3)
        )

        assert np.array_equal(statistic_res, statistic_rb, equal_nan=True)
        assert np.array_equal(bin_edges_res, bin_edges_rb)
        assert np.array_equal(binnumber_res, binnumber_rb)

        _x = x.copy()
        _y = y.copy()

        _x[10:14] = np.nan
        _y[80:84] = np.inf

        is_bad = flag_bad(_x) | flag_bad(_y)

        statistic_rb, bin_edges_rb, binnumber_rb = binned_statistic_robust(
            _x, _y, statistic="mean", bins=10, range=(-3, 3)
        )

        assert np.array_equal(binnumber_rb[~is_bad], binnumber_res[~is_bad])
        assert np.allclose(binnumber_rb[is_bad], -1)
        assert np.array_equal(bin_edges_res, bin_edges_rb)

        # 2d
        x = np.random.normal(size=100)
        y = np.random.normal(size=100)
        z = x**2 + y**2 + np.random.normal(size=100)

        statistic_res, x_edge_res, y_edge_res, binnumber_res = binned_statistic_2d(
            x, y, z, statistic="mean", bins=10, range=[(-3, 3), (-3, 3)], expand_binnumbers=True
        )

        statistic_rb, x_edge_rb, y_edge_rb, binnumber_rb = binned_statistic_2d_robust(
            x, y, z, statistic="mean", bins=10, range=[(-3, 3), (-3, 3)]
        )

        assert np.array_equal(statistic_res, statistic_rb, equal_nan=True)
        assert np.array_equal(x_edge_res, x_edge_rb)
        assert np.array_equal(y_edge_res, y_edge_rb)
        assert np.array_equal(binnumber_res, binnumber_rb)

        _x = x.copy()
        _y = y.copy()
        _z = z.copy()

        _x[10:14] = np.nan
        _y[80:84] = np.inf
        _z[50:54] = np.nan

        is_bad = flag_bad(_x) | flag_bad(_y) | flag_bad(_z)

        statistic_rb, x_edge_rb, y_edge_rb, binnumber_rb = binned_statistic_2d_robust(
            _x, _y, _z, statistic="mean", bins=10, range=[(-3, 3), (-3, 3)]
        )

        assert np.array_equal(binnumber_rb[0][~is_bad], binnumber_res[0][~is_bad])
        assert np.array_equal(binnumber_rb[1][~is_bad], binnumber_res[1][~is_bad])
        assert np.allclose(binnumber_rb[0][is_bad], -1)
        assert np.allclose(binnumber_rb[1][is_bad], -1)
        assert np.array_equal(x_edge_res, x_edge_rb)
        assert np.array_equal(y_edge_res, y_edge_rb)


class TestGetEPDF:
    def test_basic(self):
        x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        centers, N, lower, upper, edges, d_bin = get_epdf(x, range=(0, 10), interval="root-n")
        assert np.array_equal(centers, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5])
        assert np.array_equal(N, [1] * 10)
        assert np.array_equal(lower, [0] * 10)
        assert np.array_equal(upper, [2] * 10)
        assert np.array_equal(edges, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        assert np.array_equal(d_bin, [1] * 10)


_bins = [10, 20, 30]
_ranges = [(-3, 3), (-2, 2), (-1, 1), None]
_weights = [None, np.random.uniform(size=100)]
_all_combinations = [(b, r, w) for b in _bins for r in _ranges for w in _weights]


class TestGetEPDFFunc:
    @pytest.mark.parametrize(("bins", "range", "weights"), _all_combinations)
    def test_get_epdf_func_basic(self, bins, range, weights):
        x = np.random.randn(100)
        f = get_epdf_func(x, bins=bins, range=range, weights=weights)
        assert callable(f)
        assert len(f(np.linspace(-3, 3, 10))) == 10

        pdf, bin_edges = np.histogram(x, bins=bins, range=range, weights=weights, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        assert np.allclose(f(bin_centers), pdf, atol=1e-10)


class TestBin1dMore:
    def test_string_statistics_normalised(self):
        x = np.random.normal(size=100)
        y = np.random.normal(size=100)

        _, _, _, stat_str = bin_1d(x, y, x_statistic="mean", y_statistic="median", bins=5)
        assert "x_mean" in stat_str
        assert "y_median" in stat_str

        _, _, _, stat_default = bin_1d(x, y, x_statistic=None, bins=5)
        assert "y_mean" in stat_default
        assert "x_mean" not in stat_default

    def test_quantile_bins_fallback(self, capsys):
        # duplicated x values collapse quantile edges -> falls back to
        # a plain bin count with a warning
        x = np.array([1.0] * 50 + [2.0] * 50)
        y = np.arange(100, dtype=float)
        _x_center, edges, _, _stat = bin_1d(x, y, bins=10, quantile=True)
        assert "quantile bins have non-unique values" in capsys.readouterr().out
        assert len(edges) == 11

    def test_quantile_bins_string_rejected(self):
        # a numpy bin-name string is not a quantile spec
        x = np.linspace(0, 1, 50)
        with pytest.raises(TypeError, match="bins must be an int or an array of quantiles"):
            bin_1d(x, x, bins="auto", quantile=True)


class TestGetEpdfFunc:
    def test_return_data(self):
        x = np.random.normal(size=200)
        _f, bin_centers_ext, pdf_ext = get_epdf_func(x, bins=10, return_data=True)
        assert len(bin_centers_ext) == 12
        assert len(pdf_ext) == 12
        assert pdf_ext[0] == 0
        assert pdf_ext[-1] == 0


class TestBin2dMinData:
    def test_single_sample_bins_are_nan_by_default(self):
        # bins with at most one sample are NaN by default (as in bin_1d);
        # min_data=0 keeps the single-sample bins
        # two points in the lower-left bin, one in the upper-left, two in
        # the upper-right, none in the lower-right (Z is indexed [y, x])
        x = np.array([0.1, 0.2, 0.3, 0.9, 0.95])
        y = np.array([0.1, 0.2, 0.7, 0.9, 0.95])
        z = np.array([1.0, 3.0, 100.0, 9.0, 11.0])
        _X, _Y, Z, _xe, _ye = bin_2d(x, y, z, bins=2, range=[[0, 1], [0, 1]])
        np.testing.assert_allclose(Z, [[2.0, np.nan], [np.nan, 10.0]])
        _X, _Y, Z, _xe, _ye = bin_2d(x, y, z, bins=2, range=[[0, 1], [0, 1]], min_data=0)
        np.testing.assert_allclose(Z, [[2.0, np.nan], [100.0, 10.0]])


class TestDensity2d:
    def test_histogram_mode_matches_numpy(self):
        rng = np.random.default_rng(31)
        x, y = rng.normal(size=(2, 400))
        weights = rng.uniform(0.5, 2.0, 400)
        for w in (None, weights):
            H, x_edges, y_edges = density_2d(
                x, y, bins=[15, 10], range=[[-3, 3], [-2, 2]], weights=w
            )
            H_ref, xe_ref, ye_ref = np.histogram2d(
                x, y, bins=[15, 10], range=[[-3, 3], [-2, 2]], weights=w
            )
            np.testing.assert_array_equal(H, H_ref)
            np.testing.assert_array_equal(x_edges, xe_ref)
            np.testing.assert_array_equal(y_edges, ye_ref)

    def test_auto_range_and_bad_samples(self):
        rng = np.random.default_rng(32)
        x, y = rng.normal(size=(2, 400))
        x[:10] = np.nan
        y[20:30] = np.inf
        w = rng.uniform(0.5, 2.0, 400)
        w[40] = np.nan
        H, x_edges, y_edges = density_2d(x, y, bins=20, weights=w)
        good = ~(flag_bad(x) | flag_bad(y) | flag_bad(w))
        np.testing.assert_allclose(x_edges[[0, -1]], np.percentile(x[good], [1, 99]))
        np.testing.assert_allclose(y_edges[[0, -1]], np.percentile(y[good], [1, 99]))
        np.testing.assert_array_equal(
            H,
            np.histogram2d(
                x[good],
                y[good],
                bins=20,
                range=[np.percentile(x[good], [1, 99]), np.percentile(y[good], [1, 99])],
                weights=w[good],
            )[0],
        )

    def test_kde_and_smooth_modes(self):
        rng = np.random.default_rng(33)
        x, y = rng.normal(size=(2, 300))
        H_hist, x_edges, y_edges = density_2d(x, y, bins=12)
        H_kde, xe, ye = density_2d(x, y, bins=12, kde_smooth=True)
        assert H_kde.shape == H_hist.shape
        assert np.all(H_kde >= 0)
        np.testing.assert_array_equal(xe, x_edges)
        np.testing.assert_array_equal(ye, y_edges)
        # the KDE is a density: integrated over the bins it sums to about 1
        area = np.outer(np.diff(x_edges), np.diff(y_edges))
        assert abs((H_kde * area).sum() - 1) < 0.1
        H_smooth, _xe, _ye = density_2d(x, y, bins=12, smooth=1.0)
        np.testing.assert_allclose(H_smooth, gaussian_filter(H_hist, 1.0))
        np.testing.assert_allclose(H_smooth.sum(), H_hist.sum())

    def test_validation(self):
        x, y = np.arange(10.0), np.arange(10.0)
        with pytest.raises(ValueError, match="cannot be set at the same time"):
            density_2d(x, y, kde_smooth=True, smooth=1.0)
        with pytest.raises(ValueError, match=r"len\(weights\)"):
            density_2d(x, y, weights=np.ones(3))


class TestContourLevels:
    def test_sigma_fractions(self):
        np.testing.assert_allclose(contour_mass_fractions(1), [1 - np.exp(-0.125)])
        np.testing.assert_allclose(
            contour_mass_fractions(3), 1 - np.exp(-0.5 * np.linspace(0.5, 2.5, 3) ** 2)
        )
        np.testing.assert_array_equal(contour_mass_fractions([0.1, 0.7]), [0.1, 0.7])

    def test_levels_are_weighted_quantiles(self):
        rng = np.random.default_rng(34)
        H = rng.uniform(0, 1, size=(20, 20)) ** 3
        fractions = contour_mass_fractions(5)
        V = contour_levels(H, levels=5)
        assert len(V) == 5
        assert np.all(np.diff(V) > 0)
        expected = np.sort(quantile(H.ravel(), w=H.ravel(), q=1 - fractions))
        np.testing.assert_allclose(V, expected)
        # the ascending thresholds pair with the descending fractions: the
        # contour at a threshold encloses about its mass fraction
        for v, f in zip(V, fractions[::-1]):
            enclosed = H[v <= H].sum() / H.sum()
            assert f - 0.02 <= enclosed <= f + 0.05
        assert V[-1] < H.max()

    def test_ties_are_spread_and_logged(self, caplog):
        # a coarse density: the thresholds of the lower levels coincide
        H = np.zeros((10, 10))
        H[:5, :] = 1.0
        H[5:, :] = 3.0
        with caplog.at_level(logging.WARNING):
            V = contour_levels(H, levels=5)
        assert "Too few points" in caplog.text
        assert len(V) == 5
        assert np.all(np.diff(V) > 0)

    def test_no_mass_raises(self):
        with pytest.raises(ValueError, match="no mass"):
            contour_levels(np.zeros((5, 5)))
        with pytest.raises(ValueError, match="no mass"):
            contour_levels(np.full((5, 5), np.nan))
