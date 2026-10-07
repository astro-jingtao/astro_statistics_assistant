import numpy as np
import pytest
from scipy.stats import binned_statistic, binned_statistic_2d

from asa.binning_methods import (bin_1d, binned_statistic_2d_robust,
                                 binned_statistic_robust, get_epdf,
                                 get_epdf_func, get_stat_method)
from asa.utils import flag_bad
from asa.weighted_statistic import (mean, median, quantile, std, std_mean,
                                    std_median)


class TestGetStatMethod:

    def test_mean(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method('mean')(x, w) == mean(x, w)

    def test_median(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method('median')(x, w) == median(x, w)

    def test_std(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method('std')(x, w) == std(x, w, ddof=1)

    def test_std_mean(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method('std_mean')(x, w) == std_mean(x, w, ddof=1)

    def test_std_median(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method('std_median')(x, w) == std_median(
            x, w, bandwidth='silverman')

    def test_q(self):
        x = np.random.normal(size=100)
        w = np.random.uniform(size=100)
        assert get_stat_method('q:0.1')(x, w) == quantile(x, w, q=0.1)
        assert get_stat_method('q:0.5')(x, w) == quantile(x, w, q=0.5)
        assert get_stat_method('q:0.9')(x, w) == quantile(x, w, q=0.9)


class TestBinMethod:

    def test_bin1d(self):
        x = np.random.normal(size=100)
        y = 3 * x + np.random.normal(size=100)
        w = np.random.uniform(size=100)

        center, edges, bin_index, statistic = bin_1d(x,
                                                     y,
                                                     weights=w,
                                                     x_statistic=[
                                                         'mean', 'median',
                                                         'std', 'std_mean',
                                                         'std_median', 'q:0.3',
                                                         'q:0.7'
                                                     ],
                                                     y_statistic=[
                                                         'mean', 'median',
                                                         'std', 'std_mean',
                                                         'std_median', 'q:0.3',
                                                         'q:0.7'
                                                     ],
                                                     range=(-3, 3))

        edges_true = np.linspace(-3, 3, 11)

        assert np.array_equal(center, 0.5 * (edges_true[1:] + edges_true[:-1]))
        assert np.array_equal(edges, edges_true)

        assert np.array_equal(bin_index, np.digitize(x, edges))

        is_bin_6 = bin_index == 6
        assert np.array_equal(
            statistic['x_mean'][5],
            get_stat_method('mean')(x[is_bin_6], w[is_bin_6]))
        assert np.array_equal(
            statistic['x_median'][5],
            get_stat_method('median')(x[is_bin_6], w[is_bin_6]))
        assert np.array_equal(statistic['x_std'][5],
                              get_stat_method('std')(x[is_bin_6], w[is_bin_6]))
        assert np.array_equal(
            statistic['x_std_mean'][5],
            get_stat_method('std_mean')(x[is_bin_6], w[is_bin_6]))

        assert np.array_equal(np.isnan(statistic['x_median']),
                              np.isnan(statistic['x_std_median']))
        assert np.array_equal(np.isnan(statistic['y_median']),
                              np.isnan(statistic['y_std_median']))

    def test_bin1d_nan_inf(self):
        x = np.random.normal(size=100)
        x[20] = np.nan
        x[40] = np.inf
        y = 3 * x + np.random.normal(size=100)
        y[10] = np.nan
        y[30] = np.inf
        w = np.random.uniform(size=100)

        bin_1d(x,
               y,
               weights=w,
               x_statistic=[
                   'mean', 'median', 'std', 'std_mean', 'std_median', 'q:0.3',
                   'q:0.7'
               ],
               y_statistic=[
                   'mean', 'median', 'std', 'std_mean', 'std_median', 'q:0.3',
                   'q:0.7'
               ],
               range=(-3, 3))

    def test_binned_statistic_robust(self):

        # 1d
        x = np.random.normal(size=100)
        y = x + np.random.normal(size=100)

        statistic_res, bin_edges_res, binnumber_res = binned_statistic(
            x, y, statistic='mean', bins=10, range=(-3, 3))

        statistic_rb, bin_edges_rb, binnumber_rb = binned_statistic_robust(
            x, y, statistic='mean', bins=10, range=(-3, 3))

        assert np.array_equal(statistic_res, statistic_rb, equal_nan=True)
        assert np.array_equal(bin_edges_res, bin_edges_rb)
        assert np.array_equal(binnumber_res, binnumber_rb)

        _x = x.copy()
        _y = y.copy()

        _x[10:14] = np.nan
        _y[80:84] = np.inf

        is_bad = flag_bad(_x) | flag_bad(_y)

        statistic_rb, bin_edges_rb, binnumber_rb = binned_statistic_robust(
            _x, _y, statistic='mean', bins=10, range=(-3, 3))

        assert np.array_equal(binnumber_rb[~is_bad], binnumber_res[~is_bad])
        assert np.allclose(binnumber_rb[is_bad], -1)
        assert np.array_equal(bin_edges_res, bin_edges_rb)

        # 2d
        x = np.random.normal(size=100)
        y = np.random.normal(size=100)
        z = x**2 + y**2 + np.random.normal(size=100)

        statistic_res, x_edge_res, y_edge_res, binnumber_res = binned_statistic_2d(
            x,
            y,
            z,
            statistic='mean',
            bins=10,
            range=[(-3, 3), (-3, 3)],
            expand_binnumbers=True)

        statistic_rb, x_edge_rb, y_edge_rb, binnumber_rb = binned_statistic_2d_robust(
            x, y, z, statistic='mean', bins=10, range=[(-3, 3), (-3, 3)])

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
            _x, _y, _z, statistic='mean', bins=10, range=[(-3, 3), (-3, 3)])

        assert np.array_equal(binnumber_rb[0][~is_bad],
                              binnumber_res[0][~is_bad])
        assert np.array_equal(binnumber_rb[1][~is_bad],
                              binnumber_res[1][~is_bad])
        assert np.allclose(binnumber_rb[0][is_bad], -1)
        assert np.allclose(binnumber_rb[1][is_bad], -1)
        assert np.array_equal(x_edge_res, x_edge_rb)
        assert np.array_equal(y_edge_res, y_edge_rb)


class TestGetEPDF:

    def test_basic(self):
        x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        centers, N, lower, upper, edges, d_bin = get_epdf(x,
                                                          range=(0, 10),
                                                          interval='root-n')
        assert np.array_equal(
            centers, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5])
        assert np.array_equal(N, [1] * 10)
        assert np.array_equal(lower, [0] * 10)
        assert np.array_equal(upper, [2] * 10)
        assert np.array_equal(edges, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        assert np.array_equal(d_bin, [1] * 10)



_bins = [10, 20, 30]
_ranges = [(-3, 3), (-2, 2), (-1, 1), None]
_weights = [None, np.random.uniform(size=100)]
_all_combinations = [(b, r, w) for b in _bins for r in _ranges
                    for w in _weights]

class TestGetEPDFFunc:
    @pytest.mark.parametrize('bins, range, weights', _all_combinations)
    def test_get_epdf_func_basic(self, bins, range, weights):
        x = np.random.randn(100)
        f = get_epdf_func(x, bins=bins, range=range, weights=weights)
        assert callable(f)
        assert len(f(np.linspace(-3, 3, 10))) == 10

        pdf, bin_edges = np.histogram(x,
                                      bins=bins,
                                      range=range,
                                      weights=weights,
                                      density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        assert np.allclose(f(bin_centers), pdf, atol=1e-10)


class TestBin1dMore:

    def test_string_statistics_normalised(self):
        x = np.random.normal(size=100)
        y = np.random.normal(size=100)

        _, _, _, stat_str = bin_1d(x, y, x_statistic='mean',
                                   y_statistic='median', bins=5)
        assert 'x_mean' in stat_str and 'y_median' in stat_str

        _, _, _, stat_default = bin_1d(x, y, x_statistic=None, bins=5)
        assert 'y_mean' in stat_default and 'x_mean' not in stat_default

    def test_quantile_bins_fallback(self, capsys):
        # duplicated x values collapse quantile edges -> falls back to
        # a plain bin count with a warning
        x = np.array([1.0] * 50 + [2.0] * 50)
        y = np.arange(100, dtype=float)
        x_center, edges, _, stat = bin_1d(x, y, bins=10, quantile=True)
        assert 'quantile bins have non-unique values' in capsys.readouterr(
        ).out
        assert len(edges) == 11


class TestGetEpdfFunc:

    def test_return_data(self):
        x = np.random.normal(size=200)
        f, bin_centers_ext, pdf_ext = get_epdf_func(x, bins=10,
                                                    return_data=True)
        assert len(bin_centers_ext) == 12
        assert len(pdf_ext) == 12
        assert pdf_ext[0] == 0 and pdf_ext[-1] == 0
