import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest

from asa.Bcorner import corner, hist2d, quantile


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def make_samples(n=500, ndim=2, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, ndim))


class TestQuantile:

    def test_quantile_basic(self):
        x = np.random.normal(size=1000)
        assert np.isclose(quantile(x, 0.5)[0], np.median(x))
        assert quantile(list(x), 0.5)[0] == quantile(x, 0.5)[0]
        assert np.isnan(quantile([], 0.5)[0])

    def test_quantile_weight(self):

        x = [1, 2, 3]
        w = [1, 1, 1]
        assert quantile(x, 0.5, w)[0] == quantile(x, 0.5)[0]

        # This test would be used when we use np.percentile in weighted quantile
        # x = [1, 2, 3, 4]
        # w = [1, 2, 1, 1]
        # assert quantile(x, 0.5, w)[0] == np.percentile([1, 2, 2, 3, 4], 50)

    def test_quantile_multiple(self):
        x = np.arange(101, dtype=float)
        out = quantile(x, [0.16, 0.5, 0.84])
        assert np.allclose(out, [16, 50, 84])
        # too few points for a trustworthy estimate
        out = quantile([1.0, 2.0], 0.5, N_min=3)
        assert np.isnan(out[0])


class TestCorner:

    def test_basic(self):
        fig = corner(make_samples())
        assert fig is not None

    def test_1d(self):
        fig = corner(make_samples(ndim=1))
        assert fig is not None

    def test_1d_on_provided_fig(self):
        # K == 1 with a provided fig previously crashed: the axes were
        # reshaped to (1, 1) but the K == 1 special case assigned the whole
        # array to ax.
        fig, _ = plt.subplots()
        corner(make_samples(ndim=1, seed=7), fig=fig)
        ax = fig.axes[0]
        # the step histogram (histtype='step') lands in ax.patches
        assert len(ax.patches) > 0
        assert ax.get_xlim() != (0.0, 1.0)

    def test_3d_with_all_the_trimmings(self):
        fig = corner(make_samples(ndim=3, seed=1),
                     bins=15,
                     range=[(-3, 3), 0.999, (-3, 3)],
                     weights=None,
                     color='C0',
                     smooth=1.0,
                     smooth1d=1.0,
                     labels=['a', 'b', 'c'],
                     label_kwargs={'fontsize': 8},
                     show_titles=True,
                     title_fmt='.3f',
                     title_kwargs={'fontsize': 8},
                     truths=[0.1, None, -0.2],
                     truth_color='C1',
                     scale_hist=True,
                     quantiles=[0.16, 0.5, 0.84],
                     verbose=True,
                     max_n_ticks=4,
                     top_ticks=True,
                     use_math_text=True,
                     reverse=True,
                     hist_bin_factor=2,
                     hist_kwargs={'lw': 1.5})
        assert fig is not None

    def test_kde_smoothing(self):
        fig = corner(make_samples(seed=2),
                     kde_smooth=True,
                     kde_smooth1d=True,
                     plot_datapoints=False,
                     plot_density=False,
                     plot_contours=True)
        assert fig is not None

    def test_contour_variants(self):
        for kwargs in [dict(levels=[0.2, 0.6], fill_contours=True),
                       dict(no_fill_contours=True),
                       dict(plot_density=False, plot_contours=False),
                       dict(contour_kwargs={'linestyles': 'dashed'},
                            contourf_kwargs={'alpha': 0.5},
                            data_kwargs={'ms': 1},
                            pcolor_kwargs={'rasterized': True})]:
            fig = corner(make_samples(seed=3), quiet=True, **kwargs)
            assert fig is not None

    def test_1d_hist_only(self):
        fig = corner(make_samples(ndim=1, seed=4), bins=20)
        assert fig is not None

    def test_overplot_on_existing_corner_figure(self):
        fig = corner(make_samples(seed=5))
        fig2 = corner(make_samples(seed=6), fig=fig, color='C2')
        assert fig2 is fig

    def test_smooth_confict_corner(self):
        with pytest.raises(ValueError) as excinfo:
            corner(np.random.normal(size=(1000, 2)),
                   smooth1d=1,
                   kde_smooth1d=True)
        assert str(
            excinfo.value) == "kde_smooth1d and smooth1d cannot be set at the same time"


class TestCornerInputValidation:

    def test_flat_1d_samples(self):
        fig = corner(np.random.default_rng(9).normal(size=400))
        assert fig is not None

    def test_weights(self):
        samples = make_samples(seed=10)
        w = np.random.default_rng(11).uniform(0.5, 1.5, size=samples.shape[0])
        fig = corner(samples, weights=w)
        assert fig is not None

        with pytest.raises(ValueError, match='Weights must be 1-D'):
            corner(samples, weights=np.ones((len(samples), 2)))
        with pytest.raises(ValueError, match='weights must match'):
            corner(samples, weights=np.ones(7))

    def test_deprecated_extents(self):
        samples = make_samples(seed=12)
        fig = corner(samples, extents=[(-3, 3), (-3, 3)])
        assert fig is not None

    def test_range_auto(self):
        fig = corner(make_samples(seed=13), range='auto')
        assert fig is not None

    def test_constant_column_raises(self):
        samples = make_samples(seed=14)
        samples[:, 1] = 5.0
        with pytest.raises(ValueError, match='no dynamic range'):
            corner(samples)

    def test_range_dimension_mismatch(self):
        with pytest.raises(ValueError, match='Dimension mismatch'):
            corner(make_samples(seed=15), range=[(-3, 3), (-3, 3), (-3, 3)])

    def test_bins_and_hist_bin_factor_as_lists(self):
        fig = corner(make_samples(seed=16), bins=[10, 20],
                     hist_bin_factor=[1, 2])
        assert fig is not None

        with pytest.raises(ValueError, match='mismatch between bins'):
            corner(make_samples(seed=17), bins=[10, 20, 30])

        with pytest.raises(ValueError, match='hist_bin_factor'):
            corner(make_samples(seed=18), hist_bin_factor=[1, 2, 3])

    def test_kde_smooth1d_only(self):
        fig = corner(make_samples(seed=19), kde_smooth1d=True)
        assert fig is not None


class TestHist2d:

    def test_smooth_confict(self):
        # should rasie error

        with pytest.raises(ValueError) as excinfo:
            hist2d(np.random.normal(size=1000),
                   np.random.normal(size=1000),
                   smooth=1,
                   kde_smooth=True)
        assert str(
            excinfo.value) == "kde_smooth and smooth cannot be set at the same time"

    def test_basic_variants(self, ):
        rng = np.random.default_rng(7)
        x = rng.normal(size=500)
        y = rng.normal(size=500)
        for kwargs in [dict(),
                       dict(levels=[0.3, 0.7]),
                       dict(kde_smooth=True),
                       dict(smooth=1.0),
                       dict(plot_datapoints=False),
                       dict(plot_density=False),
                       dict(plot_contours=False),
                       dict(no_fill_contours=True),
                       dict(fill_contours=True),
                       dict(quiet=True)]:
            _, ax = plt.subplots()
            hist2d(x, y, ax=ax, **kwargs)

    def test_hist2d_ax_default(self):
        rng = np.random.default_rng(8)
        hist2d(rng.normal(size=200), rng.normal(size=200))
        assert plt.gca().has_data()
