import numpy as np
import pytest

from asa.loess2d import LOESS2D, loess_2d_map, loess_smooth


def make_plane(n=300, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = rng.uniform(0, 10, n)
    z = 2 * x + y + noise * rng.normal(size=n)
    return x, y, z


class TestLOESS2D:

    def test_exact_on_constant_field(self):
        x, y, _ = make_plane()
        z = np.full_like(x, 5.0)
        out = LOESS2D(x, y, z, 20)(x, y)
        assert np.allclose(out, z, atol=1e-12)

    def test_linear_plane_reproduced_approximately(self):
        # This LOESS is a kernel-weighted local mean, so a sloped plane is
        # reproduced only up to the local-mean bias.
        x, y, z = make_plane(n=500, seed=0)
        out = LOESS2D(x, y, z, 10)(x, y)
        assert np.corrcoef(out, z)[0, 1] > 0.999
        assert np.abs(out - z).mean() < 0.5

    def test_smooths_noise(self):
        x, y, z_true = make_plane(n=600, seed=1)
        noise = 1.0
        z = z_true + noise * np.random.default_rng(2).normal(size=z_true.size)
        loess = LOESS2D(x, y, z, 30)
        out = loess(x, y)
        assert np.abs(out - z_true).mean() < np.abs(z - z_true).mean()

    def test_fraction_equivalent_to_count(self):
        x, y, z = make_plane(n=100, seed=3)
        out_frac = LOESS2D(x, y, z, 0.25)(x, y)
        out_int = LOESS2D(x, y, z, 25)(x, y)
        assert np.allclose(out_frac, out_int)

    def test_point_weights(self):
        # Query at a data point whose own weight dominates its neighbours;
        # the constant y axis also exercises the degenerate-coordinate path.
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.zeros(6)
        z = np.arange(6, dtype=float)
        w = np.array([1.0, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12])

        out = LOESS2D(x, y, z, 6, w=w,
                      quiet=True)(np.array([0.0]), np.array([0.0]))
        assert np.isclose(out[0], 0.0, atol=1e-6)

    def test_degenerate_axis_warns_and_quiet_silences(self, capsys):
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.zeros(6)
        z = np.arange(6, dtype=float)

        LOESS2D(x, y, z, 4)
        assert 'y coordinate is degenerate' in capsys.readouterr().out

        LOESS2D(x, y, z, 4, quiet=True)
        assert capsys.readouterr().out == ''

    def test_too_many_neighbors_raises(self):
        x, y, z = make_plane(n=10, seed=4)
        with pytest.raises(ValueError, match='neighbors'):
            LOESS2D(x, y, z, 11)

    def test_periodic_box_wraps_distances(self):
        # Points near 0.02 and 0.06 carry z=0; a point at 0.98 carries z=1.
        # Querying at 0.01, the wrapped 0.98 point sits at periodic distance
        # 0.03 -- nearer than the 0.06 point, so it enters the kernel with
        # nonzero weight (the farthest neighbour always gets zero weight).
        x = np.array([0.02, 0.02, 0.06, 0.06, 0.98])
        y = np.full(5, 0.5)
        z = np.array([0.0, 0.0, 0.0, 0.0, 1.0])

        periodic = LOESS2D(x, y, z, 4, boxsize=1.0)
        plain = LOESS2D(x, y, z, 4)

        out_p = periodic(np.array([0.01]), np.array([0.5]))[0]
        out_plain = plain(np.array([0.01]), np.array([0.5]))[0]

        assert out_p > 0.1
        assert out_plain < 0.01

    def test_periodic_box_with_xy_ratio(self):
        rng = np.random.default_rng(6)
        x = rng.uniform(0, 1, 100)
        y = rng.uniform(0, 1, 100)
        z = np.sin(2 * np.pi * x)
        loess = LOESS2D(x, y, z, 10, boxsize=1.0, xy_ratio=2)
        out = loess(x, y)
        assert out.shape == (100,)
        assert np.all(np.isfinite(out))

    def test_verbose_prints_neighbor_count(self, capsys):
        x, y, z = make_plane(n=50, seed=7)
        LOESS2D(x, y, z, 10, verbose=True)
        assert 'neightbours' in capsys.readouterr().out


class TestLoessSmooth:

    def test_smooths_2d_map(self):
        rng = np.random.default_rng(8)
        ny, nx = 30, 30
        xx, yy = np.meshgrid(np.arange(nx), np.arange(ny))
        z_clean = 0.5 * xx + 0.2 * yy
        z = z_clean + rng.normal(size=(ny, nx))

        out = loess_smooth(z, n_nbr=0.2)
        assert out.shape == z.shape
        assert np.abs(out - z_clean).mean() < np.abs(z - z_clean).mean()

    def test_mask_restricts_training_points(self):
        # A constant field with noise: training only on the masked half must
        # still recover ~1 everywhere (constant extrapolates trivially), and
        # the masked-out noise must not leak into the result.
        rng = np.random.default_rng(9)
        ny, nx = 20, 20
        z = 1.0 + rng.normal(size=(ny, nx)) * 0.1
        mask = np.ones((ny, nx), dtype=bool)
        mask[:, 10:] = False  # only left half used as training data

        out = loess_smooth(z, n_nbr=0.1, mask=mask)
        assert out.shape == z.shape
        assert np.abs(out - 1.0).max() < 0.15


class TestLoess2dMap:

    def test_interpolates_new_grid(self):
        rng = np.random.default_rng(10)
        x = rng.uniform(0, 10, 200)
        y = rng.uniform(0, 10, 200)
        z = 2 * x + y
        xnew, ynew = np.meshgrid(np.linspace(1, 9, 15), np.linspace(1, 9, 15))

        out = loess_2d_map(x, y, z, xnew, ynew, n_nbr=20)
        assert out.shape == xnew.shape
        # Local weighted mean of a plane: allow the local-mean bias.
        assert np.corrcoef(out.ravel(), (2 * xnew + ynew).ravel())[0, 1] > 0.99
        assert np.abs(out - (2 * xnew + ynew)).mean() < 1.0
