import numpy as np
import pytest

from asa.sklearn_tools.preprocessing import (
    PCA_QT_Layer,
    PCA_QT_Transformer,
    SphericalCoordinatesTransformer,
    spherical_coordinates_trans,
)


def make_data(n=500, d=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d))


class TestPCAQTLayer:
    def test_fit_transform_shape_and_scale(self):
        X = make_data()
        layer = PCA_QT_Layer(n_quantiles=50)
        Y = layer.fit_transform(X)
        assert Y.shape == X.shape
        # PCA output components are centered and ordered by variance.
        assert np.allclose(Y.mean(axis=0), 0, atol=1e-9)
        variances = Y.var(axis=0)
        assert np.all(variances > 0)
        assert np.all(np.diff(variances) <= 1e-12)

    def test_roundtrip(self):
        X = make_data()
        layer = PCA_QT_Layer(n_quantiles=100)
        back = layer.inverse_transform(layer.fit_transform(X))
        assert np.allclose(back, X, atol=0.05)

    def test_fit_then_transform(self):
        X = make_data(seed=1)
        layer = PCA_QT_Layer(n_quantiles=50)
        layer.fit(X)
        Y = layer.transform(X)
        assert Y.shape == X.shape
        back = layer.inverse_transform(Y)
        assert np.allclose(back, X, atol=0.05)

    def test_transform_new_data(self):
        X = make_data(n=1000, seed=2)
        X_new = make_data(n=100, seed=3)
        layer = PCA_QT_Layer(n_quantiles=100)
        layer.fit(X)
        Y_new = layer.transform(X_new)
        assert Y_new.shape == X_new.shape


class TestPCAQTTransformer:
    def test_fit_transform_shape(self):
        X = make_data(n=1000, seed=4)
        t = PCA_QT_Transformer(n_quantiles=50, n_layers=2)
        Y = t.fit_transform(X)
        assert Y.shape == X.shape

    def test_fit_then_transform_matches(self):
        X = make_data(n=1000, seed=5)
        t = PCA_QT_Transformer(n_quantiles=50, n_layers=2)
        t.fit(X)
        Y1 = t.transform(X)
        t2 = PCA_QT_Transformer(n_quantiles=50, n_layers=2)
        Y2 = t2.fit_transform(X)
        assert np.allclose(Y1, Y2)

    def test_roundtrip_through_layers(self):
        X = make_data(n=1000, seed=6)
        t = PCA_QT_Transformer(n_quantiles=50, n_layers=2)
        Y = t.fit_transform(X)
        back = t.inverse_transform(Y)
        assert np.allclose(back, X, atol=0.1)

    def test_each_layer_variants(self):
        X = make_data(n=1000, seed=7)
        t = PCA_QT_Transformer(n_quantiles=50, n_layers=3)
        t.fit(X)
        per_layer = t.transform_each_layer(X)
        assert len(per_layer) == 3
        assert per_layer[-1].shape == X.shape
        restored = t.inverse_transform_each_layer(per_layer[-1])
        assert len(restored) == 3
        assert np.allclose(restored[-1], X, atol=0.1)


class TestSphericalCoordinatesTransformer:
    def test_roundtrip_3d(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(50, 3)) * 2
        t = SphericalCoordinatesTransformer()
        S = t.fit_transform(X)
        assert S.shape == X.shape
        assert np.all(S[:, 0] >= 0)
        back = t.inverse_transform(S)
        assert np.allclose(back, X, atol=1e-10)

    def test_roundtrip_2d(self):
        rng = np.random.default_rng(9)
        X = rng.normal(size=(50, 2))
        t = SphericalCoordinatesTransformer()
        back = t.inverse_transform(t.fit_transform(X))
        assert np.allclose(back, X, atol=1e-10)

    def test_roundtrip_axis_aligned_and_origin(self):
        X = np.array([[1.0, 2.0, 0.0], [3.0, 0.0, 4.0], [0.0, 0.0, 5.0], [0.0, 0.0, 0.0]])
        t = SphericalCoordinatesTransformer()
        back = t.inverse_transform(t.fit_transform(X))
        assert np.allclose(back, X, atol=1e-10)

    def test_radius_is_first_column(self):
        X = np.array([[3.0, 0.0, 4.0]])
        t = SphericalCoordinatesTransformer()
        S = t.fit_transform(X)
        assert np.isclose(S[0, 0], 5.0)

    def test_unfitted_raises(self):
        t = SphericalCoordinatesTransformer()
        with pytest.raises(ValueError, match="not been fitted yet"):
            t.transform(np.ones((2, 3)))
        with pytest.raises(ValueError, match="not been fitted yet"):
            t.inverse_transform(np.ones((2, 3)))

    def test_jacobian_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        h = 1e-6
        for n_dim in (2, 3, 5):
            t = SphericalCoordinatesTransformer()
            t.fit(np.zeros((2, n_dim)))
            r = rng.uniform(0.5, 2.0, size=6)
            angles = rng.uniform(0.2, np.pi - 0.2, size=(6, n_dim - 1))
            J = t.jacobian(r, angles)
            assert J.shape == (6, n_dim, n_dim)
            for s in range(6):
                q = np.r_[r[s], angles[s]]
                numerical = np.empty((n_dim, n_dim))
                for j in range(n_dim):
                    dq = np.zeros(n_dim)
                    dq[j] = h
                    plus = t.inverse_transform((q + dq)[None, :])[0]
                    minus = t.inverse_transform((q - dq)[None, :])[0]
                    numerical[:, j] = (plus - minus) / (2 * h)
                np.testing.assert_allclose(J[s], numerical, rtol=1e-5, atol=1e-6)

    def test_jacobian_single_sample_and_determinant(self):
        # |det J| = r^(N-1) prod_j sin(theta_j)^(N-2-j): the last angle is
        # the azimuth-like one and carries no sine factor
        for n_dim in (2, 3, 4):
            t = SphericalCoordinatesTransformer()
            t.fit(np.zeros((2, n_dim)))
            r = 2.0
            angles = np.full(n_dim - 1, 0.7)
            J = t.jacobian(r, angles)
            assert J.shape == (n_dim, n_dim)
            expected = r ** (n_dim - 1) * np.prod(np.sin(angles) ** np.arange(n_dim - 2, -1, -1))
            assert np.isclose(np.linalg.det(J), expected)

    def test_jacobian_unfitted_and_bad_shapes(self):
        with pytest.raises(ValueError, match="not been fitted yet"):
            SphericalCoordinatesTransformer().jacobian(1.0, [[0.0]])
        t = SphericalCoordinatesTransformer()
        t.fit(np.zeros((2, 3)))
        with pytest.raises(ValueError, match="2 columns"):
            t.jacobian(1.0, [[0.0]])
        with pytest.raises(ValueError, match="1 or 3 entries"):
            t.jacobian([1.0, 2.0], np.zeros((3, 2)))


class TestSphericalCoordinatesTrans:
    def test_known_values(self):
        # x = k: theta = 0, r_new = 0
        theta, r_new = spherical_coordinates_trans(np.array([2.0]), np.array([2.0]))
        assert np.isclose(theta[0], 0.0)
        assert np.isclose(r_new[0], 0.0)

        # x = 0: theta = pi/2, r_new = k
        theta, r_new = spherical_coordinates_trans(np.array([0.0]), np.array([2.0]))
        assert np.isclose(theta[0], np.pi / 2)
        assert np.isclose(r_new[0], 2.0)

    def test_zero_k_returns_zero(self):
        theta, r_new = spherical_coordinates_trans(np.array([0.0]), np.array([0.0]))
        assert theta[0] == 0.0
        assert r_new[0] == 0.0

    def test_pythagorean_pair(self):
        # x=3, k=5 -> theta=arccos(3/5), r_new=4
        theta, r_new = spherical_coordinates_trans(np.array([3.0]), np.array([5.0]))
        assert np.isclose(theta[0], np.arccos(0.6))
        assert np.isclose(r_new[0], 4.0)
